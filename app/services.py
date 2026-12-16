import io
import json
import re
import threading
from typing import Optional
import uuid
from pathlib import Path

import numpy as np
import supervision as sv
from PIL import Image
from markdown import markdown
from xhtml2pdf import pisa

import bridge_pipeline as bp
import generate_synoptic_report as gsr

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "working-outputs"
JOBS_DIR = OUTPUT_DIR / "api-jobs"
REPORTS_DIR = OUTPUT_DIR / "api-reports"
JOBS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

SOURCES_DIR = PROJECT_ROOT / "corpus"
DB_DIR = PROJECT_ROOT / "rag_db"

_lock = threading.Lock()
_models = {}
_rag_lock = threading.Lock()
_rag_contexts = None


def _get_models():
    with _lock:
        if "rfdetr" not in _models:
            print("[services] Loading RF-DETR segmentation model...")
            _models["rfdetr"] = bp.load_rfdetr()
        if "vit" not in _models:
            print("[services] Loading ViT classification model...")
            _models["vit"] = (bp.load_vit(), bp.build_vit_preprocess())
    return _models["rfdetr"], _models["vit"]


def _save_upload(image_bytes: bytes, job_id: str) -> Path:
    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    path = job_dir / "input.png"
    path.write_bytes(image_bytes)
    return path


def _generate_segmented_cutout(image_np, detections):
    """Keep real cell RGB pixels; blackout unsegmented background (matching ViT training distribution)."""
    if detections is None or len(detections) == 0 or detections.mask is None:
        return np.zeros_like(image_np)
    combined_mask = np.any(detections.mask, axis=0)  # Shape: (H, W)
    cutout = np.zeros_like(image_np)
    cutout[combined_mask] = image_np[combined_mask]
    return cutout


def run_morphology(image: bytes, threshold: float = 0.25) -> dict:
    job_id = uuid.uuid4().hex
    input_path = _save_upload(image, job_id)
    image_pil = Image.open(input_path).convert("RGB")
    image_np = np.array(image_pil)

    rfdetr_model, _ = _get_models()
    detections = rfdetr_model.predict(image_pil, threshold=threshold)
    stats, overlaps = bp.extract_rfdetr_sv_morphology(detections, bp.CLASSES)

    cells = []
    for stat in stats:
        idx = stat["cell_id"] - 1
        cells.append({
            "cell_id": stat["cell_id"],
            "bbox_xyxy": [int(v) for v in detections.xyxy[idx]],
            "rfdetr_segmentation": {"class": stat["class"], "confidence": stat["confidence"]},
            "morphometrics": {
                "area_px": stat["area_px"],
                "perimeter_px": stat["perimeter_px"],
                "circularity": stat["circularity"],
            },
        })

    # 1. Save visual debug overlay
    annotated = bp.render_segmentation(image_np, detections)
    segmented_path = JOBS_DIR / job_id / "segmented.png"
    Image.fromarray(annotated).save(segmented_path)

    # 2. Save segmented cutout for ViT training alignment
    cutout_np = _generate_segmented_cutout(image_np, detections)
    cutout_path = JOBS_DIR / job_id / "cutout.png"
    Image.fromarray(cutout_np).save(cutout_path)

    return {
        "job_id": job_id,
        "image_width": int(image_np.shape[1]),
        "image_height": int(image_np.shape[0]),
        "segmentation_model": bp.RFDETR_WEIGHTS.name,
        "threshold": threshold,
        "segmented_image_url": f"/api/v1/jobs/{job_id}/segmented.png",
        "rfdetr": {
            "total_cells": len(cells),
            "overlapping_pairs_count": len(overlaps),
            "cells": cells,
            "overlaps": overlaps,
        },
        "vit": None,
    }


def run_classify(image: bytes, job_id: Optional[str] = None) -> dict:
    """Classify the RF-DETR generated cutout image if job_id is present, otherwise fallback to raw bytes."""
    if job_id:
        cutout_path = JOBS_DIR / job_id / "cutout.png"
        if cutout_path.exists():
            image_pil = Image.open(cutout_path).convert("RGB")
        else:
            image_pil = Image.open(io.BytesIO(image)).convert("RGB")
    else:
        image_pil = Image.open(io.BytesIO(image)).convert("RGB")
        
    _, (vit_model, preprocess) = _get_models()
    return bp.classify_image(vit_model, preprocess, image_pil)


def compose_pipeline_data(segm: dict, classification: dict, input_path: str) -> dict:
    return {
        "image_path": input_path,
        "image_width": segm["image_width"],
        "image_height": segm["image_height"],
        "segmentation_model": segm["segmentation_model"],
        "classification_model": bp.VIT_WEIGHTS.name,
        "threshold": segm["threshold"],
        "rfdetr": segm["rfdetr"],
        "vit": classification,
    }


def _get_rag_contexts():
    global _rag_contexts
    with _rag_lock:
        if _rag_contexts is None:
            print("[services] Building RAG retriever context (cached)...")
            _, contexts = gsr.build_retriever(str(DB_DIR), gsr.COLLECTION_NAME, 4)
            _rag_contexts = contexts
    return _rag_contexts


def run_report(data: dict) -> tuple:
    contexts = _get_rag_contexts()
    baseline_context = gsr.format_baseline_context(contexts)
    sources = gsr.collect_sources(contexts)
    baseline_row = gsr.infer_baseline_row(data)
    baseline_record = gsr.extract_baseline_record(contexts, baseline_row)

    system, user = gsr.build_prompt(data, baseline_context, baseline_record)

    llm = gsr.ChatOllama(
        model=gsr.GENERATION_MODEL,
        base_url=gsr.OLLAMA_BASE_URL,
        temperature=0.1,
        num_predict=4096,
        num_ctx=8192,
        repeat_penalty=1.3,
        repeat_last_n=64,
    )
    report = gsr.generate_report(system, user, llm)
    report = gsr.finalize_references(report, sources)
    report = gsr.finalize_differential(report, data)
    report = gsr.finalize_classification(report, data)
    report = gsr.finalize_morphometrics(report, data)
    report = gsr.finalize_clumping(report, data)
    report = gsr.dedupe_cross_sections(report)
    report = gsr.normalize_headers(report)
    report = gsr.finalize_units(report)
    report = gsr.finalize_safety(report)
    report = gsr.finalize_directives(report)

    return report, sources


def store_report(report_markdown: str, sources: list, data: dict) -> dict:
    report_id = uuid.uuid4().hex
    payload = {
        "report_markdown": report_markdown,
        "retrieved_sources": sources,
        "pipeline_data": data,
    }
    out = REPORTS_DIR / f"{report_id}.json"
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"report_id": report_id, "report_markdown": report_markdown, "retrieved_sources": sources}


def load_report(report_id: str) -> dict:
    out = REPORTS_DIR / f"{report_id}.json"
    if not out.exists():
        raise FileNotFoundError(report_id)
    return json.loads(out.read_text(encoding="utf-8"))


def report_markdown_to_pdf(report_markdown: str) -> bytes:
    body_html = markdown(report_markdown, extensions=["extra", "sane_lists"])
    html = f"""<!DOCTYPE html>
<html>
<head><meta charset="utf-8">
<style>
@page {{ size: A4; margin: 2cm; }}
body {{ font-family: Helvetica, Arial, sans-serif; font-size: 10.5pt; color: #111; line-height: 1.45; }}
h1 {{ font-size: 16pt; color: #14335c; margin: 0 0 4pt 0; }}
.subtitle {{ font-size: 9pt; color: #555; margin-bottom: 12pt; }}
hr {{ border: 0; border-top: 1pt solid #999; margin: 8pt 0; }}
strong {{ color: #14335c; }}
ul {{ margin: 4pt 0 8pt 14pt; padding: 0; }}
li {{ margin: 2pt 0; }}
p {{ margin: 4pt 0; }}
</style>
</head>
<body>{body_html}</body>
</html>"""
    buf = io.BytesIO()
    result = pisa.CreatePDF(html, dest=buf, encoding="utf-8")
    if result.err:
        raise RuntimeError(f"PDF generation error: {result.err}")
    return buf.getvalue()