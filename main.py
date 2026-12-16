import shutil
import tempfile
import threading
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import supervision as sv
import timm
import torch
import torch.nn.functional as F
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field
from rfdetr import RFDETRSegMedium
from torchvision import transforms

import generate_synoptic_report as gsr
from database import (
    get_patient,
    get_patient_analyses,
    insert_patient,
    insert_smear_analysis,
    list_patients,
    upload_smear_image,
)

CLASSES = ["benign", "early", "pre", "pro"]
PROJECT_ROOT = Path(__file__).resolve().parent
RFDETR_WEIGHTS = "./models/rfdetr_best_ema.pth"
RFDETR_THRESHOLD = 0.25
VIT_WEIGHTS = str(PROJECT_ROOT / "models" / "best_model_vit_phase2.pth")
VIT_ARCH = "vit_base_patch16_224"

# 1. Update DEVICE to target the GTX 1650 Ti
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

STATIC_DIR = PROJECT_ROOT / "app" / "static"

rf_detr_model = None
vit_model = None
vit_preprocess = None

_rag_lock = threading.Lock()
_rag_contexts = None


def load_vit_model(weights=VIT_WEIGHTS):
    """Load the ViT Phase-2 (original-image / cutout) classifier."""
    model = timm.create_model(VIT_ARCH, pretrained=False, num_classes=len(CLASSES))
    checkpoint = torch.load(str(weights), map_location=DEVICE)
    
    # Handle both raw state dicts and full training checkpoints
    if isinstance(checkpoint, dict) and "model_state" in checkpoint:
        state_dict = checkpoint["model_state"]
    elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint
        
    model.load_state_dict(state_dict)
    # ViT is mapped to GPU here
    model.to(DEVICE)
    model.eval()
    return model


def build_vit_preprocess():
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


@asynccontextmanager
async def lifespan(app: FastAPI):
    global rf_detr_model, vit_model, vit_preprocess
    print(f"--- Starting ALL-ViT API. Engaging Hardware: {DEVICE.type.upper()} ---")
    
    rf_detr_model = RFDETRSegMedium(pretrain_weights=RFDETR_WEIGHTS)
    # 2. Explicitly push RF-DETR to the GPU during API startup
    if hasattr(rf_detr_model, 'to'):
        rf_detr_model = rf_detr_model.to(DEVICE)
        
    vit_model = load_vit_model()
    vit_preprocess = build_vit_preprocess()
    yield
    rf_detr_model = None
    vit_model = None
    vit_preprocess = None


app = FastAPI(
    title="ALL-ViT Diagnostics API",
    version="1.0.0",
    description="RF-DETR cutout generation + ViT + MedGemma RAG synoptic report pipeline with Supabase persistence.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(str(STATIC_DIR / "index.html"), headers={"Cache-Control": "no-store"})


@app.get("/health")
async def health():
    return {"status": "ok", "service": "all-vit"}


@app.get("/api/v1/patients")
def patients_endpoint():
    """List all stored patients for the history selector."""
    try:
        return {"patients": list_patients()}
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Could not load patients: {exc}")


@app.get("/api/v1/patients/{patient_id}")
def patient_detail_endpoint(patient_id: str):
    """Return a patient's full record plus every stored smear analysis."""
    try:
        patient = get_patient(patient_id)
        if patient is None:
            raise HTTPException(status_code=404, detail="Patient not found.")
        return {"patient": patient, "analyses": get_patient_analyses(patient_id)}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Could not load patient record: {exc}")


class MorphometricData(BaseModel):
    total_cells: int
    overlapping_pairs: int
    mean_area_px: float
    mean_perimeter_px: float
    mean_circularity: float
    cells: list[dict] = Field(default_factory=list)
    overlaps: list[dict] = Field(default_factory=list)


class AnalysisResponse(BaseModel):
    analysis_id: str
    patient_id: str
    image_url: str
    segmented_image_url: Optional[str] = None
    vit_classification: str
    vit_confidence: float
    morphometrics: MorphometricData
    synoptic_report: str
    created_at: str | None = None


def render_segmentation(image_np, detections):
    """Render masks, boxes, and class labels onto a copy of the input image (Visual Debug Overlay)."""
    labels = [
        f"{CLASSES[int(class_id)]} {confidence:.2f}"
        for class_id, confidence in zip(detections.class_id, detections.confidence)
    ]
    annotated = image_np.copy()
    if detections.mask is not None and len(detections.mask) > 0:
        annotated = sv.MaskAnnotator(opacity=0.5).annotate(scene=annotated, detections=detections)
    annotated = sv.BoxAnnotator().annotate(scene=annotated, detections=detections)
    annotated = sv.LabelAnnotator(text_position=sv.Position.TOP_CENTER).annotate(
        scene=annotated, detections=detections, labels=labels
    )
    return annotated


def generate_segmented_cutout(image_np, detections):
    """Keep real cell RGB pixels; blackout unsegmented background (matching ViT training distribution)."""
    if detections is None or len(detections) == 0 or detections.mask is None:
        return np.zeros_like(image_np)
    combined_mask = np.any(detections.mask, axis=0)  # Shape: (H, W)
    cutout = np.zeros_like(image_np)
    cutout[combined_mask] = image_np[combined_mask]
    return cutout


def extract_rfdetr_sv_morphology(detections, class_names):
    """Extract per-cell Area/Perimeter/Circularity and pairwise overlaps from RF-DETR masks."""
    stats = []
    overlaps = []
    valid_indices = []

    if detections.mask is None or len(detections.mask) == 0:
        return stats, overlaps

    masks_binary = detections.mask
    num_masks = len(masks_binary)

    for idx in range(num_masks):
        cls_id = int(detections.class_id[idx])
        conf = float(detections.confidence[idx])
        cls_name = class_names[cls_id]

        mask_uint8 = (masks_binary[idx] * 255).astype(np.uint8)
        contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue

        cnt = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(cnt)
        perimeter = cv2.arcLength(cnt, closed=True)
        circularity = (4 * np.pi * area) / (perimeter ** 2) if perimeter > 0 else 0.0

        stats.append({
            "cell_id": idx + 1,
            "class": cls_name.upper(),
            "confidence": round(conf, 4),
            "area_px": round(area, 2),
            "perimeter_px": round(perimeter, 2),
            "circularity": round(circularity, 4),
        })
        valid_indices.append(idx)

    for a in range(len(valid_indices)):
        i = valid_indices[a]
        for b in range(a + 1, len(valid_indices)):
            j = valid_indices[b]
            intersection = np.logical_and(masks_binary[i], masks_binary[j]).sum()
            if intersection > 0:
                union = np.logical_or(masks_binary[i], masks_binary[j]).sum()
                iou = intersection / union
                overlaps.append({
                    "cell_pair": [stats[a]["cell_id"], stats[b]["cell_id"]],
                    "classes": [stats[a]["class"], stats[b]["class"]],
                    "overlap_pixels": int(intersection),
                    "pairwise_iou": round(float(iou), 4),
                })

    return stats, overlaps


def build_morphometric_payload(stats, overlaps):
    """Map raw morphology stats/overlaps into the MorphometricData schema."""
    if stats:
        mean_area = round(sum(s["area_px"] for s in stats) / len(stats), 2)
        mean_perimeter = round(sum(s["perimeter_px"] for s in stats) / len(stats), 2)
        mean_circularity = round(sum(s["circularity"] for s in stats) / len(stats), 4)
    else:
        mean_area = mean_perimeter = mean_circularity = 0.0

    return MorphometricData(
        total_cells=len(stats),
        overlapping_pairs=len(overlaps),
        mean_area_px=mean_area,
        mean_perimeter_px=mean_perimeter,
        mean_circularity=mean_circularity,
        cells=stats,
        overlaps=overlaps,
    )


def run_vit_classification(cutout_pil):
    """Classify the RF-DETR generated cutout image with the ViT model."""
    # 3. Image tensor correctly pushed to GPU
    tensor = vit_preprocess(cutout_pil).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = vit_model(tensor)
        probabilities = F.softmax(logits, dim=1)[0].cpu().numpy()

    predicted_idx = int(np.argmax(probabilities))
    return {
        "predicted_class": CLASSES[predicted_idx],
        "confidence": round(float(probabilities[predicted_idx]), 4),
        "probabilities": {CLASSES[i]: round(float(probabilities[i]), 4) for i in range(len(CLASSES))},
    }


def get_rag_contexts():
    """Build (once) and cache the retrieved RAG reference contexts."""
    global _rag_contexts
    if _rag_contexts is None:
        with _rag_lock:
            if _rag_contexts is None:
                _, contexts = gsr.build_retriever(str(gsr.DB_DIR), gsr.COLLECTION_NAME, 4)
                _rag_contexts = contexts
    return _rag_contexts


def build_report_data(image_path, image_np, detections, stats, overlaps, vit_result):
    """Assemble the pipeline `data` dict consumed by the report generator."""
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
    return {
        "image_path": str(image_path),
        "image_width": int(image_np.shape[1]),
        "image_height": int(image_np.shape[0]),
        "segmentation_model": Path(RFDETR_WEIGHTS).name,
        "classification_model": Path(VIT_WEIGHTS).name,
        "threshold": RFDETR_THRESHOLD,
        "rfdetr": {
            "total_cells": len(cells),
            "overlapping_pairs_count": len(overlaps),
            "cells": cells,
            "overlaps": overlaps,
        },
        "vit": {
            "predicted_class": vit_result["predicted_class"].lower(),
            "confidence": vit_result["confidence"],
            "probabilities": vit_result["probabilities"],
        },
    }


def generate_synoptic_report(data):
    """Generate the final MedGemma RAG synoptic report (markdown) for a pipeline record."""
    contexts = get_rag_contexts()
    baseline_context = gsr.format_baseline_context(contexts)
    sources = gsr.collect_sources(contexts)
    baseline_record = gsr.extract_baseline_record(contexts, gsr.infer_baseline_row(data))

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


@app.post("/api/v1/process_smear", response_model=AnalysisResponse)
def process_smear(
    file: UploadFile = File(...),
    patient_name: Optional[str] = Form(None),
    patient_id: Optional[str] = Form(None),
):
    if not patient_name and not patient_id:
        raise HTTPException(status_code=400, detail="Must provide either patient_name or patient_id.")

    suffix = Path(file.filename or "upload.png").suffix or ".png"
    tmp_dir = Path(tempfile.mkdtemp(prefix="smear_"))
    tmp_path = tmp_dir / f"{Path(file.filename or 'upload').stem}{suffix}"
    try:
        with open(tmp_path, "wb") as out:
            shutil.copyfileobj(file.file, out)

        # 1. Run RF-DETR segmentation + morphology extraction on the original image.
        image = Image.open(tmp_path).convert("RGB")
        image_np = np.array(image)
        detections = rf_detr_model.predict(image, threshold=RFDETR_THRESHOLD)
        stats, overlaps = extract_rfdetr_sv_morphology(detections, CLASSES)
        morphometrics = build_morphometric_payload(stats, overlaps)

        # 2. Generate the segment-cutout image (blacked out background) for ViT classification.
        cutout_np = generate_segmented_cutout(image_np, detections)
        cutout_pil = Image.fromarray(cutout_np)
        cutout_path = tmp_dir / f"cutout_{uuid.uuid4().hex}.png"
        cutout_pil.save(cutout_path)

        # 3. Render the annotated visual overlay for user inspection/UI display.
        annotated = render_segmentation(image_np, detections)
        segmented_path = tmp_dir / f"segmented_{uuid.uuid4().hex}.png"
        Image.fromarray(annotated).save(segmented_path)

        # 4. Run ViT classification on the SEGMENTED CUTOUT image.
        vit_result = run_vit_classification(cutout_pil)
        vit_classification = vit_result["predicted_class"].upper()
        vit_confidence = vit_result["confidence"]

        # 5. Generate the final output (synoptic report) via MedGemma RAG.
        report_data = build_report_data(tmp_path, image_np, detections, stats, overlaps, vit_result)
        try:
            synoptic_report, _sources = generate_synoptic_report(report_data)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Synoptic report generation failed: {exc}")

        # 6. Persist files and records to Supabase.
        image_url = upload_smear_image(tmp_path, content_type=file.content_type)
        segmented_image_url = upload_smear_image(segmented_path, content_type="image/png")
        
        final_patient_id = patient_id
        if not final_patient_id:
            final_patient_id = insert_patient({"patient_name": patient_name.strip()})

        record = insert_smear_analysis(
            patient_id=final_patient_id,
            image_url=image_url,
            vit_classification=vit_classification,
            vit_confidence=vit_confidence,
            morphometrics=morphometrics.model_dump(),
            synoptic_report=synoptic_report,
            segmented_image_url=segmented_image_url,
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return AnalysisResponse(
        analysis_id=str(record.get("id", "")),
        patient_id=str(record.get("patient_id", final_patient_id)),
        image_url=record.get("input_image_url", image_url),
        segmented_image_url=record.get("segmented_image_url", segmented_image_url),
        vit_classification=record.get("vit_classification", vit_classification),
        vit_confidence=float(record.get("vit_confidence", vit_confidence)),
        morphometrics=MorphometricData(**record.get("morphometrics", morphometrics.model_dump())),
        synoptic_report=record.get("synoptic_report", synoptic_report),
        created_at=record.get("created_at"),
    )