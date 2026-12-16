import sys
import uuid
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.services import (
    compose_pipeline_data,
    load_report,
    report_markdown_to_pdf,
    run_classify,
    run_morphology,
    run_report,
    store_report,
    JOBS_DIR,
)
from app.schemas import DiagnosticPrediction, ReportGenerateRequest, SegmentationResponse

app = FastAPI(
    title="ALL-ViT Pathology Pipeline API",
    version="1.0.0",
    description="RF-DETR segmentation, ViT cutout classification, and MedGemma RAG synoptic report generation.",
)
STATIC_DIR = Path(__file__).resolve().parent / "static"
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/health")
async def health():
    return {"status": "ok", "service": "all-vit"}


@app.post("/api/v1/analyze/morphology", response_model=SegmentationResponse)
async def analyze_morphology(
    file: UploadFile = File(...),
    threshold: float = Form(0.25),
):
    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Empty upload.")
    try:
        return await run_in_threadpool(run_morphology, image_bytes, threshold)
    except Exception as exc:  # pragma: no cover
        raise HTTPException(status_code=500, detail=f"Morphology analysis failed: {exc}") from exc


@app.post("/api/v1/analyze/classify", response_model=DiagnosticPrediction)
async def analyze_classify(
    file: UploadFile = File(...),
    job_id: Optional[str] = Form(None),
):
    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Empty upload.")
    try:
        return await run_in_threadpool(run_classify, image_bytes, job_id)
    except Exception as exc:  # pragma: no cover
        raise HTTPException(status_code=500, detail=f"Classification failed: {exc}") from exc


@app.post("/api/v1/report/generate")
async def generate_report(req: ReportGenerateRequest):
    segm = req.morphology.model_dump(by_alias=True)
    classification = req.classification.model_dump()
    input_path = str(JOBS_DIR / segm["job_id"] / "input.png")
    data = compose_pipeline_data(segm, classification, input_path)
    try:
        report_markdown, sources = await run_in_threadpool(run_report, data)
    except Exception as exc:  # pragma: no cover
        raise HTTPException(status_code=500, detail=f"Report generation failed: {exc}") from exc
    payload = await run_in_threadpool(store_report, report_markdown, sources, data)
    return payload


@app.get("/api/v1/jobs/{job_id}/segmented.png")
async def segmented_overlay(job_id: str):
    path = JOBS_DIR / job_id / "segmented.png"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Overlay not found.")
    return FileResponse(str(path), media_type="image/png")


@app.get("/api/v1/report/{report_id}/markdown")
async def get_report_markdown(report_id: str):
    try:
        payload = await run_in_threadpool(load_report, report_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Report not found.") from exc
    filename = f"ALL-ViT_synoptic_report_{report_id[:8]}.md"
    return Response(
        content=payload["report_markdown"],
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.get("/api/v1/report/{report_id}/download/pdf")
async def download_report_pdf(report_id: str):
    try:
        payload = await run_in_threadpool(load_report, report_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Report not found.") from exc
    try:
        pdf_bytes = await run_in_threadpool(report_markdown_to_pdf, payload["report_markdown"])
    except Exception as exc:  # pragma: no cover
        raise HTTPException(status_code=500, detail=f"PDF export failed: {exc}") from exc
    filename = f"ALL-ViT_synoptic_report_{report_id[:8]}.pdf"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.api:app", host="127.0.0.1", port=8000)