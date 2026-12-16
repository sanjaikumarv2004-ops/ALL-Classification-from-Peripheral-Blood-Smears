from pydantic import BaseModel, ConfigDict, Field
from typing import Dict, List, Literal, Optional, Tuple


class CellClass(BaseModel):
    model_config = ConfigDict(populate_by_name=True)
    class_: str = Field(alias="class")
    confidence: float


class CellMorphology(BaseModel):
    area_px: float
    perimeter_px: float
    circularity: float


class SegmentedCell(BaseModel):
    cell_id: int
    bbox_xyxy: List[int]
    rfdetr_segmentation: CellClass
    morphometrics: CellMorphology


class OverlapPair(BaseModel):
    cell_pair: Tuple[int, int]
    classes: Tuple[str, str]
    overlap_pixels: int
    pairwise_iou: float


class SegmentationResponse(BaseModel):
    job_id: str
    image_width: int
    image_height: int
    segmentation_model: str
    threshold: float
    segmented_image_url: str
    rfdetr: "SegmentationSummary"
    vit: Optional["DiagnosticPrediction"] = None


class SegmentationSummary(BaseModel):
    total_cells: int
    overlapping_pairs_count: int
    cells: List[SegmentedCell]
    overlaps: List[OverlapPair]


class ProbabilityDistribution(BaseModel):
    benign: float
    early: float
    pre: float
    pro: float


class DiagnosticPrediction(BaseModel):
    predicted_class: Literal["benign", "early", "pre", "pro"]
    confidence: float
    probabilities: ProbabilityDistribution


class ReportGenerateRequest(BaseModel):
    morphology: SegmentationResponse
    classification: DiagnosticPrediction


class SynopticReportResponse(BaseModel):
    report_id: str
    report_markdown: str
    retrieved_sources: List[str]
    generated_from: Optional[str] = None