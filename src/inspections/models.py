"""Data models and configuration for metal auto component visual inspections."""

from enum import StrEnum

from pydantic import BaseModel, Field


class QualityStatus(StrEnum):
    """Overall quality gate outcome for an inspected component."""

    PASS = "PASS"
    FAIL = "FAIL"


class DefectType(StrEnum):
    """Categories of visual and dimensional defects."""

    NO_COMPONENT_FOUND = "no_component_found"
    DIMENSION_OUT_OF_SPEC = "dimension_out_of_spec"
    MISSING_FEATURE = "missing_feature"
    DEFORMATION = "deformation"
    SURFACE_SCRATCH = "surface_scratch"
    PITTING = "pitting"
    CORROSION_RUST = "corrosion_rust"
    EDGE_BURR = "edge_burr"


class Severity(StrEnum):
    """Severity level of a detected defect."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class BoundingBox(BaseModel):
    """Axis-aligned bounding box in pixel coordinates."""

    x: int
    y: int
    width: int
    height: int


class Defect(BaseModel):
    """A single defect detected during visual inspection."""

    defect_type: DefectType
    severity: Severity
    confidence: float = Field(ge=0.0, le=1.0)
    area_px: float = Field(ge=0.0)
    bbox: BoundingBox
    description: str


class ComponentMetrics(BaseModel):
    """Measured geometric and surface metrics of the inspected component."""

    area_px: float
    width_px: float
    height_px: float
    width_mm: float
    height_mm: float
    circularity: float
    solidity: float
    aspect_ratio: float
    hole_count: int
    mean_intensity: float
    intensity_std: float


class InspectionConfig(BaseModel):
    """Calibration and tolerance settings for factory quality inspection."""

    pixels_per_mm: float = Field(default=20.0, gt=0.0)
    min_component_area_px: int = Field(default=1500, ge=100)

    # Dimensional & geometric tolerances (optional per part SKU)
    expected_width_mm: float | None = Field(default=None, gt=0.0)
    expected_height_mm: float | None = Field(default=None, gt=0.0)
    dimension_tolerance_mm: float = Field(default=0.5, gt=0.0)
    expected_hole_count: int | None = Field(default=None, ge=0)
    min_circularity: float | None = Field(default=None, ge=0.0, le=1.0)

    # Surface defect thresholds
    scratch_min_length_px: int = Field(default=22, ge=5)
    scratch_min_aspect_ratio: float = Field(default=3.5, ge=1.5)
    pit_contrast_threshold: float = Field(default=28.0, ge=5.0)
    pit_min_area_px: int = Field(default=14, ge=3)
    rust_min_area_px: int = Field(default=25, ge=5)
    burr_min_area_px: int = Field(default=18, ge=4)

    # Pass/fail gate
    max_allowed_defects: int = Field(default=0, ge=0)


class InspectionReport(BaseModel):
    """Complete quality check report for a single component image."""

    image_path: str | None = None
    status: QualityStatus
    passed: bool
    defects: list[Defect] = Field(default_factory=list)
    metrics: ComponentMetrics | None = None
    summary: str
