"""Visual quality inspection package for small metal auto components."""

from inspections.cli import main
from inspections.models import (
    BoundingBox,
    ComponentMetrics,
    Defect,
    DefectType,
    InspectionConfig,
    InspectionReport,
    QualityStatus,
    Severity,
)
from inspections.pipeline import (
    annotate_image,
    inspect_array,
    inspect_batch,
    inspect_image,
)
from inspections.synthetic import create_sample_dataset, generate_metal_washer

__all__ = [
    "BoundingBox",
    "ComponentMetrics",
    "Defect",
    "DefectType",
    "InspectionConfig",
    "InspectionReport",
    "QualityStatus",
    "Severity",
    "annotate_image",
    "create_sample_dataset",
    "generate_metal_washer",
    "inspect_array",
    "inspect_batch",
    "inspect_image",
    "main",
]
