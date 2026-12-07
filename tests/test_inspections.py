"""Unit tests for the metal auto component visual inspection pipeline."""

from pathlib import Path

import cv2
import numpy as np

from inspections import (
    DefectType,
    InspectionConfig,
    QualityStatus,
    create_sample_dataset,
    generate_metal_washer,
    inspect_array,
    inspect_batch,
    inspect_image,
    main,
)


def _default_washer_config() -> InspectionConfig:
    return InspectionConfig(
        pixels_per_mm=20.0,
        expected_width_mm=12.0,
        expected_height_mm=12.0,
        dimension_tolerance_mm=0.5,
        expected_hole_count=1,
        min_circularity=0.80,
    )


def test_clean_component_passes() -> None:
    img = generate_metal_washer()
    report = inspect_array(img, config=_default_washer_config())
    assert report.passed is True
    assert report.status == QualityStatus.PASS
    assert report.defects == []
    assert report.metrics is not None
    assert report.metrics.hole_count == 1
    assert 11.5 <= report.metrics.width_mm <= 12.5


def test_detects_surface_scratch() -> None:
    img = generate_metal_washer(add_scratch=True)
    report = inspect_array(img, config=_default_washer_config())
    assert report.passed is False
    defect_types = {d.defect_type for d in report.defects}
    assert DefectType.SURFACE_SCRATCH in defect_types


def test_detects_surface_pit() -> None:
    img = generate_metal_washer(add_pit=True)
    report = inspect_array(img, config=_default_washer_config())
    assert report.passed is False
    defect_types = {d.defect_type for d in report.defects}
    assert DefectType.PITTING in defect_types


def test_detects_rust_corrosion() -> None:
    img = generate_metal_washer(add_rust=True)
    report = inspect_array(img, config=_default_washer_config())
    assert report.passed is False
    defect_types = {d.defect_type for d in report.defects}
    assert DefectType.CORROSION_RUST in defect_types


def test_detects_edge_burr() -> None:
    img = generate_metal_washer(add_burr=True)
    report = inspect_array(img, config=_default_washer_config())
    assert report.passed is False
    defect_types = {d.defect_type for d in report.defects}
    assert DefectType.EDGE_BURR in defect_types


def test_detects_missing_bore() -> None:
    img = generate_metal_washer(include_hole=False)
    report = inspect_array(img, config=_default_washer_config())
    assert report.passed is False
    defect_types = {d.defect_type for d in report.defects}
    assert DefectType.MISSING_FEATURE in defect_types


def test_detects_out_of_spec_dimensions() -> None:
    img = generate_metal_washer(outer_radius=95)
    report = inspect_array(img, config=_default_washer_config())
    assert report.passed is False
    defect_types = {d.defect_type for d in report.defects}
    assert DefectType.DIMENSION_OUT_OF_SPEC in defect_types


def test_empty_frame_fails_gracefully() -> None:
    blank = np.full((300, 300, 3), 30, dtype=np.uint8)
    report = inspect_array(blank, config=_default_washer_config())
    assert report.passed is False
    assert report.metrics is None
    assert len(report.defects) == 1
    assert report.defects[0].defect_type == DefectType.NO_COMPONENT_FOUND


def test_backlit_dark_silhouette_supported() -> None:
    # Dark component on a bright backlit stage.
    img = np.full((400, 400, 3), 240, dtype=np.uint8)
    cv2.circle(img, (200, 200), 120, (40, 40, 40), thickness=cv2.FILLED)
    cv2.circle(img, (200, 200), 42, (240, 240, 240), thickness=cv2.FILLED)

    report = inspect_array(img, config=_default_washer_config())
    assert report.passed is True
    assert report.metrics is not None
    assert report.metrics.hole_count == 1


def test_batch_inspection_and_annotated_outputs(tmp_path: Path) -> None:
    samples_dir = tmp_path / "samples"
    annotated_dir = tmp_path / "annotated"
    written = create_sample_dataset(samples_dir)
    assert len(written) == 7

    reports = inspect_batch(
        samples_dir,
        config=_default_washer_config(),
        output_dir=annotated_dir,
    )
    assert len(reports) == 7
    assert sum(1 for r in reports if r.passed) == 1
    assert len(list(annotated_dir.glob("*_inspected.png"))) == 7

    single = inspect_image(samples_dir / "washer_01_pass.png", config=_default_washer_config())
    assert single.passed is True


def test_cli_demo_and_check(tmp_path: Path) -> None:
    demo_dir = tmp_path / "demo"
    rc = main(["demo", "--output-dir", str(demo_dir)])
    assert rc == 0
    assert (demo_dir / "annotated" / "washer_01_pass_inspected.png").exists()

    json_out = tmp_path / "report.json"
    rc_pass = main([
        "check",
        str(demo_dir / "samples" / "washer_01_pass.png"),
        "--expected-width-mm",
        "12.0",
        "--expected-height-mm",
        "12.0",
        "--expected-holes",
        "1",
        "--report-json",
        str(json_out),
    ])
    assert rc_pass == 0
    assert json_out.exists()
