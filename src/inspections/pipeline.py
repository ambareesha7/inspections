"""Core OpenCV visual inspection pipeline for small metal auto components."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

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

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _segment_component(
    gray: np.ndarray,
    min_area_px: int,
) -> tuple[np.ndarray, np.ndarray | None, list[np.ndarray]]:
    """Segment the primary metal component and any internal machined holes.

    Automatically handles both bright-part-on-dark-conveyor and
    dark-part-on-backlit-stage setups by checking image border intensity.
    """
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # Reject empty/uniform frames with no foreground object.
    if float(np.std(blurred)) < 5.0:
        return np.zeros_like(gray), None, []

    border_pixels = np.concatenate([
        blurred[0, :],
        blurred[-1, :],
        blurred[:, 0],
        blurred[:, -1],
    ])
    bg_median = float(np.median(border_pixels))
    bright_background = bg_median > 127.0
    thresh_flag = cv2.THRESH_BINARY_INV if bright_background else cv2.THRESH_BINARY

    _, binary = cv2.threshold(blurred, 0, 255, thresh_flag | cv2.THRESH_OTSU)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel, iterations=1)

    contours, hierarchy = cv2.findContours(
        cleaned, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours or hierarchy is None:
        return np.zeros_like(gray), None, []

    hierarchy_arr = hierarchy[0]
    external_indices = [
        idx for idx, h in enumerate(hierarchy_arr) if h[3] == -1
    ]
    if not external_indices:
        return np.zeros_like(gray), None, []

    primary_idx = max(external_indices, key=lambda idx: cv2.contourArea(contours[idx]))
    primary_contour = contours[primary_idx]
    if cv2.contourArea(primary_contour) < min_area_px:
        return np.zeros_like(gray), None, []

    # Collect internal through-hole contours belonging to the primary component.
    # Only treat an internal contour as a machined hole if its interior matches
    # the background intensity; dark surface pits/rust stay in the part mask.
    hole_contours: list[np.ndarray] = []
    for idx, h in enumerate(hierarchy_arr):
        if h[3] == primary_idx and cv2.contourArea(contours[idx]) >= 100.0:
            hole_mask = np.zeros_like(gray)
            cv2.drawContours(hole_mask, [contours[idx]], -1, 255, thickness=cv2.FILLED)
            hole_mean = float(np.mean(gray[hole_mask > 0]))
            if abs(hole_mean - bg_median) < 25.0:
                hole_contours.append(contours[idx])

    # Build filled component mask with holes carved out.
    mask = np.zeros_like(gray)
    cv2.drawContours(mask, [primary_contour], -1, 255, thickness=cv2.FILLED)
    if hole_contours:
        cv2.drawContours(mask, hole_contours, -1, 0, thickness=cv2.FILLED)

    return mask, primary_contour, hole_contours


def _compute_metrics(
    gray: np.ndarray,
    mask: np.ndarray,
    contour: np.ndarray,
    hole_contours: list[np.ndarray],
    config: InspectionConfig,
) -> ComponentMetrics:
    """Compute geometric, dimensional, and surface intensity metrics."""
    area_px = float(cv2.contourArea(contour))
    perimeter = float(cv2.arcLength(contour, True))
    circularity = (
        (4.0 * math.pi * area_px) / (perimeter * perimeter)
        if perimeter > 0.0
        else 0.0
    )

    hull = cv2.convexHull(contour)
    hull_area = float(cv2.contourArea(hull))
    solidity = area_px / hull_area if hull_area > 0.0 else 0.0

    (_, _), (rect_w, rect_h), _ = cv2.minAreaRect(contour)
    width_px = max(rect_w, rect_h)
    height_px = min(rect_w, rect_h)
    aspect_ratio = width_px / height_px if height_px > 0.0 else 0.0

    width_mm = width_px / config.pixels_per_mm
    height_mm = height_px / config.pixels_per_mm

    component_pixels = gray[mask > 0]
    mean_intensity = float(np.mean(component_pixels)) if component_pixels.size else 0.0
    intensity_std = float(np.std(component_pixels)) if component_pixels.size else 0.0

    return ComponentMetrics(
        area_px=round(area_px, 2),
        width_px=round(width_px, 2),
        height_px=round(height_px, 2),
        width_mm=round(width_mm, 3),
        height_mm=round(height_mm, 3),
        circularity=round(min(circularity, 1.0), 4),
        solidity=round(min(solidity, 1.0), 4),
        aspect_ratio=round(aspect_ratio, 4),
        hole_count=len(hole_contours),
        mean_intensity=round(mean_intensity, 2),
        intensity_std=round(intensity_std, 2),
    )


def _check_dimensions_and_features(
    contour: np.ndarray,
    metrics: ComponentMetrics,
    config: InspectionConfig,
) -> list[Defect]:
    """Validate dimensional tolerances, hole count, and shape circularity."""
    defects: list[Defect] = []
    x, y, w, h = cv2.boundingRect(contour)
    part_bbox = BoundingBox(x=x, y=y, width=w, height=h)

    if config.expected_width_mm is not None:
        delta_w = abs(metrics.width_mm - config.expected_width_mm)
        if delta_w > config.dimension_tolerance_mm:
            defects.append(
                Defect(
                    defect_type=DefectType.DIMENSION_OUT_OF_SPEC,
                    severity=Severity.HIGH,
                    confidence=0.95,
                    area_px=metrics.area_px,
                    bbox=part_bbox,
                    description=(
                        f"Width {metrics.width_mm:.2f} mm out of spec "
                        f"(expected {config.expected_width_mm:.2f} ± "
                        f"{config.dimension_tolerance_mm:.2f} mm)"
                    ),
                )
            )

    if config.expected_height_mm is not None:
        delta_h = abs(metrics.height_mm - config.expected_height_mm)
        if delta_h > config.dimension_tolerance_mm:
            defects.append(
                Defect(
                    defect_type=DefectType.DIMENSION_OUT_OF_SPEC,
                    severity=Severity.HIGH,
                    confidence=0.95,
                    area_px=metrics.area_px,
                    bbox=part_bbox,
                    description=(
                        f"Height {metrics.height_mm:.2f} mm out of spec "
                        f"(expected {config.expected_height_mm:.2f} ± "
                        f"{config.dimension_tolerance_mm:.2f} mm)"
                    ),
                )
            )

    if (
        config.expected_hole_count is not None
        and metrics.hole_count != config.expected_hole_count
    ):
        defects.append(
            Defect(
                defect_type=DefectType.MISSING_FEATURE,
                severity=Severity.CRITICAL,
                confidence=0.98,
                area_px=metrics.area_px,
                bbox=part_bbox,
                description=(
                    f"Detected {metrics.hole_count} bore/hole(s), "
                    f"expected {config.expected_hole_count}"
                ),
            )
        )

    if (
        config.min_circularity is not None
        and metrics.circularity < config.min_circularity
    ):
        defects.append(
            Defect(
                defect_type=DefectType.DEFORMATION,
                severity=Severity.HIGH,
                confidence=0.90,
                area_px=metrics.area_px,
                bbox=part_bbox,
                description=(
                    f"Circularity {metrics.circularity:.3f} below "
                    f"minimum {config.min_circularity:.3f}"
                ),
            )
        )

    return defects


def _detect_scratches(
    gray: np.ndarray,
    interior_mask: np.ndarray,
    config: InspectionConfig,
) -> list[Defect]:
    """Detect linear surface scratches using morphological black-hat & top-hat."""
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    enhanced = cv2.max(blackhat, tophat)
    enhanced = cv2.bitwise_and(enhanced, enhanced, mask=interior_mask)

    _, scratch_bin = cv2.threshold(enhanced, 22, 255, cv2.THRESH_BINARY)
    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    scratch_bin = cv2.morphologyEx(scratch_bin, cv2.MORPH_CLOSE, close_kernel)

    contours, _ = cv2.findContours(
        scratch_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    defects: list[Defect] = []
    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < 12.0:
            continue
        (_, _), (rw, rh), _ = cv2.minAreaRect(cnt)
        length = max(rw, rh)
        thickness = max(min(rw, rh), 1.0)
        ratio = length / thickness

        if (
            length >= config.scratch_min_length_px
            and ratio >= config.scratch_min_aspect_ratio
        ):
            bx, by, bw, bh = cv2.boundingRect(cnt)
            severity = Severity.HIGH if length >= config.scratch_min_length_px * 2 else Severity.MEDIUM
            confidence = min(0.96, 0.65 + (ratio / 20.0))
            defects.append(
                Defect(
                    defect_type=DefectType.SURFACE_SCRATCH,
                    severity=severity,
                    confidence=round(confidence, 2),
                    area_px=round(area, 1),
                    bbox=BoundingBox(x=bx, y=by, width=bw, height=bh),
                    description=f"Surface scratch ({length:.0f} px long)",
                )
            )
    return defects


def _detect_pits(
    gray: np.ndarray,
    interior_mask: np.ndarray,
    config: InspectionConfig,
) -> list[Defect]:
    """Detect localized surface pits, gouges, or dark contamination spots."""
    smooth_bg = cv2.medianBlur(gray, 21)
    dark_diff = cv2.subtract(smooth_bg, gray)
    dark_diff = cv2.bitwise_and(dark_diff, dark_diff, mask=interior_mask)

    _, pit_bin = cv2.threshold(
        dark_diff, config.pit_contrast_threshold, 255, cv2.THRESH_BINARY
    )
    contours, _ = cv2.findContours(
        pit_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    defects: list[Defect] = []
    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < config.pit_min_area_px:
            continue
        (_, _), (rw, rh), _ = cv2.minAreaRect(cnt)
        length = max(rw, rh)
        thickness = max(min(rw, rh), 1.0)
        # Skip elongated features already handled by scratch detector.
        if length / thickness >= config.scratch_min_aspect_ratio and length >= config.scratch_min_length_px:
            continue

        bx, by, bw, bh = cv2.boundingRect(cnt)
        severity = Severity.HIGH if area >= config.pit_min_area_px * 4 else Severity.MEDIUM
        defects.append(
            Defect(
                defect_type=DefectType.PITTING,
                severity=severity,
                confidence=0.88,
                area_px=round(area, 1),
                bbox=BoundingBox(x=bx, y=by, width=bw, height=bh),
                description=f"Surface pit/spot ({area:.0f} px²)",
            )
        )
    return defects


def _detect_rust(
    bgr: np.ndarray,
    interior_mask: np.ndarray,
    config: InspectionConfig,
) -> list[Defect]:
    """Detect oxidation/rust discoloration in HSV color space."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    # Rust/oxidation typically falls in warm orange-brown hues (H: 4..26 in OpenCV).
    lower_rust = np.array([4, 65, 45], dtype=np.uint8)
    upper_rust = np.array([26, 255, 235], dtype=np.uint8)
    rust_mask = cv2.inRange(hsv, lower_rust, upper_rust)
    rust_mask = cv2.bitwise_and(rust_mask, rust_mask, mask=interior_mask)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    rust_mask = cv2.morphologyEx(rust_mask, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(
        rust_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    defects: list[Defect] = []
    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < config.rust_min_area_px:
            continue
        bx, by, bw, bh = cv2.boundingRect(cnt)
        severity = Severity.HIGH if area >= config.rust_min_area_px * 4 else Severity.MEDIUM
        defects.append(
            Defect(
                defect_type=DefectType.CORROSION_RUST,
                severity=severity,
                confidence=0.91,
                area_px=round(area, 1),
                bbox=BoundingBox(x=bx, y=by, width=bw, height=bh),
                description=f"Oxidation/rust patch ({area:.0f} px²)",
            )
        )
    return defects


def _detect_edge_burrs(
    mask: np.ndarray,
    config: InspectionConfig,
) -> list[Defect]:
    """Detect protruding edge burrs by comparing raw mask against smoothed mask."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    smoothed = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    protrusions = cv2.subtract(mask, smoothed)

    # Filter out thin boundary anti-aliasing rings by opening with a 5x5 kernel.
    noise_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    protrusions = cv2.morphologyEx(protrusions, cv2.MORPH_OPEN, noise_kernel)

    contours, _ = cv2.findContours(
        protrusions, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    defects: list[Defect] = []
    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < config.burr_min_area_px:
            continue
        bx, by, bw, bh = cv2.boundingRect(cnt)
        defects.append(
            Defect(
                defect_type=DefectType.EDGE_BURR,
                severity=Severity.MEDIUM,
                confidence=0.84,
                area_px=round(area, 1),
                bbox=BoundingBox(x=bx, y=by, width=bw, height=bh),
                description=f"Edge burr/protrusion ({area:.0f} px²)",
            )
        )
    return defects


def annotate_image(
    bgr: np.ndarray,
    report: InspectionReport,
    contour: np.ndarray | None = None,
) -> np.ndarray:
    """Draw inspection overlay (component contour, defect boxes, status banner)."""
    annotated = bgr.copy()

    if contour is not None:
        cv2.drawContours(annotated, [contour], -1, (255, 200, 0), 2)

    for defect in report.defects:
        b = defect.bbox
        color = (0, 0, 255) if defect.severity in {Severity.HIGH, Severity.CRITICAL} else (0, 165, 255)
        cv2.rectangle(annotated, (b.x, b.y), (b.x + b.width, b.y + b.height), color, 2)
        label = f"{defect.defect_type.value} ({defect.confidence:.0%})"
        cv2.putText(
            annotated,
            label,
            (b.x, max(18, b.y - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )

    banner_color = (0, 160, 0) if report.passed else (0, 0, 200)
    cv2.rectangle(annotated, (0, 0), (annotated.shape[1], 32), banner_color, cv2.FILLED)
    banner_text = f"{report.status.value} | Defects: {len(report.defects)}"
    if report.metrics is not None:
        banner_text += (
            f" | {report.metrics.width_mm:.2f}x{report.metrics.height_mm:.2f} mm"
            f" | Holes: {report.metrics.hole_count}"
        )
    cv2.putText(
        annotated,
        banner_text,
        (10, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return annotated


def inspect_array(
    image: np.ndarray,
    config: InspectionConfig | None = None,
    image_path: str | None = None,
    output_annotated_path: str | Path | None = None,
) -> InspectionReport:
    """Run full visual quality inspection on an in-memory BGR or grayscale image."""
    cfg = config or InspectionConfig()
    bgr = (
        cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        if image.ndim == 2
        else image
    )
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    mask, primary_contour, hole_contours = _segment_component(
        gray, cfg.min_component_area_px
    )
    if primary_contour is None:
        report = InspectionReport(
            image_path=image_path,
            status=QualityStatus.FAIL,
            passed=False,
            defects=[
                Defect(
                    defect_type=DefectType.NO_COMPONENT_FOUND,
                    severity=Severity.CRITICAL,
                    confidence=1.0,
                    area_px=0.0,
                    bbox=BoundingBox(x=0, y=0, width=bgr.shape[1], height=bgr.shape[0]),
                    description="No metal component detected in inspection frame.",
                )
            ],
            metrics=None,
            summary="FAIL: No component found in frame.",
        )
        if output_annotated_path is not None:
            out_path = Path(output_annotated_path)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_path), annotate_image(bgr, report))
        return report

    metrics = _compute_metrics(gray, mask, primary_contour, hole_contours, cfg)

    # Erode mask slightly so outer boundary & hole rims don't trigger interior surface defects.
    erode_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    interior_mask = cv2.erode(mask, erode_kernel, iterations=1)

    defects: list[Defect] = []
    defects.extend(_check_dimensions_and_features(primary_contour, metrics, cfg))
    defects.extend(_detect_scratches(gray, interior_mask, cfg))
    defects.extend(_detect_pits(gray, interior_mask, cfg))
    defects.extend(_detect_rust(bgr, interior_mask, cfg))
    defects.extend(_detect_edge_burrs(mask, cfg))

    passed = len(defects) <= cfg.max_allowed_defects
    status = QualityStatus.PASS if passed else QualityStatus.FAIL
    summary = (
        f"PASS: Component meets quality specifications "
        f"({metrics.width_mm:.2f}x{metrics.height_mm:.2f} mm, {metrics.hole_count} hole(s))."
        if passed
        else f"FAIL: Detected {len(defects)} defect(s): "
        + ", ".join(d.defect_type.value for d in defects)
    )

    report = InspectionReport(
        image_path=image_path,
        status=status,
        passed=passed,
        defects=defects,
        metrics=metrics,
        summary=summary,
    )

    if output_annotated_path is not None:
        out_path = Path(output_annotated_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        annotated = annotate_image(bgr, report, contour=primary_contour)
        cv2.imwrite(str(out_path), annotated)

    return report


def inspect_image(
    image_path: str | Path,
    config: InspectionConfig | None = None,
    output_annotated_path: str | Path | None = None,
) -> InspectionReport:
    """Load an image file from disk and run visual quality inspection."""
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")

    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Unable to decode image: {path}")

    return inspect_array(
        bgr,
        config=config,
        image_path=str(path),
        output_annotated_path=output_annotated_path,
    )


def inspect_batch(
    input_dir: str | Path,
    config: InspectionConfig | None = None,
    output_dir: str | Path | None = None,
) -> list[InspectionReport]:
    """Inspect all supported component images in a directory."""
    in_path = Path(input_dir)
    if not in_path.is_dir():
        raise NotADirectoryError(f"Input directory not found: {in_path}")

    image_files = sorted(
        p for p in in_path.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    reports: list[InspectionReport] = []
    out_path = Path(output_dir) if output_dir is not None else None
    for img_file in image_files:
        annotated_target = (
            out_path / f"{img_file.stem}_inspected.png"
            if out_path is not None
            else None
        )
        reports.append(
            inspect_image(
                img_file,
                config=config,
                output_annotated_path=annotated_target,
            )
        )
    return reports
