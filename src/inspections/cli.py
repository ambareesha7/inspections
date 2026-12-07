"""Command-line interface for factory metal component visual inspections."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from inspections.models import InspectionConfig
from inspections.pipeline import inspect_batch, inspect_image
from inspections.synthetic import create_sample_dataset


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="inspections",
        description="Visual quality inspection for small metal auto components.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    check_cmd = subparsers.add_parser(
        "check",
        help="Inspect a single image or a directory of component images.",
    )
    check_cmd.add_argument("target", type=Path, help="Image file or directory path.")
    check_cmd.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory to save annotated inspection images.",
    )
    check_cmd.add_argument(
        "--report-json",
        type=Path,
        default=None,
        help="Optional path to write JSON inspection report(s).",
    )
    check_cmd.add_argument(
        "--pixels-per-mm",
        type=float,
        default=20.0,
        help="Camera calibration scale (pixels per millimeter).",
    )
    check_cmd.add_argument(
        "--expected-width-mm",
        type=float,
        default=None,
        help="Expected component width in millimeters.",
    )
    check_cmd.add_argument(
        "--expected-height-mm",
        type=float,
        default=None,
        help="Expected component height in millimeters.",
    )
    check_cmd.add_argument(
        "--tolerance-mm",
        type=float,
        default=0.5,
        help="Allowed dimensional tolerance in millimeters.",
    )
    check_cmd.add_argument(
        "--expected-holes",
        type=int,
        default=None,
        help="Expected number of internal bores/holes.",
    )

    demo_cmd = subparsers.add_parser(
        "demo",
        help="Generate synthetic sample parts and run a full demo inspection.",
    )
    demo_cmd.add_argument(
        "--output-dir",
        type=Path,
        default=Path("demo_output"),
        help="Directory for generated sample parts and annotated results.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point for the `inspections` CLI."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "demo":
        samples_dir = args.output_dir / "samples"
        annotated_dir = args.output_dir / "annotated"
        create_sample_dataset(samples_dir)
        config = InspectionConfig(
            pixels_per_mm=20.0,
            expected_width_mm=12.0,
            expected_height_mm=12.0,
            dimension_tolerance_mm=0.5,
            expected_hole_count=1,
            min_circularity=0.80,
        )
        reports = inspect_batch(samples_dir, config=config, output_dir=annotated_dir)
        for report in reports:
            name = Path(report.image_path).name if report.image_path else "unknown"
            print(f"[{report.status.value}] {name}: {report.summary}")
        passed_count = sum(1 for r in reports if r.passed)
        print(f"\nSummary: {passed_count}/{len(reports)} passed. Annotated images in {annotated_dir}")
        return 0

    config = InspectionConfig(
        pixels_per_mm=args.pixels_per_mm,
        expected_width_mm=args.expected_width_mm,
        expected_height_mm=args.expected_height_mm,
        dimension_tolerance_mm=args.tolerance_mm,
        expected_hole_count=args.expected_holes,
    )

    target: Path = args.target
    if target.is_dir():
        reports = inspect_batch(target, config=config, output_dir=args.output_dir)
    elif target.is_file():
        annotated_file = (
            args.output_dir / f"{target.stem}_inspected.png"
            if args.output_dir is not None
            else None
        )
        reports = [
            inspect_image(target, config=config, output_annotated_path=annotated_file)
        ]
    else:
        print(f"Error: target not found: {target}", file=sys.stderr)
        return 2

    for report in reports:
        name = Path(report.image_path).name if report.image_path else "frame"
        print(f"[{report.status.value}] {name}: {report.summary}")

    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        payload = [r.model_dump(mode="json") for r in reports]
        args.report_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return 0 if all(r.passed for r in reports) else 1
