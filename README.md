# inspections

Automated visual quality inspection for small metal auto components in a factory setting.

## Features

- **Automatic Component Segmentation**: Supports both bright metal parts on a dark conveyor and dark silhouettes on a backlit stage using Otsu thresholding and morphological filtering.
- **Dimensional & Geometric Verification**: Measures width, height (in pixels and calibrated millimeters via `pixels_per_mm`), circularity, solidity, and internal bore/hole count.
- **Surface & Edge Defect Detection**:
  - Linear surface scratches (morphological black-hat/top-hat + aspect-ratio filtering)
  - Pitting and dark contamination spots (local median background subtraction)
  - Oxidation / rust patches (HSV hue/saturation analysis)
  - Edge burrs / protrusions (morphological boundary smoothing comparison)
- **Annotated Output & JSON Reporting**: Generates annotated inspection images with bounding boxes and PASS/FAIL banners, plus structured Pydantic/JSON reports.

## Quick Start

Run the built-in synthetic factory demo:

```bash
uv run inspections demo
```

Inspect a single image or a folder of component images:

```bash
uv run inspections check path/to/images \
  --pixels-per-mm 20.0 \
  --expected-width-mm 12.0 \
  --expected-height-mm 12.0 \
  --expected-holes 1 \
  --output-dir out/annotated \
  --report-json out/report.json
```

Run the test suite:

```bash
uv run pytest
```
