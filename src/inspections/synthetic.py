"""Synthetic metal auto component image generator for testing and demos."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def generate_metal_washer(
    size: tuple[int, int] = (400, 400),
    outer_radius: int = 120,
    inner_radius: int = 42,
    include_hole: bool = True,
    add_scratch: bool = False,
    add_pit: bool = False,
    add_rust: bool = False,
    add_burr: bool = False,
    seed: int = 42,
) -> np.ndarray:
    """Generate a synthetic brushed-metal auto washer/bushing on a dark conveyor."""
    rng = np.random.default_rng(seed)
    h, w = size
    cx, cy = w // 2, h // 2

    # Dark matte conveyor belt background with subtle sensor noise.
    img = np.full((h, w, 3), (28, 30, 32), dtype=np.uint8)
    bg_noise = rng.integers(-4, 5, size=(h, w, 3), dtype=np.int16)
    img = np.clip(img.astype(np.int16) + bg_noise, 0, 255).astype(np.uint8)

    # Brushed steel surface texture.
    metal_base = np.full((h, w, 3), (185, 190, 195), dtype=np.int16)
    row_streaks = rng.integers(-6, 7, size=(h, 1, 1), dtype=np.int16)
    metal_texture = np.clip(metal_base + row_streaks, 0, 255).astype(np.uint8)

    part_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(part_mask, (cx, cy), outer_radius, 255, thickness=cv2.FILLED)
    if include_hole:
        cv2.circle(part_mask, (cx, cy), inner_radius, 0, thickness=cv2.FILLED)

    if add_burr:
        # Add a jagged metallic protrusion on the outer rim.
        burr_pts = np.array(
            [
                [cx + outer_radius - 3, cy - 8],
                [cx + outer_radius + 18, cy - 2],
                [cx + outer_radius + 14, cy + 9],
                [cx + outer_radius - 3, cy + 8],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(part_mask, [burr_pts], 255)

    img[part_mask > 0] = metal_texture[part_mask > 0]

    if add_scratch:
        cv2.line(
            img,
            (cx - 85, cy - 45),
            (cx - 20, cy - 75),
            (70, 72, 75),
            thickness=2,
            lineType=cv2.LINE_AA,
        )

    if add_pit:
        cv2.circle(img, (cx + 62, cy + 48), 7, (55, 55, 58), thickness=cv2.FILLED)

    if add_rust:
        # Warm orange-brown oxidation patch in BGR.
        cv2.circle(img, (cx - 60, cy + 55), 14, (35, 95, 165), thickness=cv2.FILLED)

    return img


def create_sample_dataset(output_dir: str | Path) -> list[Path]:
    """Write a set of clean and defective sample component images to disk."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    samples: dict[str, np.ndarray] = {
        "washer_01_pass.png": generate_metal_washer(),
        "washer_02_scratch.png": generate_metal_washer(add_scratch=True),
        "washer_03_pit.png": generate_metal_washer(add_pit=True),
        "washer_04_rust.png": generate_metal_washer(add_rust=True),
        "washer_05_burr.png": generate_metal_washer(add_burr=True),
        "washer_06_missing_bore.png": generate_metal_washer(include_hole=False),
        "washer_07_undersized.png": generate_metal_washer(outer_radius=95),
    }

    written: list[Path] = []
    for filename, img in samples.items():
        target = out / filename
        cv2.imwrite(str(target), img)
        written.append(target)
    return written
