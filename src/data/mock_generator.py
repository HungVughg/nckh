"""Synthetic CSXA V3.0 dataset generator (PNG + exact LabelMe JSON + Excel metadata) for local testing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter

CURVATURE_PROFILES = {
    "Lordotic": lambda t: -28.0 * np.sin(np.pi * t),  # Anterior convexity (leftward bow)
    "Straight": lambda t: -3.0 * np.sin(np.pi * t),
    "Sigmoid1": lambda t: 18.0 * np.sin(2.0 * np.pi * t),  # Upper posterior convexity
    "Sigmoid2": lambda t: -18.0 * np.sin(2.0 * np.pi * t),  # Lower posterior convexity
    "Kyphotic": lambda t: 28.0 * np.sin(np.pi * t),  # Posterior convexity (rightward bow)
}


def _build_synthetic_spine_keypoints(
    width: int,
    height: int,
    curvature: str,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate anatomically plausible 23 cervical spine landmarks (C2-C7) facing left."""
    cx_base = width * rng.uniform(0.42, 0.54)
    y_top = height * rng.uniform(0.18, 0.24)
    y_bot = height * rng.uniform(0.74, 0.82)

    curve_fn = CURVATURE_PROFILES[curvature]
    scale_jitter = rng.uniform(0.85, 1.18)

    # 6 vertebrae centers: C2, C3, C4, C5, C6, C7
    ts = np.linspace(0.0, 1.0, 6)
    ys = y_top + ts * (y_bot - y_top)
    xs = cx_base + scale_jitter * curve_fn(ts) + rng.normal(0.0, 1.5, size=6)

    # Tangent slopes to rotate each vertebral body naturally along the spine curve
    dxs = np.gradient(xs)
    dys = np.gradient(ys)
    angles = np.arctan2(-dxs, dys)  # 0 means vertical column

    kpts = np.zeros((23, 2), dtype=np.float64)

    # Vertebral dimensions in pixels
    v_w = width * rng.uniform(0.095, 0.115)
    v_h = (y_bot - y_top) / 7.8

    def _rot(dx: float, dy: float, theta: float) -> Tuple[float, float]:
        c, s = np.cos(theta), np.sin(theta)
        return dx * c - dy * s, dx * s + dy * c

    # C2: bottom left (0), bottom right (1), centroid (2)
    c2_x, c2_y, th2 = xs[0], ys[0], angles[0]
    bl_dx, bl_dy = _rot(-v_w * 0.52, v_h * 0.55, th2)
    br_dx, br_dy = _rot(v_w * 0.52, v_h * 0.55, th2)
    kpts[0] = [c2_x + bl_dx, c2_y + bl_dy]
    kpts[1] = [c2_x + br_dx, c2_y + br_dy]
    kpts[2] = [c2_x, c2_y]

    # C3..C7: top left, top right, bottom left, bottom right
    for i in range(1, 6):
        vx, vy, th = xs[i], ys[i], angles[i]
        hw = v_w * (0.48 + 0.025 * i)
        hh = v_h * 0.48
        offsets = [(-hw, -hh), (hw, -hh), (-hw, hh), (hw, hh)]
        base_idx = 3 + (i - 1) * 4
        for j, (ox, oy) in enumerate(offsets):
            rx, ry = _rot(ox, oy, th)
            kpts[base_idx + j] = [vx + rx, vy + ry]

    return kpts


def _render_synthetic_xray(
    width: int,
    height: int,
    keypoints_xy: np.ndarray,
    rng: np.random.Generator,
) -> Image.Image:
    """Render a grayscale radiograph-like synthetic lateral cervical spine image."""
    # Soft background gradient (darker air on left/anterior, brighter neck soft tissue on right/posterior)
    x_grid = np.linspace(0.0, 1.0, width)[None, :]
    y_grid = np.linspace(0.0, 1.0, height)[:, None]
    bg = 25.0 + 75.0 * np.clip((x_grid - 0.18) / 0.65, 0.0, 1.0) + 25.0 * y_grid
    bg = np.clip(bg, 0, 255).astype(np.uint8)

    img = Image.fromarray(bg, mode="L")
    draw = ImageDraw.Draw(img)

    # Draw C2 body + odontoid hint
    c2_bl, c2_br, c2_c = keypoints_xy[0], keypoints_xy[1], keypoints_xy[2]
    c2_top = c2_c + (c2_c - 0.5 * (c2_bl + c2_br)) * 1.4
    draw.polygon(
        [tuple(c2_bl), tuple(c2_br), (c2_top[0] + 10, c2_top[1]), (c2_top[0] - 10, c2_top[1])],
        fill=int(rng.integers(155, 190)),
        outline=220,
    )

    # Draw C3..C7 rectangular vertebral bodies
    for start_idx in (3, 7, 11, 15, 19):
        tl, tr, bl, br = keypoints_xy[start_idx : start_idx + 4]
        draw.polygon(
            [tuple(tl), tuple(tr), tuple(br), tuple(bl)],
            fill=int(rng.integers(150, 195)),
            outline=225,
        )

    # Add linear calibration scale on right edge (mimicking real CSXA radiographs)
    sx = width - 28
    draw.line([(sx, 90), (sx, height - 90)], fill=235, width=2)
    for y_tick in range(90, height - 89, 25):
        draw.line([(sx - 8, y_tick), (sx, y_tick)], fill=235, width=1)

    # Apply realistic blur + radiographic Gaussian grain noise
    img = img.filter(ImageFilter.GaussianBlur(radius=1.8))
    arr = np.asarray(img, dtype=np.float32)
    arr += rng.normal(0.0, 7.5, size=arr.shape)
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="L")


def generate_mock_csxa_dataset(
    output_dir: str | Path,
    landmark_names: List[str],
    num_samples: int = 30,
    seed: int = 42,
) -> Dict[str, Path]:
    """Generate a CSXA V3.0-compatible mock dataset (datasets-PNG, datasets-JSON, dataset.xlsx)."""
    rng = np.random.default_rng(seed)
    out_root = Path(output_dir)
    img_dir = out_root / "datasets-PNG"
    json_dir = out_root / "datasets-JSON"
    img_dir.mkdir(parents=True, exist_ok=True)
    json_dir.mkdir(parents=True, exist_ok=True)

    curvatures = list(CURVATURE_PROFILES.keys())
    excel_rows = []

    for idx in range(1, num_samples + 1):
        gender_code = int(rng.choice([0, 1], p=[0.36, 0.64]))  # Matches CSXA ~64.5% female
        age = int(rng.integers(18, 82))
        stem = f"{idx:04d}{gender_code}{age:02d}"
        curvature = curvatures[(idx - 1) % len(curvatures)]

        width = int(rng.choice([512, 600, 640]))
        height = int(rng.choice([640, 768, 800]))
        pixel_equivalent = round(float(rng.uniform(4.2, 6.0)), 4)  # px per mm

        kpts = _build_synthetic_spine_keypoints(width, height, curvature, rng)
        img = _render_synthetic_xray(width, height, kpts, rng)

        img_path = img_dir / f"{stem}.png"
        json_path = json_dir / f"{stem}.json"
        img.save(img_path)

        shapes = [
            {
                "label": name,
                "points": [[round(float(kpts[i, 0]), 2), round(float(kpts[i, 1]), 2)]],
                "group_id": None,
                "shape_type": "point",
                "flags": {},
            }
            for i, name in enumerate(landmark_names)
        ]
        labelme_payload = {
            "version": "5.3.1",
            "flags": {},
            "shapes": shapes,
            "imagePath": img_path.name,
            "imageData": None,
            "imageHeight": height,
            "imageWidth": width,
        }
        with json_path.open("w", encoding="utf-8") as f:
            json.dump(labelme_payload, f, indent=2)

        # Signed angle between C2 inferior endplate and C7 inferior endplate (lordosis positive)
        u = kpts[1] - kpts[0]
        v = kpts[22] - kpts[21]
        cobb_deg = float(np.degrees(np.arctan2(u[1] * v[0] - u[0] * v[1], np.dot(u, v))))

        excel_rows.append(
            {
                "image_id": stem,
                "gender": "Female" if gender_code == 1 else "Male",
                "age": age,
                "curvature": curvature,
                "pixel_equivalent": pixel_equivalent,
                "C2-7 Cobb": round(cobb_deg, 3),
            }
        )

    excel_path = out_root / "dataset.xlsx"
    pd.DataFrame(excel_rows).to_excel(excel_path, index=False)

    return {
        "root": out_root,
        "images_dir": img_dir,
        "labels_dir": json_dir,
        "metadata_excel": excel_path,
    }
