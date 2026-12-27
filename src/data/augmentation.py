"""Coordinate-preserving image augmentations and visual verification for CSXA 23-keypoint X-rays (Week 5)."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from src.utils.visualization import VERTEBRA_COLORS, VERTEBRA_GROUPS


def letterbox_image_and_keypoints(
    image: np.ndarray,
    keypoints_xy: np.ndarray,
    target_size: int = 640,
    fill_value: int = 114,
) -> Tuple[np.ndarray, np.ndarray, DictMeta]:
    """Resize with preserved aspect ratio + centered padding and transform keypoints identically."""
    h, w = image.shape[:2]
    scale = min(target_size / float(w), target_size / float(h))
    new_w = int(round(w * scale))
    new_h = int(round(h * scale))

    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    pad_w = target_size - new_w
    pad_h = target_size - new_h
    pad_left = pad_w // 2
    pad_top = pad_h // 2
    pad_right = pad_w - pad_left
    pad_bottom = pad_h - pad_top

    if resized.ndim == 2:
        border_val: Tuple[int, ...] | int = int(fill_value)
    else:
        border_val = tuple([int(fill_value)] * resized.shape[2])

    canvas = cv2.copyMakeBorder(
        resized,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        borderType=cv2.BORDER_CONSTANT,
        value=border_val,
    )

    kpts_out = keypoints_xy.astype(np.float64).copy()
    kpts_out[:, 0] = kpts_out[:, 0] * (new_w / float(w)) + pad_left
    kpts_out[:, 1] = kpts_out[:, 1] * (new_h / float(h)) + pad_top

    meta = {
        "orig_w": w,
        "orig_h": h,
        "new_w": new_w,
        "new_h": new_h,
        "scale_x": new_w / float(w),
        "scale_y": new_h / float(h),
        "pad_left": pad_left,
        "pad_top": pad_top,
        "target_size": target_size,
    }
    return canvas, kpts_out, meta


DictMeta = dict


def unletterbox_keypoints(keypoints_xy: np.ndarray, meta: DictMeta) -> np.ndarray:
    """Invert letterbox transformation to recover original pixel coordinates."""
    kpts = keypoints_xy.astype(np.float64).copy()
    kpts[:, 0] = (kpts[:, 0] - float(meta["pad_left"])) / float(meta["scale_x"])
    kpts[:, 1] = (kpts[:, 1] - float(meta["pad_top"])) / float(meta["scale_y"])
    return kpts


def apply_clahe_xray(
    image: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply gentle CLAHE contrast enhancement tailored to low-contrast lateral cervical X-rays."""
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    if image.ndim == 2:
        return clahe.apply(image)
    # Apply to luminance channel only if RGB
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    enhanced = clahe.apply(gray)
    return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)


def rotate_image_and_keypoints(
    image: np.ndarray,
    keypoints_xy: np.ndarray,
    angle_deg: float,
    border_value: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Rotate image counter-clockwise by angle_deg around center and transform 23 keypoints identically."""
    h, w = image.shape[:2]
    center = (w / 2.0, h / 2.0)
    rot_mat = cv2.getRotationMatrix2D(center, angle_deg, 1.0)

    border = int(border_value) if image.ndim == 2 else tuple([int(border_value)] * image.shape[2])
    rotated = cv2.warpAffine(image, rot_mat, (w, h), flags=cv2.INTER_LINEAR, borderValue=border)

    ones = np.ones((keypoints_xy.shape[0], 1), dtype=np.float64)
    hom = np.hstack([keypoints_xy.astype(np.float64), ones])
    kpts_rot = hom @ rot_mat.T
    return rotated, kpts_rot


def flip_horizontal_image_and_keypoints(
    image: np.ndarray,
    keypoints_xy: np.ndarray,
    flip_idx: List[int],
) -> Tuple[np.ndarray, np.ndarray]:
    """Horizontally flip image and keypoints while swapping left/right anatomical labels via flip_idx."""
    h, w = image.shape[:2]
    flipped_img = cv2.flip(image, 1)

    kpts_flipped = keypoints_xy.astype(np.float64).copy()
    kpts_flipped[:, 0] = (w - 1.0) - kpts_flipped[:, 0]
    kpts_swapped = kpts_flipped[np.asarray(flip_idx, dtype=np.int64)]
    return flipped_img, kpts_swapped


def _plot_panel(ax: plt.Axes, img: np.ndarray, kpts: np.ndarray, title: str) -> None:
    if img.ndim == 2:
        ax.imshow(img, cmap="gray")
    else:
        ax.imshow(img)
    for v_name, idxs in VERTEBRA_GROUPS.items():
        pts = kpts[idxs]
        color = VERTEBRA_COLORS[v_name]
        ax.scatter(pts[:, 0], pts[:, 1], s=20, c=color, edgecolors="black", linewidths=0.5, zorder=5)
        if v_name == "C2":
            poly = pts[[0, 1, 2, 0]]
            ax.plot(poly[:, 0], poly[:, 1], color=color, linewidth=1.1)
        else:
            poly = pts[[0, 1, 3, 2, 0]]
            ax.plot(poly[:, 0], poly[:, 1], color=color, linewidth=1.1)
    # Mark keypoint 0 (C2 bottom left) and 21 (C7 bottom left) to visually verify orientation/swap
    ax.text(kpts[0, 0] + 4, kpts[0, 1], "0", color="yellow", fontsize=8, fontweight="bold")
    ax.text(kpts[21, 0] + 4, kpts[21, 1], "21", color="cyan", fontsize=8, fontweight="bold")
    ax.set_title(title, fontsize=9, fontweight="bold")
    ax.axis("off")


def visualize_augmentation_checks(
    image_path: str | Path,
    keypoints_xy: np.ndarray,
    flip_idx: List[int],
    save_path: str | Path,
    target_size: int = 640,
    angle_deg: float = 8.0,
) -> Path:
    """Create a 2x2 verification grid showing coordinate preservation under medical augmentations."""
    img_rgb = np.asarray(Image.open(image_path).convert("RGB"))
    lb_img, lb_kpts, _ = letterbox_image_and_keypoints(img_rgb, keypoints_xy, target_size=target_size)
    rot_img, rot_kpts = rotate_image_and_keypoints(apply_clahe_xray(lb_img), lb_kpts, angle_deg=angle_deg)
    flip_img, flip_kpts = flip_horizontal_image_and_keypoints(lb_img, lb_kpts, flip_idx=flip_idx)

    fig, axes = plt.subplots(2, 2, figsize=(10, 10), dpi=130)
    _plot_panel(axes[0, 0], img_rgb, keypoints_xy, f"1. Original ({img_rgb.shape[1]}x{img_rgb.shape[0]})")
    _plot_panel(axes[0, 1], lb_img, lb_kpts, f"2. Letterbox ({target_size}x{target_size})")
    _plot_panel(axes[1, 0], rot_img, rot_kpts, f"3. CLAHE + Rotate ({angle_deg:+.1f} deg)")
    _plot_panel(axes[1, 1], flip_img, flip_kpts, "4. H-Flip + Swapped flip_idx (Ref only)")

    plt.suptitle(f"Augmentation Coordinate Check: {Path(image_path).name}", fontsize=11, fontweight="bold")
    plt.tight_layout()
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out
