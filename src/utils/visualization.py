"""Visualization utilities for 23 CSXA landmarks, bounding boxes, and EDA plots (Milestone M1)."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")  # Headless-safe backend for local Windows and Google Colab
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd
from PIL import Image

VERTEBRA_COLORS = {
    "C2": "#FF3B30",  # Red
    "C3": "#FF9500",  # Orange
    "C4": "#FFCC00",  # Yellow
    "C5": "#34C759",  # Green
    "C6": "#00C7BE",  # Teal
    "C7": "#007AFF",  # Blue
}

VERTEBRA_GROUPS = {
    "C2": [0, 1, 2],
    "C3": [3, 4, 5, 6],
    "C4": [7, 8, 9, 10],
    "C5": [11, 12, 13, 14],
    "C6": [15, 16, 17, 18],
    "C7": [19, 20, 21, 22],
}


def draw_landmarks_overlay(
    image_path: str | Path,
    keypoints_xy: np.ndarray,
    landmark_names: List[str],
    bbox_xyxy: Optional[Tuple[float, float, float, float]] = None,
    title: Optional[str] = None,
    save_path: Optional[str | Path] = None,
    show_indices: bool = True,
) -> None:
    """Render 23 anatomical landmarks, vertebral outlines, C2/C7 endplates, and bbox on an X-ray."""
    img = Image.open(image_path).convert("RGB")
    img_np = np.asarray(img)

    fig, ax = plt.subplots(figsize=(6.5, 8.0), dpi=130)
    ax.imshow(img_np)

    # Draw bounding box if provided
    if bbox_xyxy is not None:
        x1, y1, x2, y2 = bbox_xyxy
        rect = patches.Rectangle(
            (x1, y1),
            x2 - x1,
            y2 - y1,
            linewidth=1.5,
            edgecolor="#00FFAA",
            facecolor="none",
            linestyle="--",
            label="Spine BBox",
        )
        ax.add_patch(rect)

    # Draw vertebral outlines & color-coded landmarks
    for v_name, idxs in VERTEBRA_GROUPS.items():
        color = VERTEBRA_COLORS[v_name]
        pts = keypoints_xy[idxs]
        valid = np.all(np.isfinite(pts), axis=1)
        if not np.any(valid):
            continue

        if v_name == "C2" and np.all(valid):
            # Connect C2 bottom left -> bottom right -> centroid -> bottom left
            poly = pts[[0, 1, 2, 0]]
            ax.plot(poly[:, 0], poly[:, 1], color=color, linewidth=1.3, alpha=0.85)
        elif len(idxs) == 4 and np.all(valid):
            # Indices: [top left, top right, bottom left, bottom right] -> loop TL->TR->BR->BL->TL
            poly = pts[[0, 1, 3, 2, 0]]
            ax.plot(poly[:, 0], poly[:, 1], color=color, linewidth=1.3, alpha=0.85)

        ax.scatter(
            pts[valid, 0],
            pts[valid, 1],
            s=28,
            c=color,
            edgecolors="black",
            linewidths=0.6,
            zorder=5,
            label=v_name,
        )

        if show_indices:
            for local_i, global_idx in enumerate(idxs):
                if valid[local_i]:
                    ax.text(
                        pts[local_i, 0] + 4,
                        pts[local_i, 1] - 4,
                        str(global_idx),
                        color="white",
                        fontsize=6.5,
                        fontweight="bold",
                        bbox=dict(facecolor="black", alpha=0.55, pad=0.6, edgecolor="none"),
                        zorder=6,
                    )

    # Highlight C2 and C7 inferior endplates used for Cobb C2-C7 angle
    if np.all(np.isfinite(keypoints_xy[[0, 1]])):
        ax.plot(
            keypoints_xy[[0, 1], 0],
            keypoints_xy[[0, 1], 1],
            color="#FF0055",
            linewidth=2.4,
            linestyle="-",
            zorder=7,
            label="C2 Inf. Endplate",
        )
    if np.all(np.isfinite(keypoints_xy[[21, 22]])):
        ax.plot(
            keypoints_xy[[21, 22], 0],
            keypoints_xy[[21, 22], 1],
            color="#00D4FF",
            linewidth=2.4,
            linestyle="-",
            zorder=7,
            label="C7 Inf. Endplate",
        )

    ax.set_title(title or Path(image_path).name, fontsize=10, fontweight="bold")
    ax.axis("off")
    ax.legend(loc="upper right", fontsize=7, framealpha=0.75)
    plt.tight_layout()

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_eda_distributions(records_df: pd.DataFrame, output_dir: str | Path) -> Path:
    """Generate a 2x2 EDA summary figure (curvature, age, gender, image resolution)."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    save_path = out / "eda_distributions.png"

    valid_df = records_df[records_df["is_valid"]].copy()
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), dpi=130)

    # 1. Curvature distribution
    curv_counts = valid_df["curvature"].value_counts()
    axes[0, 0].bar(curv_counts.index.astype(str), curv_counts.values, color="#2E86AB", edgecolor="black")
    axes[0, 0].set_title("Cervical Curvature Distribution (Modified Toyama)", fontweight="bold")
    axes[0, 0].set_ylabel("Number of X-rays")
    axes[0, 0].tick_params(axis="x", rotation=20)

    # 2. Age histogram
    ages = valid_df["age"].dropna()
    if not ages.empty:
        axes[0, 1].hist(ages, bins=min(15, max(5, len(ages) // 3)), color="#F18F01", edgecolor="black", alpha=0.85)
    axes[0, 1].set_title("Patient Age Distribution", fontweight="bold")
    axes[0, 1].set_xlabel("Age (years)")
    axes[0, 1].set_ylabel("Count")

    # 3. Gender breakdown
    gender_counts = valid_df["gender"].replace("", "Unknown").value_counts()
    axes[1, 0].bar(gender_counts.index.astype(str), gender_counts.values, color=["#C73E1D", "#3B1F2B", "#888888"][: len(gender_counts)], edgecolor="black")
    axes[1, 0].set_title("Gender Distribution", fontweight="bold")
    axes[1, 0].set_ylabel("Count")

    # 4. Resolution scatter
    axes[1, 1].scatter(valid_df["width"], valid_df["height"], alpha=0.7, color="#3A7D44", edgecolors="black", s=35)
    axes[1, 1].set_title("Image Resolution Distribution (Width vs Height)", fontweight="bold")
    axes[1, 1].set_xlabel("Width (px)")
    axes[1, 1].set_ylabel("Height (px)")
    axes[1, 1].grid(True, linestyle="--", alpha=0.4)

    plt.suptitle(f"CSXA V3.0 Exploratory Data Analysis (Valid N = {len(valid_df)})", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(save_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return save_path
