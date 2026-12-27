"""Convert CSXA V3.0 23-keypoint LabelMe annotations to Ultralytics YOLO11-Pose format & create fixed splits."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

from .csxa_io import get_image_size, load_labelme_keypoints


def compute_spine_bbox(
    keypoints_xy: np.ndarray,
    img_w: int,
    img_h: int,
    padding_ratio: float = 0.12,
) -> Tuple[float, float, float, float]:
    """Compute a padded bounding box (x_min, y_min, x_max, y_max) enclosing all valid keypoints."""
    valid_mask = np.isfinite(keypoints_xy[:, 0]) & np.isfinite(keypoints_xy[:, 1])
    if not np.any(valid_mask):
        raise ValueError("Cannot compute bounding box: no finite keypoints.")

    pts = keypoints_xy[valid_mask]
    x_min, y_min = float(np.min(pts[:, 0])), float(np.min(pts[:, 1]))
    x_max, y_max = float(np.max(pts[:, 0])), float(np.max(pts[:, 1]))

    box_w = max(x_max - x_min, 1.0)
    box_h = max(y_max - y_min, 1.0)
    pad_x = box_w * padding_ratio
    pad_y = box_h * padding_ratio

    x1 = max(0.0, x_min - pad_x)
    y1 = max(0.0, y_min - pad_y)
    x2 = min(float(img_w), x_max + pad_x)
    y2 = min(float(img_h), y_max + pad_y)
    return x1, y1, x2, y2


def keypoints_to_yolo_pose_line(
    keypoints_xy: np.ndarray,
    visibility: np.ndarray,
    img_w: int,
    img_h: int,
    padding_ratio: float = 0.12,
    class_id: int = 0,
) -> str:
    """Format 23 keypoints + enclosing bbox as a single Ultralytics YOLO11-Pose annotation line."""
    x1, y1, x2, y2 = compute_spine_bbox(keypoints_xy, img_w, img_h, padding_ratio=padding_ratio)

    cx = ((x1 + x2) / 2.0) / img_w
    cy = ((y1 + y2) / 2.0) / img_h
    bw = (x2 - x1) / img_w
    bh = (y2 - y1) / img_h

    tokens = [f"{class_id}", f"{cx:.6f}", f"{cy:.6f}", f"{bw:.6f}", f"{bh:.6f}"]
    for (x, y), v in zip(keypoints_xy, visibility):
        if int(v) > 0 and np.isfinite(x) and np.isfinite(y):
            xn = float(np.clip(x / img_w, 0.0, 1.0))
            yn = float(np.clip(y / img_h, 0.0, 1.0))
            tokens.extend([f"{xn:.6f}", f"{yn:.6f}", str(int(v))])
        else:
            tokens.extend(["0.000000", "0.000000", "0"])

    return " ".join(tokens)


def yolo_pose_line_to_pixels(
    line: str,
    img_w: int,
    img_h: int,
    num_keypoints: int = 23,
) -> Tuple[Tuple[float, float, float, float], np.ndarray, np.ndarray]:
    """Decode a YOLO11-Pose label line back into pixel bbox (x1, y1, x2, y2), keypoints (N, 2), and visibility."""
    parts = line.strip().split()
    expected_len = 5 + num_keypoints * 3
    if len(parts) != expected_len:
        raise ValueError(f"Expected {expected_len} tokens in YOLO-Pose line, got {len(parts)}")

    cx, cy, bw, bh = [float(v) for v in parts[1:5]]
    x1 = (cx - bw / 2.0) * img_w
    y1 = (cy - bh / 2.0) * img_h
    x2 = (cx + bw / 2.0) * img_w
    y2 = (cy + bh / 2.0) * img_h

    kpts = np.zeros((num_keypoints, 2), dtype=np.float64)
    vis = np.zeros((num_keypoints,), dtype=np.int64)
    kpt_tokens = parts[5:]
    for i in range(num_keypoints):
        kpts[i, 0] = float(kpt_tokens[3 * i]) * img_w
        kpts[i, 1] = float(kpt_tokens[3 * i + 1]) * img_h
        vis[i] = int(float(kpt_tokens[3 * i + 2]))

    return (x1, y1, x2, y2), kpts, vis


def _safe_stratify_labels(series: pd.Series, min_count: int = 3) -> Optional[pd.Series]:
    """Return stratification labels if every class has enough samples, otherwise None."""
    if series.isna().all():
        return None
    filled = series.fillna("Unknown").astype(str)
    counts = filled.value_counts()
    if len(counts) < 2 or int(counts.min()) < min_count:
        return None
    return filled


def create_stratified_splits(
    records_df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    stratify_col: str = "curvature",
    group_col: str = "patient_id",
) -> pd.DataFrame:
    """Create reproducible, leakage-free patient-level stratified train/val/test splits."""
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0, atol=1e-6):
        raise ValueError("train_ratio + val_ratio + test_ratio must sum to 1.0")

    valid_df = records_df[records_df["is_valid"]].copy().reset_index(drop=True)
    if len(valid_df) < 5:
        raise ValueError(f"Not enough valid samples ({len(valid_df)}) to split into train/val/test.")

    if group_col not in valid_df.columns:
        valid_df[group_col] = valid_df["stem"]

    # Group at patient/subject level so no patient can ever leak across train/val/test
    group_df = (
        valid_df.groupby(group_col, sort=True)
        .agg(
            strat_label=(stratify_col, lambda s: s.mode().iloc[0] if not s.mode().empty else "Unknown"),
            angle_approx=("c2_c7_cobb_approx_deg", "mean"),
        )
        .reset_index()
    )

    strat = _safe_stratify_labels(group_df["strat_label"], min_count=3)
    if strat is None and group_df["angle_approx"].notna().all() and len(group_df) >= 15:
        # Fallback: stratify by C2-C7 angle quantiles when Excel curvature labels are unavailable
        try:
            binned = pd.qcut(group_df["angle_approx"], q=min(4, len(group_df) // 5), labels=False, duplicates="drop")
            strat = _safe_stratify_labels(binned, min_count=3)
        except Exception:
            strat = None

    holdout_ratio = val_ratio + test_ratio
    train_groups, holdout_groups = train_test_split(
        group_df,
        test_size=holdout_ratio,
        random_state=seed,
        stratify=strat,
    )

    rel_test_ratio = test_ratio / holdout_ratio
    holdout_strat = _safe_stratify_labels(holdout_groups["strat_label"], min_count=2)
    val_groups, test_groups = train_test_split(
        holdout_groups,
        test_size=rel_test_ratio,
        random_state=seed,
        stratify=holdout_strat,
    )

    group_to_split: Dict[str, str] = {}
    for gid in train_groups[group_col]:
        group_to_split[str(gid)] = "train"
    for gid in val_groups[group_col]:
        group_to_split[str(gid)] = "val"
    for gid in test_groups[group_col]:
        group_to_split[str(gid)] = "test"

    valid_df["split"] = valid_df[group_col].astype(str).map(group_to_split)

    # Assert strict zero-leakage between splits
    train_pids = set(valid_df.loc[valid_df["split"] == "train", group_col].astype(str))
    val_pids = set(valid_df.loc[valid_df["split"] == "val", group_col].astype(str))
    test_pids = set(valid_df.loc[valid_df["split"] == "test", group_col].astype(str))
    assert not (train_pids & val_pids), "Patient leakage detected between train and val!"
    assert not (train_pids & test_pids), "Patient leakage detected between train and test!"
    assert not (val_pids & test_pids), "Patient leakage detected between val and test!"

    return valid_df


def export_yolo_dataset(
    splits_df: pd.DataFrame,
    output_dir: str | Path,
    landmark_names: List[str],
    padding_ratio: float = 0.12,
    flip_idx: Optional[List[int]] = None,
    copy_images: bool = True,
) -> Dict[str, Path]:
    """Export YOLO11-Pose directory layout (images/, labels/, splits.csv, yolo_dataset.yaml)."""
    out_root = Path(output_dir)
    for split in ("train", "val", "test"):
        (out_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_root / "labels" / split).mkdir(parents=True, exist_ok=True)

    exported_rows = []
    for _, row in splits_df.iterrows():
        split = str(row["split"])
        stem = str(row["stem"])
        img_src = Path(str(row["image_path"]))
        json_src = Path(str(row["json_path"]))

        img_w, img_h = get_image_size(img_src)
        parsed = load_labelme_keypoints(json_src, landmark_names)
        if parsed.errors:
            raise ValueError(f"Refusing to export invalid sample {stem}: {parsed.errors}")

        yolo_line = keypoints_to_yolo_pose_line(
            parsed.keypoints_xy,
            parsed.visibility,
            img_w=img_w,
            img_h=img_h,
            padding_ratio=padding_ratio,
        )

        img_dst = out_root / "images" / split / img_src.name
        lbl_dst = out_root / "labels" / split / f"{stem}.txt"

        if copy_images:
            shutil.copy2(img_src, img_dst)
        lbl_dst.write_text(yolo_line + "\n", encoding="utf-8")

        row_dict = row.to_dict()
        row_dict["yolo_image_path"] = str(img_dst)
        row_dict["yolo_label_path"] = str(lbl_dst)
        exported_rows.append(row_dict)

    splits_csv = out_root / "splits.csv"
    pd.DataFrame(exported_rows).to_csv(splits_csv, index=False, encoding="utf-8-sig")

    if flip_idx is None:
        flip_idx = [1, 0, 2, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17, 20, 19, 22, 21]

    dataset_yaml = out_root / "yolo_dataset.yaml"
    yaml_content = {
        "path": str(out_root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "kpt_shape": [len(landmark_names), 3],
        "flip_idx": flip_idx,
        "names": {0: "cervical_spine"},
    }
    with dataset_yaml.open("w", encoding="utf-8") as f:
        yaml.safe_dump(yaml_content, f, sort_keys=False, allow_unicode=True)

    return {
        "output_dir": out_root,
        "splits_csv": splits_csv,
        "dataset_yaml": dataset_yaml,
    }
