"""Comprehensive 23-landmark evaluation metrics (MRE px/mm, SDR, PCK, per-landmark & per-vertebra error analysis)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.utils.visualization import VERTEBRA_COLORS, VERTEBRA_GROUPS


@dataclass
class LandmarkEvalResult:
    """Structured evaluation outputs for 23 anatomical landmarks (Milestone M2 & M5)."""

    overall: Dict[str, Any]
    per_landmark_df: pd.DataFrame
    per_vertebra_df: pd.DataFrame
    per_sample_df: pd.DataFrame
    radial_errors_px: np.ndarray  # shape (N, 23)
    radial_errors_mm: Optional[np.ndarray]  # shape (N, 23) or None


def compute_landmark_metrics(
    pred_kpts: np.ndarray,
    gt_kpts: np.ndarray,
    landmark_names: List[str],
    stems: Optional[Sequence[str]] = None,
    detected_mask: Optional[np.ndarray] = None,
    pixel_equivalent: Optional[np.ndarray] = None,
    pixel_eq_is_px_per_mm: bool = True,
    sdr_thresholds_px: Sequence[float] = (5.0, 10.0, 15.0, 20.0),
    sdr_thresholds_mm: Sequence[float] = (1.0, 2.0, 3.0, 4.0),
    pck_alphas: Sequence[float] = (0.02, 0.05, 0.10),
) -> LandmarkEvalResult:
    """Compute MRE, SD, median, P95, SDR, PCK overall, per-landmark, per-vertebra, and per-sample.

    Args:
        pred_kpts: Predicted pixel coordinates, shape (N, 23, 2).
        gt_kpts: Ground-truth pixel coordinates, shape (N, 23, 2).
        landmark_names: Canonical ordered list of 23 CSXA landmark names.
        stems: Optional sample identifiers, length N.
        detected_mask: Optional boolean array (N,) marking whether spine box was detected.
        pixel_equivalent: Optional array (N,) giving pixel scale per image.
        pixel_eq_is_px_per_mm: If True (CSXA Fig. 5 y = px / real_mm), mm = px / pixel_equivalent;
            if False (mm / px), mm = px * pixel_equivalent.
    """
    pred = np.asarray(pred_kpts, dtype=np.float64)
    gt = np.asarray(gt_kpts, dtype=np.float64)
    if pred.shape != gt.shape or pred.ndim != 3 or pred.shape[2] != 2:
        raise ValueError(f"Expected pred & gt of shape (N, K, 2), got {pred.shape} vs {gt.shape}")

    n, k, _ = gt.shape
    if k != len(landmark_names):
        raise ValueError(f"Expected {len(landmark_names)} landmarks, got {k}")

    if stems is None:
        stems = [f"sample_{i:04d}" for i in range(n)]
    if detected_mask is None:
        detected_mask = np.all(np.isfinite(pred), axis=(1, 2))
    else:
        detected_mask = np.asarray(detected_mask, dtype=bool)

    radial_px = np.linalg.norm(pred - gt, axis=-1)  # (N, K), NaN if undetected

    # Physical millimeter error conversion (when pixel_equivalent is available and > 0)
    radial_mm: Optional[np.ndarray] = None
    valid_mm_mask = np.zeros((n,), dtype=bool)
    if pixel_equivalent is not None:
        pe = np.asarray(pixel_equivalent, dtype=np.float64)
        valid_mm_mask = np.isfinite(pe) & (pe > 0) & detected_mask
        if np.any(valid_mm_mask):
            radial_mm = np.full_like(radial_px, np.nan)
            scale = pe[valid_mm_mask, None]
            if pixel_eq_is_px_per_mm:
                radial_mm[valid_mm_mask] = radial_px[valid_mm_mask] / scale
            else:
                radial_mm[valid_mm_mask] = radial_px[valid_mm_mask] * scale

    # Spine bounding-box diagonal per sample for scale-invariant PCK
    gt_min = np.nanmin(gt, axis=1)
    gt_max = np.nanmax(gt, axis=1)
    bbox_diag = np.linalg.norm(gt_max - gt_min, axis=-1)  # (N,)
    norm_err = radial_px / np.maximum(bbox_diag[:, None], 1e-6)

    valid_px_vals = radial_px[np.isfinite(radial_px)]
    overall: Dict[str, Any] = {
        "num_samples": int(n),
        "num_detected": int(np.sum(detected_mask)),
        "detection_rate_pct": round(100.0 * float(np.mean(detected_mask)), 2),
        "mre_px": round(float(np.mean(valid_px_vals)), 4) if valid_px_vals.size else None,
        "sd_px": round(float(np.std(valid_px_vals)), 4) if valid_px_vals.size else None,
        "median_px": round(float(np.median(valid_px_vals)), 4) if valid_px_vals.size else None,
        "p95_px": round(float(np.percentile(valid_px_vals, 95)), 4) if valid_px_vals.size else None,
    }

    for thr in sdr_thresholds_px:
        overall[f"sdr_{thr:g}px_pct"] = (
            round(100.0 * float(np.mean(valid_px_vals <= thr)), 2) if valid_px_vals.size else None
        )

    valid_norm_vals = norm_err[np.isfinite(norm_err)]
    for alpha in pck_alphas:
        overall[f"pck_{alpha:g}_pct"] = (
            round(100.0 * float(np.mean(valid_norm_vals <= alpha)), 2) if valid_norm_vals.size else None
        )

    if radial_mm is not None:
        valid_mm_vals = radial_mm[np.isfinite(radial_mm)]
        overall["num_samples_with_mm"] = int(np.sum(valid_mm_mask))
        overall["mre_mm"] = round(float(np.mean(valid_mm_vals)), 4)
        overall["sd_mm"] = round(float(np.std(valid_mm_vals)), 4)
        overall["median_mm"] = round(float(np.median(valid_mm_vals)), 4)
        overall["p95_mm"] = round(float(np.percentile(valid_mm_vals, 95)), 4)
        for thr in sdr_thresholds_mm:
            overall[f"sdr_{thr:g}mm_pct"] = round(100.0 * float(np.mean(valid_mm_vals <= thr)), 2)

    # Per-landmark error table (all 23 landmarks)
    lm_rows = []
    for j, name in enumerate(landmark_names):
        col_px = radial_px[:, j]
        v_px = col_px[np.isfinite(col_px)]
        vertebra = name.split()[0]
        row: Dict[str, Any] = {
            "index": j,
            "landmark": name,
            "vertebra": vertebra,
            "mre_px": round(float(np.mean(v_px)), 4) if v_px.size else np.nan,
            "sd_px": round(float(np.std(v_px)), 4) if v_px.size else np.nan,
            "median_px": round(float(np.median(v_px)), 4) if v_px.size else np.nan,
            "p95_px": round(float(np.percentile(v_px, 95)), 4) if v_px.size else np.nan,
            "sdr_10px_pct": round(100.0 * float(np.mean(v_px <= 10.0)), 2) if v_px.size else np.nan,
        }
        if radial_mm is not None:
            col_mm = radial_mm[:, j]
            v_mm = col_mm[np.isfinite(col_mm)]
            row["mre_mm"] = round(float(np.mean(v_mm)), 4) if v_mm.size else np.nan
            row["sd_mm"] = round(float(np.std(v_mm)), 4) if v_mm.size else np.nan
            row["sdr_2mm_pct"] = round(100.0 * float(np.mean(v_mm <= 2.0)), 2) if v_mm.size else np.nan
            row["sdr_3mm_pct"] = round(100.0 * float(np.mean(v_mm <= 3.0)), 2) if v_mm.size else np.nan
        lm_rows.append(row)
    per_landmark_df = pd.DataFrame(lm_rows)

    # Per-vertebra summary (C2..C7)
    vert_rows = []
    for v_name, idxs in VERTEBRA_GROUPS.items():
        v_px = radial_px[:, idxs]
        v_px = v_px[np.isfinite(v_px)]
        v_row: Dict[str, Any] = {
            "vertebra": v_name,
            "num_landmarks": len(idxs),
            "mre_px": round(float(np.mean(v_px)), 4) if v_px.size else np.nan,
            "sd_px": round(float(np.std(v_px)), 4) if v_px.size else np.nan,
            "median_px": round(float(np.median(v_px)), 4) if v_px.size else np.nan,
        }
        if radial_mm is not None:
            v_mm = radial_mm[:, idxs]
            v_mm = v_mm[np.isfinite(v_mm)]
            v_row["mre_mm"] = round(float(np.mean(v_mm)), 4) if v_mm.size else np.nan
            v_row["sdr_2mm_pct"] = round(100.0 * float(np.mean(v_mm <= 2.0)), 2) if v_mm.size else np.nan
        vert_rows.append(v_row)
    per_vertebra_df = pd.DataFrame(vert_rows)

    # Per-sample summary for worst-case failure analysis
    sample_rows = []
    for i in range(n):
        row_px = radial_px[i]
        v_px = row_px[np.isfinite(row_px)]
        s_row: Dict[str, Any] = {
            "stem": str(stems[i]),
            "detected": bool(detected_mask[i]),
            "mean_error_px": round(float(np.mean(v_px)), 4) if v_px.size else np.nan,
            "max_error_px": round(float(np.max(v_px)), 4) if v_px.size else np.nan,
            "worst_landmark": landmark_names[int(np.nanargmax(row_px))] if v_px.size else "UNDETECTED",
        }
        if radial_mm is not None and np.any(np.isfinite(radial_mm[i])):
            s_row["mean_error_mm"] = round(float(np.nanmean(radial_mm[i])), 4)
        sample_rows.append(s_row)
    per_sample_df = pd.DataFrame(sample_rows).sort_values(
        by=["detected", "mean_error_px"], ascending=[True, False], na_position="first"
    ).reset_index(drop=True)

    return LandmarkEvalResult(
        overall=overall,
        per_landmark_df=per_landmark_df,
        per_vertebra_df=per_vertebra_df,
        per_sample_df=per_sample_df,
        radial_errors_px=radial_px,
        radial_errors_mm=radial_mm,
    )


def plot_per_landmark_errors(per_landmark_df: pd.DataFrame, save_path: str | Path, use_mm: bool = False) -> Path:
    """Plot bar chart with SD error bars across all 23 CSXA landmarks grouped/colored by vertebra."""
    metric_col = "mre_mm" if (use_mm and "mre_mm" in per_landmark_df.columns and per_landmark_df["mre_mm"].notna().any()) else "mre_px"
    sd_col = "sd_mm" if metric_col == "mre_mm" else "sd_px"
    unit = "mm" if metric_col == "mre_mm" else "px"

    colors = [VERTEBRA_COLORS.get(v, "#555555") for v in per_landmark_df["vertebra"]]
    x = np.arange(len(per_landmark_df))

    fig, ax = plt.subplots(figsize=(14, 5.5), dpi=130)
    ax.bar(
        x,
        per_landmark_df[metric_col],
        yerr=per_landmark_df[sd_col],
        color=colors,
        edgecolor="black",
        linewidth=0.6,
        capsize=3,
        alpha=0.9,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(per_landmark_df["landmark"], rotation=45, ha="right", fontsize=8)
    ax.set_ylabel(f"Mean Radial Error ({unit})")
    ax.set_title(f"Per-Landmark Localization Error Across 23 Anatomical Points ({unit})", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.45)

    plt.tight_layout()
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out


def save_landmark_eval_report(result: LandmarkEvalResult, output_dir: str | Path, title: str = "YOLO11-Pose Baseline") -> Dict[str, Path]:
    """Save complete Milestone M2/M5 evaluation tables, worst-case failure list, charts, and Markdown report."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    overall_json = out / "overall_metrics.json"
    per_lm_csv = out / "per_landmark_errors.csv"
    per_vert_csv = out / "per_vertebra_errors.csv"
    per_sample_csv = out / "per_sample_errors.csv"
    report_md = out / "evaluation_report.md"

    with overall_json.open("w", encoding="utf-8") as f:
        json.dump(result.overall, f, indent=2, ensure_ascii=False)

    result.per_landmark_df.to_csv(per_lm_csv, index=False, encoding="utf-8-sig")
    result.per_vertebra_df.to_csv(per_vert_csv, index=False, encoding="utf-8-sig")
    result.per_sample_df.to_csv(per_sample_csv, index=False, encoding="utf-8-sig")

    plot_px = plot_per_landmark_errors(result.per_landmark_df, out / "per_landmark_error_px.png", use_mm=False)
    plot_mm = None
    if result.radial_errors_mm is not None:
        plot_mm = plot_per_landmark_errors(result.per_landmark_df, out / "per_landmark_error_mm.png", use_mm=True)

    o = result.overall
    hardest = result.per_landmark_df.sort_values("mre_px", ascending=False).head(5)

    lines = [
        f"# Báo cáo Đánh giá Định vị 23 Điểm chuẩn: {title}",
        "",
        "## 1. Kết quả tổng thể",
        f"- Số ảnh đánh giá: **{o['num_samples']}** (Tỷ lệ phát hiện vùng cột sống: **{o['detection_rate_pct']}%**)",
        f"- **MRE (px)**: `{o['mre_px']} ± {o['sd_px']} px` (Median: `{o['median_px']} px`, P95: `{o['p95_px']} px`)",
        f"- **SDR (px)**: ≤5px `{o.get('sdr_5px_pct')}%` | ≤10px `{o.get('sdr_10px_pct')}%` | ≤15px `{o.get('sdr_15px_pct')}%` | ≤20px `{o.get('sdr_20px_pct')}%`",
        f"- **PCK**: @0.02 `{o.get('pck_0.02_pct')}%` | @0.05 `{o.get('pck_0.05_pct')}%` | @0.10 `{o.get('pck_0.1_pct')}%`",
    ]
    if "mre_mm" in o:
        lines.extend(
            [
                f"- **MRE (mm)**: `{o['mre_mm']} ± {o['sd_mm']} mm` (Median: `{o['median_mm']} mm`, P95: `{o['p95_mm']} mm`)",
                f"- **SDR (mm)**: ≤1mm `{o.get('sdr_1mm_pct')}%` | ≤2mm `{o.get('sdr_2mm_pct')}%` | ≤3mm `{o.get('sdr_3mm_pct')}%` | ≤4mm `{o.get('sdr_4mm_pct')}%`",
            ]
        )

    lines.extend(["", "## 2. Top 5 điểm chuẩn có sai số cao nhất (Điểm khó)"])
    for _, r in hardest.iterrows():
        mm_str = f" | {r['mre_mm']} mm" if "mre_mm" in r and pd.notna(r["mre_mm"]) else ""
        lines.append(f"- `{r['landmark']}` (idx {int(r['index'])}): **{r['mre_px']} ± {r['sd_px']} px**{mm_str}")

    lines.extend(["", "## 3. Sai số trung bình theo từng đốt sống (C2–C7)"])
    for _, r in result.per_vertebra_df.iterrows():
        mm_str = f" | {r['mre_mm']} mm (SDR≤2mm: {r['sdr_2mm_pct']}%)" if "mre_mm" in r and pd.notna(r["mre_mm"]) else ""
        lines.append(f"- **{r['vertebra']}**: {r['mre_px']} ± {r['sd_px']} px{mm_str}")

    report_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    out_paths = {
        "overall_json": overall_json,
        "per_landmark_csv": per_lm_csv,
        "per_vertebra_csv": per_vert_csv,
        "per_sample_csv": per_sample_csv,
        "report_md": report_md,
        "plot_px": plot_px,
    }
    if plot_mm is not None:
        out_paths["plot_mm"] = plot_mm
    return out_paths
