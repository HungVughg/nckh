"""Statistical evaluation metrics and Bland-Altman plots for C2-C7 Cobb angle prediction (Week 19 / M5)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class CobbAngleEvalResult:
    """Comprehensive quantitative evaluation of C2-C7 Cobb angle predictions."""

    overall: Dict[str, Any]
    per_curvature_df: pd.DataFrame
    per_sample_df: pd.DataFrame
    abs_errors_deg: np.ndarray  # shape (N,), NaN where invalid


def compute_icc_2_1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute two-way random effects, absolute agreement, single-measure ICC(2,1) (Shrout & Fleiss, 1979).

    Unlike Pearson r, ICC(2,1) penalizes systematic bias (e.g. +3 deg constant offset) and is the
    standard clinical agreement metric in orthopedic spinal alignment studies.
    """
    a = np.asarray(y_true, dtype=np.float64)
    b = np.asarray(y_pred, dtype=np.float64)
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    n = len(a)
    if n < 3:
        return float("nan")

    data = np.column_stack([a, b])  # (n, k=2)
    k = 2
    grand_mean = float(np.mean(data))
    row_means = np.mean(data, axis=1, keepdims=True)
    col_means = np.mean(data, axis=0, keepdims=True)

    ss_rows = float(k * np.sum((row_means - grand_mean) ** 2))
    ss_cols = float(n * np.sum((col_means - grand_mean) ** 2))
    ss_total = float(np.sum((data - grand_mean) ** 2))
    ss_err = max(0.0, ss_total - ss_rows - ss_cols)

    ms_r = ss_rows / (n - 1)
    ms_c = ss_cols / (k - 1)
    ms_e = ss_err / ((n - 1) * (k - 1))

    denom = ms_r + (k - 1) * ms_e + (k * (ms_c - ms_e) / n)
    if abs(denom) < 1e-12:
        return 1.0 if np.allclose(a, b, atol=1e-9) else float("nan")
    return float((ms_r - ms_e) / denom)


def paired_significance_test(
    baseline_errors: np.ndarray,
    proposed_errors: np.ndarray,
) -> Dict[str, Any]:
    """Run paired Wilcoxon signed-rank test & paired t-test comparing per-sample errors (baseline vs proposed)."""
    e_base = np.asarray(baseline_errors, dtype=np.float64)
    e_prop = np.asarray(proposed_errors, dtype=np.float64)
    mask = np.isfinite(e_base) & np.isfinite(e_prop)
    e_base, e_prop = e_base[mask], e_prop[mask]
    n = len(e_base)

    if n < 3:
        return {
            "n_paired": int(n),
            "mean_improvement": None,
            "wilcoxon_p": None,
            "ttest_p": None,
            "significant_p05": False,
        }

    diff = e_base - e_prop  # Positive means proposed has LOWER error (better!)
    mean_imp = float(np.mean(diff))

    if np.allclose(diff, 0.0, atol=1e-12):
        w_p, t_p = 1.0, 1.0
    else:
        try:
            _, w_p = stats.wilcoxon(e_base, e_prop, alternative="two-sided", zero_method="wilcox")
            w_p = float(w_p)
        except Exception:
            w_p = float("nan")
        try:
            _, t_p = stats.ttest_rel(e_base, e_prop)
            t_p = float(t_p)
        except Exception:
            t_p = float("nan")

    return {
        "n_paired": int(n),
        "mean_improvement": round(mean_imp, 4),
        "wilcoxon_p": round(w_p, 6) if math.isfinite(w_p) else None,
        "ttest_p": round(t_p, 6) if math.isfinite(t_p) else None,
        "significant_p05": bool(math.isfinite(w_p) and w_p < 0.05 and mean_imp > 0),
    }


def compute_cobb_angle_metrics(
    pred_angles_deg: np.ndarray,
    gt_angles_deg: np.ndarray,
    curvatures: Optional[Sequence[str]] = None,
    stems: Optional[Sequence[str]] = None,
    tolerances_deg: Sequence[float] = (2.0, 3.0, 5.0),
) -> CobbAngleEvalResult:
    """Compute full clinical statistics for C2-C7 Cobb angle predictions (MAE, RMSE, Bias, LoA, r, ICC)."""
    pred = np.asarray(pred_angles_deg, dtype=np.float64)
    gt = np.asarray(gt_angles_deg, dtype=np.float64)
    if pred.shape != gt.shape or pred.ndim != 1:
        raise ValueError(f"Expected 1D arrays of matching length, got {pred.shape} vs {gt.shape}")

    n = len(gt)
    stems_arr = [str(s) for s in stems] if stems is not None else [f"sample_{i:04d}" for i in range(n)]
    curv_arr = [str(c) for c in curvatures] if curvatures is not None else ["Unknown"] * n

    valid_mask = np.isfinite(pred) & np.isfinite(gt)
    diff = pred - gt  # Signed error (Pred - GT)
    abs_err = np.abs(diff)

    p_v, g_v = pred[valid_mask], gt[valid_mask]
    d_v, ae_v = diff[valid_mask], abs_err[valid_mask]

    if len(p_v) >= 2 and np.std(p_v) > 1e-12 and np.std(g_v) > 1e-12:
        r_val, r_p = stats.pearsonr(g_v, p_v)
        pearson_r = round(float(r_val), 4)
        pearson_p = float(r_p)
    else:
        pearson_r, pearson_p = None, None

    icc = compute_icc_2_1(g_v, p_v)
    bias = float(np.mean(d_v)) if len(d_v) else float("nan")
    sd_diff = float(np.std(d_v, ddof=1)) if len(d_v) > 1 else 0.0
    loa_low = bias - 1.96 * sd_diff if math.isfinite(bias) else float("nan")
    loa_high = bias + 1.96 * sd_diff if math.isfinite(bias) else float("nan")

    # R^2 coefficient of determination
    ss_res = float(np.sum((g_v - p_v) ** 2)) if len(p_v) else float("nan")
    ss_tot = float(np.sum((g_v - np.mean(g_v)) ** 2)) if len(p_v) else float("nan")
    r2 = round(1.0 - ss_res / ss_tot, 4) if (len(p_v) >= 2 and ss_tot > 1e-12) else None

    overall: Dict[str, Any] = {
        "num_total": int(n),
        "num_valid": int(np.sum(valid_mask)),
        "valid_rate_pct": round(100.0 * float(np.mean(valid_mask)), 2) if n else 0.0,
        "mae_deg": round(float(np.mean(ae_v)), 4) if len(ae_v) else None,
        "rmse_deg": round(float(np.sqrt(np.mean(d_v**2))), 4) if len(d_v) else None,
        "median_ae_deg": round(float(np.median(ae_v)), 4) if len(ae_v) else None,
        "p95_ae_deg": round(float(np.percentile(ae_v, 95)), 4) if len(ae_v) else None,
        "mean_bias_deg": round(bias, 4) if math.isfinite(bias) else None,
        "sd_bias_deg": round(sd_diff, 4) if math.isfinite(bias) else None,
        "loa_lower_deg": round(loa_low, 4) if math.isfinite(loa_low) else None,
        "loa_upper_deg": round(loa_high, 4) if math.isfinite(loa_high) else None,
        "pearson_r": pearson_r,
        "pearson_p": pearson_p,
        "r2": r2,
        "icc_2_1": round(icc, 4) if math.isfinite(icc) else None,
    }
    for tol in tolerances_deg:
        overall[f"within_{tol:g}deg_pct"] = (
            round(100.0 * float(np.mean(ae_v <= tol)), 2) if len(ae_v) else None
        )

    per_sample_df = pd.DataFrame(
        {
            "stem": stems_arr,
            "curvature": curv_arr,
            "valid": valid_mask,
            "gt_cobb_deg": np.round(gt, 3),
            "pred_cobb_deg": np.round(pred, 3),
            "signed_error_deg": np.round(diff, 3),
            "abs_error_deg": np.round(abs_err, 3),
        }
    ).sort_values(by=["valid", "abs_error_deg"], ascending=[True, False], na_position="first").reset_index(drop=True)

    # Breakdown by Modified Toyama cervical curvature group
    curv_rows = []
    valid_df = per_sample_df[per_sample_df["valid"]]
    for group_name, grp in valid_df.groupby("curvature", sort=True):
        ae = grp["abs_error_deg"].to_numpy(dtype=np.float64)
        se = grp["signed_error_deg"].to_numpy(dtype=np.float64)
        curv_rows.append(
            {
                "curvature": str(group_name),
                "count": int(len(grp)),
                "mae_deg": round(float(np.mean(ae)), 4),
                "rmse_deg": round(float(np.sqrt(np.mean(se**2))), 4),
                "mean_bias_deg": round(float(np.mean(se)), 4),
                "within_3deg_pct": round(100.0 * float(np.mean(ae <= 3.0)), 2),
                "within_5deg_pct": round(100.0 * float(np.mean(ae <= 5.0)), 2),
            }
        )
    per_curvature_df = pd.DataFrame(curv_rows)

    return CobbAngleEvalResult(
        overall=overall,
        per_curvature_df=per_curvature_df,
        per_sample_df=per_sample_df,
        abs_errors_deg=abs_err,
    )


def plot_correlation_and_bland_altman(
    pred_angles_deg: np.ndarray,
    gt_angles_deg: np.ndarray,
    save_path: str | Path,
    model_name: str = "YOLO11-Pose–GCN",
) -> Path:
    """Render publication-grade 1x2 Correlation Scatter + Bland-Altman agreement figure for C2-C7 Cobb angle."""
    pred = np.asarray(pred_angles_deg, dtype=np.float64)
    gt = np.asarray(gt_angles_deg, dtype=np.float64)
    mask = np.isfinite(pred) & np.isfinite(gt)
    p, g = pred[mask], gt[mask]

    metrics = compute_cobb_angle_metrics(p, g).overall

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.5), dpi=150)

    # Panel 1: Correlation scatter plot (GT vs Pred)
    ax0 = axes[0]
    ax0.scatter(g, p, s=34, alpha=0.75, color="#2563EB", edgecolors="white", linewidths=0.4, label="Samples")
    if len(g) >= 2:
        lo = min(float(np.min(g)), float(np.min(p))) - 3.0
        hi = max(float(np.max(g)), float(np.max(p))) + 3.0
        ax0.plot([lo, hi], [lo, hi], "k--", linewidth=1.4, label="Identity (y = x)")
        slope, intercept = np.polyfit(g, p, 1)
        xs = np.linspace(lo, hi, 100)
        ax0.plot(xs, slope * xs + intercept, color="#DC2626", linewidth=1.8, label=f"Fit: y={slope:.2f}x{intercept:+.2f}")
        ax0.set_xlim(lo, hi)
        ax0.set_ylim(lo, hi)

    stat_box = (
        f"N = {metrics['num_valid']}\n"
        f"MAE = {metrics['mae_deg']:.2f}° | RMSE = {metrics['rmse_deg']:.2f}°\n"
        f"Pearson r = {metrics['pearson_r']}\n"
        f"ICC(2,1) = {metrics['icc_2_1']}"
    )
    ax0.text(
        0.04,
        0.96,
        stat_box,
        transform=ax0.transAxes,
        va="top",
        fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", alpha=0.9, edgecolor="#CBD5E1"),
    )
    ax0.set_xlabel("Ground-Truth C2–C7 Cobb Angle (deg)", fontweight="bold")
    ax0.set_ylabel(f"Predicted C2–C7 Cobb Angle (deg)", fontweight="bold")
    ax0.set_title(f"Correlation Analysis ({model_name})", fontweight="bold")
    ax0.grid(True, linestyle="--", alpha=0.35)
    ax0.legend(loc="lower right", fontsize=8)

    # Panel 2: Bland-Altman agreement plot
    ax1 = axes[1]
    means = 0.5 * (p + g)
    diffs = p - g
    bias = metrics["mean_bias_deg"] or 0.0
    loa_lo = metrics["loa_lower_deg"] or 0.0
    loa_hi = metrics["loa_upper_deg"] or 0.0

    ax1.scatter(means, diffs, s=34, alpha=0.75, color="#0D9488", edgecolors="white", linewidths=0.4)
    ax1.axhline(bias, color="#1D4ED8", linewidth=1.8, label=f"Mean Bias: {bias:+.2f}°")
    ax1.axhline(loa_hi, color="#DC2626", linestyle="--", linewidth=1.5, label=f"+1.96 SD: {loa_hi:+.2f}°")
    ax1.axhline(loa_lo, color="#DC2626", linestyle="--", linewidth=1.5, label=f"-1.96 SD: {loa_lo:+.2f}°")
    ax1.axhspan(loa_lo, loa_hi, color="#FEE2E2", alpha=0.25)
    ax1.axhline(0.0, color="#64748B", linestyle=":", linewidth=1.0)

    ax1.set_xlabel("Mean of Predicted and Ground-Truth Cobb Angle (deg)", fontweight="bold")
    ax1.set_ylabel("Difference: Predicted − Ground Truth (deg)", fontweight="bold")
    ax1.set_title(f"Bland–Altman Plot ({model_name})", fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="upper right", fontsize=8)

    plt.suptitle(f"C2–C7 Cobb Angle Agreement Evaluation — {model_name}", fontsize=12.5, fontweight="bold")
    plt.tight_layout()

    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out
