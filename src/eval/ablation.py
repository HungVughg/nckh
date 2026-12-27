"""Unified evaluation protocol, multi-seed aggregation, Ablation Study tables (CSV/MD/LaTeX) & failure analysis (M5)."""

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

from src.eval.angle_metrics import CobbAngleEvalResult, compute_cobb_angle_metrics, paired_significance_test
from src.eval.landmark_metrics import LandmarkEvalResult, compute_landmark_metrics
from src.geometry.cobb_angle import compute_batch_c2_c7_cobb


@dataclass
class FullModelEvaluation:
    """Combined 23-landmark + C2-C7 Cobb angle evaluation bundle for one model on the locked test set."""

    model_name: str
    landmark_eval: LandmarkEvalResult
    angle_eval: CobbAngleEvalResult
    per_sample_mre_px: np.ndarray  # shape (N,)
    per_sample_cobb_ae_deg: np.ndarray  # shape (N,)


def evaluate_prediction_bundle(
    model_name: str,
    pred_kpts: np.ndarray,
    gt_kpts: np.ndarray,
    landmark_names: List[str],
    stems: Optional[Sequence[str]] = None,
    curvatures: Optional[Sequence[str]] = None,
    pixel_equivalent: Optional[np.ndarray] = None,
    detected_mask: Optional[np.ndarray] = None,
    sign_convention: str = "lordosis_positive",
) -> FullModelEvaluation:
    """Evaluate a model's 23-keypoint predictions simultaneously on landmark accuracy and C2-C7 Cobb angle."""
    lm_eval = compute_landmark_metrics(
        pred_kpts=pred_kpts,
        gt_kpts=gt_kpts,
        landmark_names=landmark_names,
        stems=stems,
        detected_mask=detected_mask,
        pixel_equivalent=pixel_equivalent,
    )

    pred_cobb, _, pred_ok = compute_batch_c2_c7_cobb(pred_kpts, sign_convention=sign_convention)
    gt_cobb, _, gt_ok = compute_batch_c2_c7_cobb(gt_kpts, sign_convention=sign_convention)
    if detected_mask is not None:
        pred_cobb = np.where(np.asarray(detected_mask, dtype=bool) & pred_ok, pred_cobb, np.nan)

    ang_eval = compute_cobb_angle_metrics(
        pred_angles_deg=pred_cobb,
        gt_angles_deg=gt_cobb,
        curvatures=curvatures,
        stems=stems,
    )

    per_sample_mre_px = np.nanmean(lm_eval.radial_errors_px, axis=1)
    return FullModelEvaluation(
        model_name=model_name,
        landmark_eval=lm_eval,
        angle_eval=ang_eval,
        per_sample_mre_px=per_sample_mre_px,
        per_sample_cobb_ae_deg=ang_eval.abs_errors_deg,
    )


def aggregate_multi_seed_metrics(seed_metric_dicts: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate numeric metrics across multiple seeds into mean, std, and formatted 'mean ± std' strings."""
    if not seed_metric_dicts:
        raise ValueError("seed_metric_dicts cannot be empty")
    keys = list(seed_metric_dicts[0].keys())
    out: Dict[str, Any] = {"num_seeds": len(seed_metric_dicts)}
    for k in keys:
        vals = [d.get(k) for d in seed_metric_dicts if isinstance(d.get(k), (int, float)) and np.isfinite(d.get(k))]
        if vals:
            mean_v = float(np.mean(vals))
            std_v = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            out[f"{k}_mean"] = round(mean_v, 4)
            out[f"{k}_std"] = round(std_v, 4)
            out[f"{k}_fmt"] = f"{mean_v:.2f} ± {std_v:.2f}"
    return out


def build_ablation_comparison_table(
    evaluations: List[FullModelEvaluation],
    baseline_name: Optional[str] = None,
) -> pd.DataFrame:
    """Build a unified paper-ready comparison DataFrame with paired Wilcoxon p-values vs baseline."""
    if not evaluations:
        raise ValueError("evaluations list cannot be empty")

    base_eval = next((e for e in evaluations if e.model_name == baseline_name), evaluations[0])
    rows = []
    for ev in evaluations:
        lm = ev.landmark_eval.overall
        ag = ev.angle_eval.overall

        if ev.model_name == base_eval.model_name:
            p_mre = None
            p_cobb = None
        else:
            p_mre = paired_significance_test(base_eval.per_sample_mre_px, ev.per_sample_mre_px)["wilcoxon_p"]
            p_cobb = paired_significance_test(base_eval.per_sample_cobb_ae_deg, ev.per_sample_cobb_ae_deg)["wilcoxon_p"]

        # C7 specific MRE (hardest vertebra in cervical X-rays due to shoulder overlap)
        c7_row = ev.landmark_eval.per_vertebra_df[ev.landmark_eval.per_vertebra_df["vertebra"] == "C7"]
        c7_mre_px = float(c7_row["mre_px"].iloc[0]) if not c7_row.empty else np.nan
        c7_mre_mm = float(c7_row["mre_mm"].iloc[0]) if ("mre_mm" in c7_row.columns and not c7_row.empty) else np.nan

        rows.append(
            {
                "Model": ev.model_name,
                "Det (%)": lm["detection_rate_pct"],
                "MRE (px)": lm["mre_px"],
                "SD (px)": lm["sd_px"],
                "C7 MRE (px)": round(c7_mre_px, 4),
                "MRE (mm)": lm.get("mre_mm", np.nan),
                "C7 MRE (mm)": round(c7_mre_mm, 4) if np.isfinite(c7_mre_mm) else np.nan,
                "SDR<=2mm (%)": lm.get("sdr_2mm_pct", np.nan),
                "PCK@0.05 (%)": lm.get("pck_0.05_pct", np.nan),
                "Cobb MAE (deg)": ag["mae_deg"],
                "Cobb RMSE (deg)": ag["rmse_deg"],
                "Bias (deg)": ag["mean_bias_deg"],
                "ICC(2,1)": ag["icc_2_1"],
                "<=3deg (%)": ag.get("within_3deg_pct", np.nan),
                "p_val (MRE)": p_mre,
                "p_val (Cobb)": p_cobb,
            }
        )

    return pd.DataFrame(rows)


def export_paper_tables(
    comparison_df: pd.DataFrame,
    output_dir: str | Path,
    prefix: str = "ablation_results",
    caption: str = "Quantitative comparison and ablation study on the locked CSXA V3.0 test set.",
    label: str = "tab:ablation_csxa",
) -> Dict[str, Path]:
    """Export comparison/ablation results to CSV, GitHub Markdown, and publication-ready LaTeX (.tex)."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    csv_path = out / f"{prefix}.csv"
    md_path = out / f"{prefix}.md"
    tex_path = out / f"{prefix}.tex"

    comparison_df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    # Markdown table (without requiring external tabulate dependency)
    cols = list(comparison_df.columns)
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] + ["---:"] * (len(cols) - 1)) + " |"
    md_rows = [header, sep]
    for _, row in comparison_df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if v is None or (isinstance(v, float) and not np.isfinite(v)):
                cells.append("—")
            elif isinstance(v, float):
                cells.append(f"{v:.4f}" if "p_val" in c else f"{v:.2f}")
            else:
                cells.append(str(v))
        md_rows.append("| " + " | ".join(cells) + " |")
    md_path.write_text("\n".join(md_rows) + "\n", encoding="utf-8")

    # LaTeX booktabs table
    compact_cols = [c for c in ["Model", "MRE (px)", "MRE (mm)", "SDR<=2mm (%)", "Cobb MAE (deg)", "Cobb RMSE (deg)", "ICC(2,1)", "p_val (Cobb)"] if c in comparison_df.columns]
    col_spec = "l" + "r" * (len(compact_cols) - 1)
    tex_lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        " & ".join(c.replace("%", r"\%").replace("_", r"\_").replace("<=", r"$\le$") for c in compact_cols) + r" \\",
        r"\midrule",
    ]
    for _, row in comparison_df.iterrows():
        vals = []
        for c in compact_cols:
            v = row[c]
            if v is None or (isinstance(v, float) and not np.isfinite(v)):
                vals.append("--")
            elif isinstance(v, float):
                vals.append(f"{v:.4f}" if "p_val" in c else f"{v:.2f}")
            else:
                vals.append(str(v).replace("_", r"\_"))
        tex_lines.append(" & ".join(vals) + r" \\")
    tex_lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    tex_path.write_text("\n".join(tex_lines) + "\n", encoding="utf-8")

    return {"csv": csv_path, "markdown": md_path, "latex": tex_path}


def plot_ablation_comparison(comparison_df: pd.DataFrame, save_path: str | Path) -> Path:
    """Plot 1x2 bar comparison across models/ablations: Landmark MRE and C2-C7 Cobb MAE."""
    models = comparison_df["Model"].astype(str).tolist()
    x = np.arange(len(models))
    use_mm = "MRE (mm)" in comparison_df.columns and comparison_df["MRE (mm)"].notna().any()
    mre_col = "MRE (mm)" if use_mm else "MRE (px)"

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0), dpi=140)
    palette = ["#64748B"] * max(len(models) - 1, 0) + ["#1D4ED8"]

    axes[0].bar(x, comparison_df[mre_col], color=palette, edgecolor="black", linewidth=0.7)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(models, rotation=25, ha="right", fontsize=8.5)
    axes[0].set_ylabel(mre_col, fontweight="bold")
    axes[0].set_title(f"23-Landmark Localization Error ({mre_col})", fontweight="bold")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    axes[1].bar(x, comparison_df["Cobb MAE (deg)"], color=palette, edgecolor="black", linewidth=0.7)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(models, rotation=25, ha="right", fontsize=8.5)
    axes[1].set_ylabel("C2–C7 Cobb MAE (deg)", fontweight="bold")
    axes[1].set_title("C2–C7 Cobb Angle Prediction Error (MAE)", fontweight="bold")
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)

    plt.suptitle("Model Comparison & Ablation Study (Locked CSXA Test Set)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return out


def categorize_best_and_failure_cases(
    evaluation: FullModelEvaluation,
    top_k: int = 10,
) -> Dict[str, pd.DataFrame]:
    """Identify Top-K best cases and Top-K worst failure cases with automated root-cause diagnostics (Week 21)."""
    merged = pd.merge(
        evaluation.landmark_eval.per_sample_df,
        evaluation.angle_eval.per_sample_df,
        on="stem",
        how="outer",
    )

    def _diagnose_cause(row: pd.Series) -> str:
        causes = []
        if not bool(row.get("detected", True)):
            return "Spine detection failure (low contrast / truncated FOV)"
        if str(row.get("worst_landmark", "")).startswith("C7"):
            causes.append("C7 shoulder-overlap ambiguity")
        elif str(row.get("worst_landmark", "")).startswith("C2"):
            causes.append("C2 inferior endplate / jaw overlap")
        if str(row.get("curvature", "")) in ("Kyphotic", "Sigmoid1", "Sigmoid2"):
            causes.append(f"Complex curvature ({row['curvature']})")
        if pd.notna(row.get("abs_error_deg")) and float(row["abs_error_deg"]) > 5.0:
            causes.append("High Cobb angle deviation (>5 deg)")
        return "; ".join(causes) if causes else "General noise / osteophyte boundary"

    merged["possible_cause"] = merged.apply(_diagnose_cause, axis=1)

    valid_merged = merged[merged["valid"].fillna(False)].copy()
    best_cases = valid_merged.sort_values(by=["abs_error_deg", "mean_error_px"], ascending=[True, True]).head(top_k).reset_index(drop=True)
    failure_cases = merged.sort_values(by=["valid", "abs_error_deg", "mean_error_px"], ascending=[True, False, False], na_position="first").head(top_k).reset_index(drop=True)

    return {"best_cases": best_cases, "failure_cases": failure_cases, "all_cases": merged}
