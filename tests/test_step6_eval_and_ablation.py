"""Automated pytest suite for Step 6 / Milestone M5 (ICC, Bland-Altman, Wilcoxon, Ablation tables & 07_evaluate_all)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.eval.ablation import (
    aggregate_multi_seed_metrics,
    build_ablation_comparison_table,
    categorize_best_and_failure_cases,
    evaluate_prediction_bundle,
    export_paper_tables,
    plot_ablation_comparison,
)
from src.eval.angle_metrics import (
    compute_cobb_angle_metrics,
    compute_icc_2_1,
    paired_significance_test,
    plot_correlation_and_bland_altman,
)
from src.utils.config import get_landmark_names


def test_icc_2_1_exact_agreement_and_bias_sensitivity() -> None:
    y_true = np.array([-10.0, 0.0, 8.0, 15.0, 22.0, 30.0])
    # Perfect agreement => ICC == 1.0
    assert np.isclose(compute_icc_2_1(y_true, y_true), 1.0, atol=1e-6)

    # Constant +5 deg systematic bias => Pearson r == 1.0, but ICC(2,1) MUST drop below 1.0!
    icc_biased = compute_icc_2_1(y_true, y_true + 5.0)
    assert 0.80 < icc_biased < 0.98


def test_cobb_angle_metrics_and_bland_altman_plot(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    gt = rng.uniform(-15.0, 30.0, size=40)
    # Exact +1.5 deg error on half, -1.5 deg on half -> MAE=1.5, RMSE=1.5, Bias=0.0
    signs = np.where(np.arange(40) % 2 == 0, 1.0, -1.0)
    pred = gt + 1.5 * signs
    curvs = ["Lordotic" if g > 5 else ("Kyphotic" if g < -5 else "Straight") for g in gt]

    res = compute_cobb_angle_metrics(pred, gt, curvatures=curvs)
    assert res.overall["num_valid"] == 40
    assert np.isclose(res.overall["mae_deg"], 1.5, atol=1e-4)
    assert np.isclose(res.overall["rmse_deg"], 1.5, atol=1e-4)
    assert np.isclose(res.overall["mean_bias_deg"], 0.0, atol=1e-4)
    assert res.overall["within_2deg_pct"] == 100.0
    assert res.overall["icc_2_1"] > 0.98
    assert len(res.per_curvature_df) >= 2

    fig_path = plot_correlation_and_bland_altman(pred, gt, tmp_path / "ba.png", model_name="Test Hybrid")
    assert fig_path.exists()


def test_paired_wilcoxon_significance_detection() -> None:
    rng = np.random.default_rng(7)
    base_err = rng.uniform(3.0, 6.0, size=30)
    prop_err = base_err - rng.uniform(0.8, 1.8, size=30)  # Consistently lower error

    sig = paired_significance_test(base_err, prop_err)
    assert sig["n_paired"] == 30
    assert sig["mean_improvement"] > 0.8
    assert sig["wilcoxon_p"] < 0.001
    assert sig["significant_p05"] is True


def test_multi_seed_aggregation_and_paper_table_export(tmp_path: Path) -> None:
    agg = aggregate_multi_seed_metrics([{"mre_mm": 1.20}, {"mre_mm": 1.30}, {"mre_mm": 1.40}])
    assert agg["num_seeds"] == 3
    assert np.isclose(agg["mre_mm_mean"], 1.30, atol=1e-4)
    assert np.isclose(agg["mre_mm_std"], 0.10, atol=1e-4)
    assert agg["mre_mm_fmt"] == "1.30 ± 0.10"

    # Build two synthetic prediction bundles on 25 spines: YOLO (noisy) vs Hybrid (refined)
    landmark_names = get_landmark_names(PROJECT_ROOT / "configs/project.yaml")
    rng = np.random.default_rng(101)
    n = 25
    gt = np.zeros((n, 23, 2), dtype=np.float64)
    for i in range(n):
        ys = np.linspace(120.0, 520.0, 6)
        gt[i, 0], gt[i, 1], gt[i, 2] = [220, ys[0] + 10], [280, ys[0] + 15 + i * 0.4], [250, ys[0]]
        for v in range(1, 6):
            b = 3 + (v - 1) * 4
            gt[i, b : b + 4] = [[220, ys[v] - 12], [280, ys[v] - 12], [220, ys[v] + 12], [280, ys[v] + 12 - i * 0.3]]

    yolo_pred = gt + rng.normal(0.0, 5.5, size=gt.shape)
    hyb_pred = gt + rng.normal(0.0, 2.2, size=gt.shape)
    pe = np.full((n,), 4.5, dtype=np.float64)
    stems = [f"{i+1:04d}130" for i in range(n)]
    curvs = ["Lordotic" if i % 2 == 0 else "Straight" for i in range(n)]

    ev_yolo = evaluate_prediction_bundle("YOLO11-Pose", yolo_pred, gt, landmark_names, stems, curvs, pe)
    ev_hyb = evaluate_prediction_bundle("YOLO+GCN (Full)", hyb_pred, gt, landmark_names, stems, curvs, pe)

    comp_df = build_ablation_comparison_table([ev_yolo, ev_hyb], baseline_name="YOLO11-Pose")
    assert len(comp_df) == 2
    assert comp_df.loc[1, "MRE (px)"] < comp_df.loc[0, "MRE (px)"]
    assert comp_df.loc[1, "p_val (MRE)"] < 0.01

    exported = export_paper_tables(comp_df, tmp_path / "tables", prefix="ablation_test")
    assert exported["csv"].exists()
    assert exported["markdown"].exists()
    assert exported["latex"].exists()
    assert r"\begin{table}" in exported["latex"].read_text(encoding="utf-8")

    bar_fig = plot_ablation_comparison(comp_df, tmp_path / "ablation_bar.png")
    assert bar_fig.exists()

    cases = categorize_best_and_failure_cases(ev_hyb, top_k=5)
    assert len(cases["best_cases"]) == 5
    assert len(cases["failure_cases"]) == 5
    assert "possible_cause" in cases["failure_cases"].columns

    # Test CLI 07_evaluate_all.py --mode compare_npz end-to-end
    npz1 = tmp_path / "yolo.npz"
    npz2 = tmp_path / "hybrid.npz"
    np.savez_compressed(npz1, stems=stems, curvatures=curvs, pred_kpts=yolo_pred, gt_kpts=gt, pixel_equivalent=pe, detected=np.ones(n, dtype=bool))
    np.savez_compressed(npz2, stems=stems, curvatures=curvs, refined_kpts=hyb_pred, gt_kpts=gt, pixel_equivalent=pe, detected=np.ones(n, dtype=bool))

    cmd = [
        sys.executable,
        str(PROJECT_ROOT / "scripts/07_evaluate_all.py"),
        "--mode",
        "compare_npz",
        "--models",
        f"YOLO11-Pose={npz1}",
        f"YOLO+GCN={npz2}",
        "--output-dir",
        str(tmp_path / "cli_out"),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"07_evaluate_all.py failed:\n{proc.stderr}"
    assert (tmp_path / "cli_out" / "ablation_results.tex").exists()
    assert (tmp_path / "cli_out" / "ablation_comparison.png").exists()


def test_m5_colab_notebook_is_valid_json() -> None:
    nb = json.loads((PROJECT_ROOT / "notebooks/03_colab_evaluate_and_ablation.ipynb").read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 6
