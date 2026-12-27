"""Automated pytest suite for Package B hardening (zero-val-leakage noise, Excel verifier, YOLOv8 baseline, efficiency)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.excel_verifier import save_excel_consistency_report, verify_excel_consistency
from src.data.mock_generator import generate_mock_csxa_dataset
from src.eval.benchmark import estimate_gcn_complexity, export_efficiency_table
from src.models.gcn_refiner import augment_train_with_leakfree_noise
from src.models.yolo_pose import merge_experiment_config
from src.utils.config import get_landmark_names, load_yaml_config


def test_leakfree_train_noise_augmentation() -> None:
    rng = np.random.default_rng(42)
    gt = rng.uniform(100.0, 500.0, size=(20, 23, 2))
    coarse = gt + rng.normal(0.0, 2.0, size=gt.shape)
    conf = np.full((20, 23), 0.92, dtype=np.float64)

    aug_c, aug_gt, aug_conf = augment_train_with_leakfree_noise(coarse, gt, conf, rng, extra_copies=3)
    assert aug_c.shape == (80, 23, 2)
    assert aug_gt.shape == (80, 23, 2)
    assert aug_conf.shape == (80, 23)
    assert np.all((aug_conf >= 0.10) & (aug_conf <= 0.99))
    # First 20 samples are the exact original train predictions
    assert np.allclose(aug_c[:20], coarse)


def test_excel_consistency_verifier_on_mock_csxa(tmp_path: Path) -> None:
    landmark_names = get_landmark_names(PROJECT_ROOT / "configs/project.yaml")
    mock_paths = generate_mock_csxa_dataset(tmp_path / "mock", landmark_names, num_samples=15, seed=42)

    rep = verify_excel_consistency(mock_paths["labels_dir"], mock_paths["metadata_excel"], landmark_names)
    assert rep["samples_checked"] == 15
    assert rep["pixel_equivalent_check"]["recommended_pixel_eq_is_px_per_mm"] is True
    assert rep["cobb_formula_check"]["best_matching_convention"] == "lordosis_positive"
    assert rep["cobb_formula_check"]["exact_match_within_0_5deg"] is True

    saved = save_excel_consistency_report(rep, tmp_path / "excel_rep")
    assert saved["json"].exists()
    assert saved["markdown"].exists()


def test_external_yolov8_baselines_and_gcn_complexity(tmp_path: Path) -> None:
    exp_yaml = load_yaml_config(PROJECT_ROOT / "configs/yolo_experiments.yaml")
    v8s = merge_experiment_config(exp_yaml, "exp06_compare_yolov8s_img640")
    assert v8s["model"] == "yolov8s-pose.pt"
    assert v8s["fliplr"] == 0.0

    comp = estimate_gcn_complexity(num_nodes=23, hidden_dim=128, num_layers=3)
    assert 0.05 < comp["params_M"] < 0.25  # Ultra-lightweight ~0.11M params!
    assert comp["mflops"] > 0

    saved = export_efficiency_table([comp], tmp_path / "eff")
    assert saved["csv"].exists()
    assert saved["markdown"].exists()
    assert saved["latex"].exists()
