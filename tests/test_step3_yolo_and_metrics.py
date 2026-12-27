"""Automated pytest suite for Step 3 (Augmentation coordinate accuracy, YOLO configs, M2 metrics & Colab notebook)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.augmentation import (
    apply_clahe_xray,
    flip_horizontal_image_and_keypoints,
    letterbox_image_and_keypoints,
    rotate_image_and_keypoints,
    unletterbox_keypoints,
    visualize_augmentation_checks,
)
from src.data.mock_generator import generate_mock_csxa_dataset
from src.data.csxa_io import load_labelme_keypoints
from src.eval.landmark_metrics import compute_landmark_metrics, save_landmark_eval_report
from src.models.yolo_pose import merge_experiment_config, plot_yolo_training_curves
from src.utils.config import get_landmark_names, load_yaml_config


@pytest.fixture(scope="module")
def landmark_names() -> list[str]:
    return get_landmark_names(PROJECT_ROOT / "configs/project.yaml")


@pytest.fixture(scope="module")
def flip_idx() -> list[int]:
    return load_yaml_config(PROJECT_ROOT / "configs/yolo11_pose_csxa.yaml")["flip_idx"]


def test_letterbox_and_unletterbox_exact_roundtrip() -> None:
    img = np.zeros((800, 600, 3), dtype=np.uint8)
    rng = np.random.default_rng(1)
    kpts = np.column_stack([rng.uniform(50, 550, size=23), rng.uniform(50, 750, size=23)])

    lb_img, lb_kpts, meta = letterbox_image_and_keypoints(img, kpts, target_size=640)
    assert lb_img.shape == (640, 640, 3)
    recovered = unletterbox_keypoints(lb_kpts, meta)
    assert np.allclose(recovered, kpts, atol=1e-6)


def test_rotation_reversibility_on_23_keypoints() -> None:
    img = np.zeros((640, 640, 3), dtype=np.uint8)
    rng = np.random.default_rng(2)
    kpts = np.column_stack([rng.uniform(150, 490, size=23), rng.uniform(150, 490, size=23)])

    rot_img, rot_kpts = rotate_image_and_keypoints(img, kpts, angle_deg=9.5)
    back_img, back_kpts = rotate_image_and_keypoints(rot_img, rot_kpts, angle_deg=-9.5)
    assert back_img.shape == img.shape
    assert np.allclose(back_kpts, kpts, atol=1e-5)


def test_horizontal_flip_involution_and_anatomical_swap(flip_idx: list[int]) -> None:
    img = np.zeros((640, 500, 3), dtype=np.uint8)
    rng = np.random.default_rng(3)
    kpts = np.column_stack([rng.uniform(100, 400, size=23), rng.uniform(100, 540, size=23)])

    img1, kpts1 = flip_horizontal_image_and_keypoints(img, kpts, flip_idx=flip_idx)
    # C2 bottom left (0) after flip should equal flipped original C2 bottom right (1)
    assert np.isclose(kpts1[0, 0], 499.0 - kpts[1, 0])
    assert np.isclose(kpts1[0, 1], kpts[1, 1])

    # Double flip must recover exact original coordinates
    _, kpts2 = flip_horizontal_image_and_keypoints(img1, kpts1, flip_idx=flip_idx)
    assert np.allclose(kpts2, kpts, atol=1e-6)


def test_clahe_preserves_shape_and_dtype() -> None:
    gray = np.random.default_rng(4).integers(0, 255, size=(256, 256), dtype=np.uint8)
    rgb = np.stack([gray, gray, gray], axis=-1)
    out_g = apply_clahe_xray(gray)
    out_r = apply_clahe_xray(rgb)
    assert out_g.shape == gray.shape and out_g.dtype == np.uint8
    assert out_r.shape == rgb.shape and out_r.dtype == np.uint8


def test_experiment_matrix_yaml_merges_cleanly() -> None:
    cfg = load_yaml_config(PROJECT_ROOT / "configs/yolo_experiments.yaml")
    for exp_name in cfg["experiments"]:
        merged = merge_experiment_config(cfg, exp_name)
        assert merged["exp_name"] == exp_name
        assert merged["fliplr"] == 0.0
        assert merged["imgsz"] > 0
        assert merged["model"].endswith(".pt")


def test_landmark_metrics_exact_numerical_values(tmp_path: Path, landmark_names: list[str]) -> None:
    n = 10
    rng = np.random.default_rng(10)
    gt = rng.uniform(100.0, 500.0, size=(n, 23, 2))

    # Shift every keypoint by exact Euclidean vector (3.0, 4.0) -> radial error == 5.0 px everywhere
    pred = gt.copy()
    pred[..., 0] += 3.0
    pred[..., 1] += 4.0

    # With pixel_equivalent = 2.5 px/mm -> radial error == 2.0 mm everywhere
    pe = np.full((n,), 2.5, dtype=np.float64)

    res = compute_landmark_metrics(
        pred_kpts=pred,
        gt_kpts=gt,
        landmark_names=landmark_names,
        pixel_equivalent=pe,
        pixel_eq_is_px_per_mm=True,
    )
    assert res.overall["detection_rate_pct"] == 100.0
    assert np.isclose(res.overall["mre_px"], 5.0, atol=1e-4)
    assert np.isclose(res.overall["sd_px"], 0.0, atol=1e-4)
    assert res.overall["sdr_5px_pct"] == 100.0
    assert np.isclose(res.overall["mre_mm"], 2.0, atol=1e-4)
    assert res.overall["sdr_2mm_pct"] == 100.0
    assert res.overall["sdr_1mm_pct"] == 0.0
    assert len(res.per_landmark_df) == 23
    assert len(res.per_vertebra_df) == 6

    saved = save_landmark_eval_report(res, tmp_path / "m2_report", title="Exact Unit Test")
    assert saved["report_md"].exists()
    assert saved["plot_px"].exists()
    assert saved["plot_mm"].exists()


def test_plot_training_curves_and_aug_vis(tmp_path: Path, landmark_names: list[str], flip_idx: list[int]) -> None:
    # Mock Ultralytics results.csv
    df = pd.DataFrame(
        {
            "epoch": [1, 2, 3, 4],
            "train/pose_loss": [4.5, 3.1, 2.2, 1.8],
            "val/pose_loss": [4.2, 3.0, 2.4, 2.0],
            "train/box_loss": [1.8, 1.2, 0.9, 0.7],
            "val/box_loss": [1.7, 1.3, 1.0, 0.8],
            "metrics/mAP50(P)": [0.35, 0.65, 0.82, 0.91],
            "metrics/mAP50-95(P)": [0.15, 0.40, 0.58, 0.70],
        }
    )
    csv_path = tmp_path / "results.csv"
    df.to_csv(csv_path, index=False)
    out_plot = plot_yolo_training_curves(csv_path, tmp_path / "curves.png")
    assert out_plot.exists()

    # Visual augmentation check on 1 synthetic image
    mock_paths = generate_mock_csxa_dataset(tmp_path / "mock", landmark_names, num_samples=1, seed=99)
    img_p = next(mock_paths["images_dir"].glob("*.png"))
    json_p = next(mock_paths["labels_dir"].glob("*.json"))
    parsed = load_labelme_keypoints(json_p, landmark_names)
    aug_grid = visualize_augmentation_checks(img_p, parsed.keypoints_xy, flip_idx, tmp_path / "aug.png")
    assert aug_grid.exists()


def test_colab_notebook_is_valid_json() -> None:
    nb_path = PROJECT_ROOT / "notebooks/01_colab_train_yolo11_pose.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 6
