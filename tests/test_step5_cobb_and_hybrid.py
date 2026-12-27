"""Automated pytest suite for Step 5 / Milestone M4 (C2-C7 Cobb geometry edge cases, Hybrid pipeline & PACS overlay)."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.csxa_io import get_image_size, load_labelme_keypoints
from src.data.mock_generator import generate_mock_csxa_dataset
from src.geometry.cobb_angle import (
    compute_angle_between_segments,
    compute_batch_c2_c7_cobb,
    compute_c2_c6_cobb,
    compute_c2_c7_cobb,
    compute_line_intersection,
)
from src.models.hybrid_pipeline import HybridYOLO11PoseGCN, draw_hybrid_clinical_overlay
from src.utils.config import get_landmark_names


def test_cobb_horizontal_and_vertical_parallel_segments() -> None:
    # Two horizontal parallel endplates -> 0 deg, no intersection
    res_h = compute_angle_between_segments([10, 20], [60, 20], [10, 200], [60, 200])
    assert res_h.valid is True
    assert np.isclose(res_h.signed_deg, 0.0, atol=1e-6)
    assert np.isclose(res_h.acute_line_deg, 0.0, atol=1e-6)
    assert res_h.intersection_xy is None
    assert res_h.curvature_hint == "Straight"

    # Two vertical parallel endplates -> 0 deg
    res_v = compute_angle_between_segments([100, 10], [100, 70], [200, 10], [200, 70])
    assert res_v.valid is True
    assert np.isclose(res_v.signed_deg, 0.0, atol=1e-6)
    assert res_v.intersection_xy is None


def test_cobb_right_angle_90_deg() -> None:
    # u = (50, 0) horizontal, v = (0, -50) pointing up -> posterior-side convergence -> +90 deg
    res = compute_angle_between_segments([0, 0], [50, 0], [0, 150], [0, 100])
    assert res.valid is True
    assert np.isclose(res.signed_deg, 90.0, atol=1e-6)
    assert np.isclose(res.acute_line_deg, 90.0, atol=1e-6)
    assert res.intersection_xy == pytest.approx((0.0, 0.0), abs=1e-6)


def test_cobb_lordosis_positive_and_kyphosis_negative() -> None:
    # Lordosis (left-facing X-ray, '(' curve): C2 inferior endplate tilts DOWN-right (+10 deg in y-down coords),
    # C7 inferior endplate tilts UP-right (-15 deg) -> lines converge posteriorly on the right -> +25 deg Lordosis
    u = np.array([math.cos(math.radians(10)), math.sin(math.radians(10))]) * 40.0
    v = np.array([math.cos(math.radians(-15)), math.sin(math.radians(-15))]) * 40.0
    res_lord = compute_angle_between_segments([100, 100], np.array([100, 100]) + u, [100, 300], np.array([100, 300]) + v)
    assert res_lord.valid is True
    assert np.isclose(res_lord.signed_deg, 25.0, atol=1e-5)
    assert res_lord.curvature_hint == "Lordotic (+)"
    assert res_lord.intersection_xy is not None and res_lord.intersection_xy[0] > 140.0  # converges posteriorly (right)

    # Kyphosis (reverse ')' curve): swap tilts -> converges anteriorly (left) -> -25 deg Kyphosis
    res_kyph = compute_angle_between_segments([100, 100], np.array([100, 100]) + v, [100, 300], np.array([100, 300]) + u)
    assert res_kyph.valid is True
    assert np.isclose(res_kyph.signed_deg, -25.0, atol=1e-5)
    assert res_kyph.curvature_hint == "Kyphotic (-)"
    assert res_kyph.intersection_xy is not None and res_kyph.intersection_xy[0] < 100.0  # converges anteriorly (left)


def test_cobb_obtuse_vector_angle_warning_and_acute_line_angle() -> None:
    # u = (40, 0), v = (-40, -40) -> obtuse vector angle = +135 deg, undirected line acute angle = 45 deg
    res = compute_angle_between_segments([0, 0], [40, 0], [40, 140], [0, 100])
    assert res.valid is True
    assert np.isclose(res.signed_deg, 135.0, atol=1e-5)
    assert np.isclose(res.abs_deg, 135.0, atol=1e-5)
    assert np.isclose(res.acute_line_deg, 45.0, atol=1e-5)
    assert any("obtuse_vector_angle" in w for w in res.warnings)


def test_cobb_degenerate_coincident_or_too_close_points() -> None:
    # Coincident C2 endpoints -> must safely return valid=False without ZeroDivisionError
    res_zero = compute_angle_between_segments([50, 50], [50, 50], [10, 200], [60, 200])
    assert res_zero.valid is False
    assert math.isnan(res_zero.signed_deg)
    assert any("degenerate_upper_segment" in w for w in res_zero.warnings)

    # Too close C7 endpoints (< 2.0 px)
    res_close = compute_angle_between_segments([10, 20], [60, 20], [50, 200], [50.8, 200.4], min_segment_length_px=2.0)
    assert res_close.valid is False
    assert any("degenerate_lower_segment" in w for w in res_close.warnings)

    # Non-finite coordinate
    res_nan = compute_angle_between_segments([np.nan, 20], [60, 20], [10, 200], [60, 200])
    assert res_nan.valid is False


def test_cobb_rotation_invariance_on_23_landmarks() -> None:
    rng = np.random.default_rng(77)
    kpts = rng.uniform(100.0, 500.0, size=(23, 2))
    # Give clear C2 and C7 endplates
    kpts[0], kpts[1] = [200.0, 150.0], [260.0, 140.0]
    kpts[21], kpts[22] = [210.0, 450.0], [270.0, 465.0]
    base = compute_c2_c7_cobb(kpts)
    assert base.valid

    # Rotate entire 23-landmark spine by 37 degrees -> Cobb angle MUST be invariant
    theta = math.radians(37.0)
    rot = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
    kpts_rot = kpts @ rot.T + np.array([123.0, -45.0])
    rotated = compute_c2_c7_cobb(kpts_rot)
    assert rotated.valid
    assert np.isclose(rotated.signed_deg, base.signed_deg, atol=1e-6)

    # Batch calculation matches single calculation
    s_b, a_b, v_b = compute_batch_c2_c7_cobb(np.stack([kpts, kpts_rot], axis=0))
    assert np.all(v_b)
    assert np.allclose(s_b, [base.signed_deg, rotated.signed_deg], atol=1e-6)
    assert compute_c2_c6_cobb(kpts).valid


def test_hybrid_pipeline_and_clinical_overlay_on_mock_xray(tmp_path: Path) -> None:
    landmark_names = get_landmark_names(PROJECT_ROOT / "configs/project.yaml")
    paths = generate_mock_csxa_dataset(tmp_path / "mock", landmark_names, num_samples=2, seed=5)
    img_p = sorted(paths["images_dir"].glob("*.png"))[0]
    json_p = sorted(paths["labels_dir"].glob("*.json"))[0]

    parsed = load_labelme_keypoints(json_p, landmark_names)
    img_size = get_image_size(img_p)

    # Simulate low confidence on C7 -> clinical_review_flag should trigger True!
    low_conf = np.full((23,), 0.90, dtype=np.float64)
    low_conf[21:23] = 0.15

    pipe = HybridYOLO11PoseGCN(clinical_conf_threshold=0.55)
    pred = pipe.predict_from_coarse(img_p, img_size, parsed.keypoints_xy, raw_conf=low_conf)
    assert pred.detected is True
    assert pred.cobb_c2_c7_refined is not None and pred.cobb_c2_c7_refined.valid
    assert pred.clinical_review_flag is True
    assert "cobb_c2_c7_refined_deg" in pred.to_dict()

    # Render clinical overlay with slight offset between raw & refined points
    raw_noisy = parsed.keypoints_xy + 3.0
    overlay_path = draw_hybrid_clinical_overlay(
        image_path=img_p,
        refined_kpts_xy=parsed.keypoints_xy,
        raw_kpts_xy=raw_noisy,
        cobb_result=pred.cobb_c2_c7_refined,
        gt_cobb_deg=pred.cobb_c2_c7_refined.signed_deg,
        save_path=tmp_path / "clinical_overlay.png",
    )
    assert overlay_path.exists()


def test_hybrid_colab_notebook_is_valid_json() -> None:
    nb_path = PROJECT_ROOT / "notebooks/02_colab_train_hybrid_gcn.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 5
