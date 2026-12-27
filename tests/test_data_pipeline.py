"""Automated pytest suite for Milestone M1 (CSXA V3.0 data I/O, validation, conversion, splitting)."""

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

from src.data.converter import (
    compute_spine_bbox,
    create_stratified_splits,
    export_yolo_dataset,
    keypoints_to_yolo_pose_line,
    yolo_pose_line_to_pixels,
)
from src.data.csxa_io import load_labelme_keypoints, parse_csxa_filename
from src.data.mock_generator import generate_mock_csxa_dataset
from src.data.validator import save_validation_report, validate_dataset
from src.utils.config import get_landmark_names


@pytest.fixture(scope="module")
def landmark_names() -> list[str]:
    return get_landmark_names(PROJECT_ROOT / "configs/project.yaml")


def test_parse_csxa_filename_convention() -> None:
    meta = parse_csxa_filename("0101120")
    assert meta.is_valid_convention is True
    assert meta.sequence_id == "0101"
    assert meta.gender == "F"
    assert meta.age == 20

    meta_male = parse_csxa_filename("4963009")
    assert meta_male.is_valid_convention is True
    assert meta_male.gender == "M"
    assert meta_male.age == 9

    bad = parse_csxa_filename("sample_abc")
    assert bad.is_valid_convention is False


def test_yolo_pose_roundtrip_coordinate_accuracy() -> None:
    img_w, img_h = 640, 800
    rng = np.random.default_rng(7)
    kpts = np.column_stack([rng.uniform(120, 520, size=23), rng.uniform(100, 700, size=23)])
    vis = np.full((23,), 2, dtype=np.int64)

    line = keypoints_to_yolo_pose_line(kpts, vis, img_w=img_w, img_h=img_h, padding_ratio=0.12)
    tokens = line.split()
    assert len(tokens) == 5 + 23 * 3
    assert tokens[0] == "0"

    bbox, decoded_kpts, decoded_vis = yolo_pose_line_to_pixels(line, img_w=img_w, img_h=img_h, num_keypoints=23)
    assert np.allclose(decoded_kpts, kpts, atol=1e-2)
    assert np.array_equal(decoded_vis, vis)
    assert bbox[0] < np.min(kpts[:, 0]) and bbox[2] > np.max(kpts[:, 0])
    assert bbox[1] < np.min(kpts[:, 1]) and bbox[3] > np.max(kpts[:, 1])


def test_bbox_clipping_at_image_boundaries() -> None:
    kpts = np.array([[2.0, 2.0], [98.0, 99.0]])
    x1, y1, x2, y2 = compute_spine_bbox(kpts, img_w=100, img_h=100, padding_ratio=0.2)
    assert x1 == 0.0 and y1 == 0.0 and x2 == 100.0 and y2 == 100.0


def test_validator_detects_missing_and_out_of_bounds_landmarks(tmp_path: Path, landmark_names: list[str]) -> None:
    paths = generate_mock_csxa_dataset(tmp_path / "mock", landmark_names, num_samples=5, seed=11)

    # Corrupt 1 JSON: drop last landmark and push first point out of bounds
    first_json = sorted(paths["labels_dir"].glob("*.json"))[0]
    data = json.loads(first_json.read_text(encoding="utf-8"))
    data["shapes"] = data["shapes"][:-1]
    data["shapes"][0]["points"] = [[-15.0, 20.0]]
    first_json.write_text(json.dumps(data), encoding="utf-8")

    parsed = load_labelme_keypoints(first_json, landmark_names)
    assert any("missing_landmarks" in e for e in parsed.errors)

    report = validate_dataset(paths["images_dir"], paths["labels_dir"], landmark_names, paths["metadata_excel"])
    assert report.summary["valid_samples"] == 4
    assert report.summary["invalid_samples"] == 1
    assert len(report.errors_df) == 1


def test_patient_level_split_zero_leakage() -> None:
    # 30 images from 15 patients (2 visits each)
    rows = []
    curvatures = ["Lordotic", "Straight", "Kyphotic"]
    for pid in range(15):
        for visit in range(2):
            rows.append(
                {
                    "stem": f"{pid:04d}1{20 + visit}",
                    "is_valid": True,
                    "patient_id": f"PAT_{pid:03d}",
                    "curvature": curvatures[pid % 3],
                    "c2_c7_cobb_approx_deg": float(pid - 7),
                }
            )
    df = pd.DataFrame(rows)
    splits_df = create_stratified_splits(df, train_ratio=0.6, val_ratio=0.2, test_ratio=0.2, seed=42)

    train_p = set(splits_df.loc[splits_df["split"] == "train", "patient_id"])
    val_p = set(splits_df.loc[splits_df["split"] == "val", "patient_id"])
    test_p = set(splits_df.loc[splits_df["split"] == "test", "patient_id"])
    assert train_p.isdisjoint(val_p)
    assert train_p.isdisjoint(test_p)
    assert val_p.isdisjoint(test_p)
    assert len(splits_df) == 30


def test_end_to_end_mock_pipeline(tmp_path: Path, landmark_names: list[str]) -> None:
    mock_paths = generate_mock_csxa_dataset(tmp_path / "mock_raw", landmark_names, num_samples=25, seed=42)
    report = validate_dataset(
        mock_paths["images_dir"],
        mock_paths["labels_dir"],
        landmark_names,
        mock_paths["metadata_excel"],
    )
    assert report.summary["valid_samples"] == 25
    assert report.summary["invalid_samples"] == 0

    saved_eda = save_validation_report(report, tmp_path / "eda_out")
    assert saved_eda["report_md"].exists()
    assert saved_eda["summary_json"].exists()

    splits_df = create_stratified_splits(report.records_df, 0.70, 0.15, 0.15, seed=42)
    exported = export_yolo_dataset(splits_df, tmp_path / "yolo_out", landmark_names)

    assert exported["splits_csv"].exists()
    assert exported["dataset_yaml"].exists()
    lbl_files = list((tmp_path / "yolo_out" / "labels").rglob("*.txt"))
    img_files = list((tmp_path / "yolo_out" / "images").rglob("*.png"))
    assert len(lbl_files) == 25
    assert len(img_files) == 25
