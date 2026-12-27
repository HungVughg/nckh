"""CLI Script 03: Create fixed patient-level stratified splits and export YOLO11-Pose 23-keypoint dataset."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.converter import create_stratified_splits, export_yolo_dataset
from src.data.validator import validate_dataset
from src.utils.config import get_landmark_names, load_yaml_config
from src.utils.seed import set_global_seed


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert CSXA V3.0 to YOLO11-Pose format with fixed splits.")
    parser.add_argument("--config", type=str, default=str(PROJECT_ROOT / "configs/project.yaml"))
    parser.add_argument("--yolo-config", type=str, default=str(PROJECT_ROOT / "configs/yolo11_pose_csxa.yaml"))
    parser.add_argument("--images-dir", type=str, required=True, help="Path to datasets-PNG folder")
    parser.add_argument("--labels-dir", type=str, required=True, help="Path to datasets-JSON folder")
    parser.add_argument("--metadata-excel", type=str, default=None, help="Optional path to dataset.xlsx")
    parser.add_argument("--output-dir", type=str, default=str(PROJECT_ROOT / "data/processed/yolo_csxa"))
    parser.add_argument("--no-copy-images", action="store_true", help="Skip copying PNGs (write labels/splits only)")
    args = parser.parse_args()

    cfg = load_yaml_config(args.config)
    yolo_cfg = load_yaml_config(args.yolo_config)
    seed = int(cfg["project"]["seed"])
    set_global_seed(seed)

    landmark_names = get_landmark_names(args.config)
    ratios = cfg["preprocessing"]["split_ratios"]
    padding_ratio = float(cfg["preprocessing"]["bbox_padding_ratio"])

    report = validate_dataset(
        images_dir=args.images_dir,
        labels_dir=args.labels_dir,
        landmark_names=landmark_names,
        metadata_excel=args.metadata_excel,
    )

    splits_df = create_stratified_splits(
        report.records_df,
        train_ratio=float(ratios["train"]),
        val_ratio=float(ratios["val"]),
        test_ratio=float(ratios["test"]),
        seed=seed,
        stratify_col=str(cfg["preprocessing"]["stratify_by"]),
        group_col="patient_id",
    )

    exported = export_yolo_dataset(
        splits_df=splits_df,
        output_dir=args.output_dir,
        landmark_names=landmark_names,
        padding_ratio=padding_ratio,
        flip_idx=yolo_cfg.get("flip_idx"),
        copy_images=not args.no_copy_images,
    )

    counts = splits_df["split"].value_counts().to_dict()
    print(f"[OK] Exported YOLO11-Pose dataset to: {exported['output_dir']}")
    print(f"  - Split counts: {counts}")
    print(f"  - Splits CSV:   {exported['splits_csv']}")
    print(f"  - Dataset YAML: {exported['dataset_yaml']}")


if __name__ == "__main__":
    main()
