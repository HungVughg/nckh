"""CLI Script 03b (Week 5): Visually verify coordinate preservation under medical image augmentations."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.augmentation import visualize_augmentation_checks
from src.data.csxa_io import load_labelme_keypoints
from src.utils.config import get_landmark_names, load_yaml_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate augmentation verification grids for CSXA X-rays.")
    parser.add_argument("--config", type=str, default=str(PROJECT_ROOT / "configs/project.yaml"))
    parser.add_argument("--yolo-config", type=str, default=str(PROJECT_ROOT / "configs/yolo11_pose_csxa.yaml"))
    parser.add_argument("--splits-csv", type=str, required=True, help="Path to exported splits.csv")
    parser.add_argument("--output-dir", type=str, default=str(PROJECT_ROOT / "reports/m2_aug_checks"))
    parser.add_argument("--num-samples", type=int, default=6, help="Number of train samples to visualize")
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()

    landmark_names = get_landmark_names(args.config)
    yolo_cfg = load_yaml_config(args.yolo_config)
    flip_idx = yolo_cfg["flip_idx"]

    df = pd.read_csv(args.splits_csv)
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    count = min(args.num_samples, len(train_df))
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for i in range(count):
        row = train_df.iloc[i]
        img_p = Path(str(row["image_path"]))
        json_p = Path(str(row["json_path"]))
        parsed = load_labelme_keypoints(json_p, landmark_names)
        visualize_augmentation_checks(
            image_path=img_p,
            keypoints_xy=parsed.keypoints_xy,
            flip_idx=flip_idx,
            save_path=out_dir / f"{row['stem']}_aug_check.png",
            target_size=args.imgsz,
        )

    print(f"[OK] Saved {count} augmentation verification grids to: {out_dir}")


if __name__ == "__main__":
    main()
