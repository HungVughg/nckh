"""CLI Script 02: Validate 100% of CSXA V3.0 images/JSONs, produce EDA report, and visualize 20-30 samples."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.converter import compute_spine_bbox
from src.data.csxa_io import get_image_size, load_labelme_keypoints
from src.data.validator import save_validation_report, validate_dataset
from src.utils.config import get_landmark_names, load_yaml_config
from src.utils.visualization import draw_landmarks_overlay, plot_eda_distributions


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate 100% of CSXA V3.0 dataset and export EDA + overlays.")
    parser.add_argument("--config", type=str, default=str(PROJECT_ROOT / "configs/project.yaml"))
    parser.add_argument("--images-dir", type=str, required=True, help="Path to datasets-PNG folder")
    parser.add_argument("--labels-dir", type=str, required=True, help="Path to datasets-JSON folder")
    parser.add_argument("--metadata-excel", type=str, default=None, help="Optional path to dataset.xlsx")
    parser.add_argument("--output-dir", type=str, default=str(PROJECT_ROOT / "reports/m1_eda"))
    parser.add_argument("--num-vis", type=int, default=25, help="Number of overlay images to render (M1: 20-30)")
    args = parser.parse_args()

    cfg = load_yaml_config(args.config)
    landmark_names = get_landmark_names(args.config)
    padding_ratio = float(cfg["preprocessing"]["bbox_padding_ratio"])

    report = validate_dataset(
        images_dir=args.images_dir,
        labels_dir=args.labels_dir,
        landmark_names=landmark_names,
        metadata_excel=args.metadata_excel,
    )
    out_dir = Path(args.output_dir)
    saved = save_validation_report(report, out_dir)

    eda_plot = plot_eda_distributions(report.records_df, out_dir)

    # Render 20-30 annotated samples evenly across valid dataset for manual M1 verification
    valid_df = report.records_df[report.records_df["is_valid"]].reset_index(drop=True)
    vis_dir = out_dir / "manual_check_overlays"
    vis_count = min(args.num_vis, len(valid_df))
    if vis_count > 0:
        indices = [int(round(i * (len(valid_df) - 1) / max(vis_count - 1, 1))) for i in range(vis_count)]
        indices = list(dict.fromkeys(indices))
        for idx in indices:
            row = valid_df.iloc[idx]
            img_path = Path(row["image_path"])
            json_path = Path(row["json_path"])
            img_w, img_h = get_image_size(img_path)
            parsed = load_labelme_keypoints(json_path, landmark_names)
            bbox = compute_spine_bbox(parsed.keypoints_xy, img_w, img_h, padding_ratio=padding_ratio)
            title = (
                f"{row['stem']} | {row['curvature']} | "
                f"{row['gender']} {row['age']}y | Cobb~{row['c2_c7_cobb_approx_deg']:.1f} deg"
            )
            draw_landmarks_overlay(
                image_path=img_path,
                keypoints_xy=parsed.keypoints_xy,
                landmark_names=landmark_names,
                bbox_xyxy=bbox,
                title=title,
                save_path=vis_dir / f"{row['stem']}_overlay.png",
            )

    s = report.summary
    print(f"[OK] EDA & 100% Validation completed:")
    print(f"  - Total scanned: {s['total_stems_scanned']} | Valid: {s['valid_samples']} | Invalid: {s['invalid_samples']}")
    print(f"  - Report MD:     {saved['report_md']}")
    print(f"  - Errors CSV:    {saved['errors_csv']}")
    print(f"  - EDA Plot:      {eda_plot}")
    print(f"  - Manual Check:  {vis_count} overlays saved in {vis_dir}")


if __name__ == "__main__":
    main()
