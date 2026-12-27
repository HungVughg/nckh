"""CLI Script 02b: Cross-check pixel_equivalent units & C2-C7 Cobb formula against CSXA dataset.xlsx."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.excel_verifier import save_excel_consistency_report, verify_excel_consistency
from src.utils.config import get_landmark_names


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify pixel_equivalent unit & Cobb formula against CSXA dataset.xlsx.")
    parser.add_argument("--config", type=str, default=str(PROJECT_ROOT / "configs/project.yaml"))
    parser.add_argument("--labels-dir", type=str, required=True, help="Path to datasets-JSON folder")
    parser.add_argument("--metadata-excel", type=str, required=True, help="Path to CSXA dataset.xlsx")
    parser.add_argument("--max-samples", type=int, default=500, help="Max samples to check")
    parser.add_argument("--output-dir", type=str, default=str(PROJECT_ROOT / "reports/m1_eda"))
    args = parser.parse_args()

    landmark_names = get_landmark_names(args.config)
    report = verify_excel_consistency(
        labels_dir=args.labels_dir,
        metadata_excel=args.metadata_excel,
        landmark_names=landmark_names,
        max_samples=args.max_samples,
    )
    saved = save_excel_consistency_report(report, args.output_dir)
    print(f"[OK] Excel consistency verification saved to: {saved['markdown']}")
    if "pixel_equivalent_check" in report:
        print(f"  - Pixel equivalent: {report['pixel_equivalent_check']['recommended_formula']}")
    if "cobb_formula_check" in report:
        cc = report["cobb_formula_check"]
        print(f"  - Cobb convention:  {cc['best_matching_convention']} (MAE={cc['best_mae_deg']} deg)")


if __name__ == "__main__":
    main()
