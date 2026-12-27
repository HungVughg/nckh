"""Cross-check CSXA V3.0 dataset.xlsx pixel_equivalent units & C2-C7 Cobb formula against 23 LabelMe landmarks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from src.data.csxa_io import load_labelme_keypoints, load_metadata_excel
from src.geometry.cobb_angle import compute_c2_c7_cobb


def verify_excel_consistency(
    labels_dir: str | Path,
    metadata_excel: str | Path,
    landmark_names: List[str],
    max_samples: int = 500,
) -> Dict[str, Any]:
    """Automatically verify pixel_equivalent unit convention and C2-C7 Cobb sign/formula vs CSXA dataset.xlsx.

    Anatomical sanity anchor:
      Adult C4-C5 vertebral body anterior/posterior height is physiologically ~11-19 mm.
      Comparing px/y vs px*y against this anatomical range unambiguously detects px/mm vs mm/px!
    """
    lbl_root = Path(labels_dir)
    meta_df = load_metadata_excel(metadata_excel)
    if meta_df is None or meta_df.empty:
        raise ValueError(f"Could not read metadata rows from {metadata_excel}")

    meta_map = meta_df.set_index("stem").to_dict(orient="index")
    json_files = sorted(lbl_root.glob("*.json"))[:max_samples]

    cobb_excel_list = []
    cobb_lord_list = []
    cobb_kyph_list = []
    cobb_abs_list = []
    pe_vals = []
    vert_heights_px = []

    for jp in json_files:
        stem = jp.stem
        if stem not in meta_map:
            continue
        row = meta_map[stem]
        parsed = load_labelme_keypoints(jp, landmark_names)
        if parsed.errors:
            continue

        kpts = parsed.keypoints_xy
        # Average C4 anterior & posterior body height (indices 7-9 and 8-10) in pixels
        h_ant = float(np.linalg.norm(kpts[9] - kpts[7]))
        h_post = float(np.linalg.norm(kpts[10] - kpts[8]))
        vert_heights_px.append(0.5 * (h_ant + h_post))

        pe = row.get("pixel_equivalent", np.nan)
        if pd.notna(pe) and float(pe) > 0:
            pe_vals.append(float(pe))

        c_excel = row.get("c2_c7_cobb_excel", np.nan)
        c_res = compute_c2_c7_cobb(kpts, sign_convention="lordosis_positive")
        if pd.notna(c_excel) and c_res.valid:
            cobb_excel_list.append(float(c_excel))
            cobb_lord_list.append(c_res.signed_deg)
            cobb_kyph_list.append(-c_res.signed_deg)
            cobb_abs_list.append(c_res.abs_deg)

    report: Dict[str, Any] = {
        "samples_checked": len(vert_heights_px),
        "samples_with_excel_cobb": len(cobb_excel_list),
        "samples_with_pixel_equivalent": len(pe_vals),
    }

    # 1. Diagnose pixel_equivalent unit (px/mm vs mm/px)
    if pe_vals and vert_heights_px:
        med_pe = float(np.median(pe_vals))
        med_h_px = float(np.median(vert_heights_px))
        h_if_div = med_h_px / med_pe  # assumes pixel_equivalent is px/mm
        h_if_mul = med_h_px * med_pe  # assumes pixel_equivalent is mm/px
        # Normal adult cervical body height ~14 mm
        inferred_is_px_per_mm = abs(h_if_div - 14.5) <= abs(h_if_mul - 14.5)
        report["pixel_equivalent_check"] = {
            "median_value": round(med_pe, 5),
            "median_c4_height_px": round(med_h_px, 2),
            "c4_height_if_div_mm": round(h_if_div, 2),
            "c4_height_if_mul_mm": round(h_if_mul, 2),
            "recommended_pixel_eq_is_px_per_mm": bool(inferred_is_px_per_mm),
            "recommended_formula": "mm = px / pixel_equivalent" if inferred_is_px_per_mm else "mm = px * pixel_equivalent",
        }

    # 2. Diagnose C2-C7 Cobb sign convention matching dataset.xlsx
    if cobb_excel_list:
        ex = np.asarray(cobb_excel_list, dtype=np.float64)
        candidates = {
            "lordosis_positive": np.asarray(cobb_lord_list, dtype=np.float64),
            "kyphosis_positive": np.asarray(cobb_kyph_list, dtype=np.float64),
            "unsigned_abs": np.asarray(cobb_abs_list, dtype=np.float64),
        }
        maes = {name: round(float(np.mean(np.abs(vals - ex))), 4) for name, vals in candidates.items()}
        best_conv = min(maes, key=maes.get)
        report["cobb_formula_check"] = {
            "mae_by_convention_deg": maes,
            "best_matching_convention": best_conv,
            "best_mae_deg": maes[best_conv],
            "exact_match_within_0_5deg": bool(maes[best_conv] <= 0.5),
        }

    return report


def save_excel_consistency_report(report: Dict[str, Any], output_dir: str | Path) -> Dict[str, Path]:
    """Save JSON and Markdown verification summary for CSXA Excel consistency."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "excel_consistency_check.json"
    md_path = out / "excel_consistency_check.md"

    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        "# Báo cáo Đối chiếu Công thức với `dataset.xlsx` gốc (CSXA V3.0)",
        "",
        f"- Số mẫu kiểm tra: **{report['samples_checked']}**",
        f"- Số mẫu có `pixel_equivalent`: **{report['samples_with_pixel_equivalent']}**",
        f"- Số mẫu có `C2-7 Cobb` trong Excel: **{report['samples_with_excel_cobb']}**",
    ]
    if "pixel_equivalent_check" in report:
        pe = report["pixel_equivalent_check"]
        lines.extend(
            [
                "",
                "## 1. Kiểm chứng đơn vị `pixel_equivalent`",
                f"- Giá trị trung vị `pixel_equivalent`: `{pe['median_value']}`",
                f"- Chiều cao thân đốt C4 trung vị (px): `{pe['median_c4_height_px']} px`",
                f"- Nếu chia (`px / y`): `{pe['c4_height_if_div_mm']} mm` | Nếu nhân (`px * y`): `{pe['c4_height_if_mul_mm']} mm`",
                f"- **Công thức khuyến nghị**: `{pe['recommended_formula']}` (`pixel_eq_is_px_per_mm={pe['recommended_pixel_eq_is_px_per_mm']}`)",
            ]
        )
    if "cobb_formula_check" in report:
        cc = report["cobb_formula_check"]
        lines.extend(
            [
                "",
                "## 2. Đối chiếu công thức góc Cobb C2–C7 với Excel gốc",
                f"- MAE theo quy ước dấu: `{cc['mae_by_convention_deg']}`",
                f"- **Quy ước khớp nhất**: **`{cc['best_matching_convention']}`** (MAE = `{cc['best_mae_deg']}°`)",
                f"- Khớp chính xác ($\\le 0.5^\\circ$): **{cc['exact_match_within_0_5deg']}**",
            ]
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"json": json_path, "markdown": md_path}
