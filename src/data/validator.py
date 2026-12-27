"""Automated 100% dataset validation and Exploratory Data Analysis (EDA) for CSXA V3.0 (Milestone M1)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from .csxa_io import get_image_size, load_labelme_keypoints, load_metadata_excel, parse_csxa_filename

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


@dataclass
class ValidationReport:
    """Aggregated result of validating 100% of CSXA images and LabelMe JSON annotations."""

    records_df: pd.DataFrame
    errors_df: pd.DataFrame
    summary: Dict[str, Any]


def _check_anatomical_sanity(keypoints_xy: np.ndarray, img_w: int, img_h: int) -> List[str]:
    """Run anatomical & geometric sanity checks on 23 CSXA keypoints."""
    issues: List[str] = []

    if np.any(keypoints_xy[:, 0] < 0) or np.any(keypoints_xy[:, 0] > img_w):
        issues.append("x_out_of_bounds")
    if np.any(keypoints_xy[:, 1] < 0) or np.any(keypoints_xy[:, 1] > img_h):
        issues.append("y_out_of_bounds")

    # Vertical centroid monotonicity from C2 -> C7 (in image coords, y increases downwards)
    c2_y = float(keypoints_xy[2, 1])  # C2 centroid
    vertebra_ys = [c2_y]
    for start_idx in (3, 7, 11, 15, 19):  # C3..C7 each have 4 corners
        vertebra_ys.append(float(np.mean(keypoints_xy[start_idx : start_idx + 4, 1])))

    for i in range(len(vertebra_ys) - 1):
        if vertebra_ys[i] >= vertebra_ys[i + 1]:
            issues.append(f"non_monotonic_vertical_order:C{i + 2}_C{i + 3}")

    # Check degenerate endplates for C2 and C7 (critical for C2-C7 Cobb angle)
    c2_len = float(np.linalg.norm(keypoints_xy[1] - keypoints_xy[0]))
    c7_len = float(np.linalg.norm(keypoints_xy[22] - keypoints_xy[21]))
    if c2_len < 2.0:
        issues.append("degenerate_c2_inferior_endplate")
    if c7_len < 2.0:
        issues.append("degenerate_c7_inferior_endplate")

    return issues


def validate_dataset(
    images_dir: str | Path,
    labels_dir: str | Path,
    landmark_names: List[str],
    metadata_excel: Optional[str | Path] = None,
) -> ValidationReport:
    """Validate 100% of PNG images and LabelMe JSON annotations in CSXA V3.0."""
    img_root = Path(images_dir)
    lbl_root = Path(labels_dir)

    if not img_root.exists():
        raise FileNotFoundError(f"Images directory not found: {img_root}")
    if not lbl_root.exists():
        raise FileNotFoundError(f"Labels directory not found: {lbl_root}")

    image_files = {
        p.stem: p for p in sorted(img_root.iterdir()) if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    }
    json_files = {p.stem: p for p in sorted(lbl_root.iterdir()) if p.is_file() and p.suffix.lower() == ".json"}

    all_stems = sorted(set(image_files.keys()) | set(json_files.keys()))
    meta_df = load_metadata_excel(metadata_excel)
    meta_map = meta_df.set_index("stem").to_dict(orient="index") if meta_df is not None else {}

    records: List[Dict[str, Any]] = []
    error_rows: List[Dict[str, Any]] = []

    for stem in all_stems:
        img_path = image_files.get(stem)
        json_path = json_files.get(stem)
        fn_meta = parse_csxa_filename(stem)
        excel_meta = meta_map.get(stem, {})

        errors: List[str] = []
        warnings: List[str] = []

        if not fn_meta.is_valid_convention:
            warnings.append("non_standard_7digit_filename")

        width, height = None, None
        if img_path is None:
            errors.append("missing_image_file")
        else:
            try:
                width, height = get_image_size(img_path)
            except Exception as exc:
                errors.append(f"corrupt_image:{exc}")

        valid_kpts = 0
        c2_c7_angle_approx = np.nan
        if json_path is None:
            errors.append("missing_json_file")
        else:
            parsed = load_labelme_keypoints(json_path, landmark_names)
            errors.extend(parsed.errors)
            warnings.extend(parsed.warnings)
            valid_kpts = int(np.sum(parsed.visibility == 2))

            if width is not None and height is not None:
                if parsed.image_width_json is not None and parsed.image_width_json != width:
                    warnings.append(f"width_mismatch:json={parsed.image_width_json}_img={width}")
                if parsed.image_height_json is not None and parsed.image_height_json != height:
                    warnings.append(f"height_mismatch:json={parsed.image_height_json}_img={height}")

                if valid_kpts == len(landmark_names):
                    sanity_issues = _check_anatomical_sanity(parsed.keypoints_xy, width, height)
                    for issue in sanity_issues:
                        if issue.endswith("out_of_bounds") or issue.startswith("degenerate_"):
                            errors.append(issue)
                        else:
                            warnings.append(issue)

                    # Quick approximate C2-C7 angle for EDA stratification fallback (lordosis positive)
                    u = parsed.keypoints_xy[1] - parsed.keypoints_xy[0]
                    v = parsed.keypoints_xy[22] - parsed.keypoints_xy[21]
                    denom = float(np.linalg.norm(u) * np.linalg.norm(v))
                    if denom > 1e-8:
                        cross = float(u[1] * v[0] - u[0] * v[1])
                        dot = float(np.dot(u, v))
                        c2_c7_angle_approx = float(np.degrees(np.arctan2(cross, dot)))

        is_valid = len(errors) == 0
        record = {
            "stem": stem,
            "is_valid": is_valid,
            "image_path": str(img_path) if img_path else "",
            "json_path": str(json_path) if json_path else "",
            "width": width,
            "height": height,
            "num_valid_keypoints": valid_kpts,
            "gender": fn_meta.gender or "",
            "age": fn_meta.age,
            "patient_id": excel_meta.get("patient_id", stem),
            "curvature": excel_meta.get("curvature", "Unknown"),
            "pixel_equivalent": excel_meta.get("pixel_equivalent", np.nan),
            "c2_c7_cobb_excel": excel_meta.get("c2_c7_cobb_excel", np.nan),
            "c2_c7_cobb_approx_deg": c2_c7_angle_approx,
            "num_errors": len(errors),
            "num_warnings": len(warnings),
            "errors": "; ".join(errors),
            "warnings": "; ".join(warnings),
        }
        records.append(record)

        if errors or warnings:
            error_rows.append(
                {
                    "stem": stem,
                    "severity": "ERROR" if errors else "WARNING",
                    "errors": "; ".join(errors),
                    "warnings": "; ".join(warnings),
                }
            )

    records_df = pd.DataFrame(records)
    errors_df = pd.DataFrame(error_rows)

    valid_df = records_df[records_df["is_valid"]] if not records_df.empty else records_df
    summary: Dict[str, Any] = {
        "total_stems_scanned": int(len(records_df)),
        "total_images_found": int(len(image_files)),
        "total_jsons_found": int(len(json_files)),
        "valid_samples": int(len(valid_df)),
        "invalid_samples": int(len(records_df) - len(valid_df)),
        "samples_with_warnings": int((records_df["num_warnings"] > 0).sum()) if not records_df.empty else 0,
        "resolution_stats": {
            "min_width": int(valid_df["width"].min()) if not valid_df.empty else None,
            "max_width": int(valid_df["width"].max()) if not valid_df.empty else None,
            "median_width": float(valid_df["width"].median()) if not valid_df.empty else None,
            "min_height": int(valid_df["height"].min()) if not valid_df.empty else None,
            "max_height": int(valid_df["height"].max()) if not valid_df.empty else None,
            "median_height": float(valid_df["height"].median()) if not valid_df.empty else None,
        },
        "gender_distribution": (
            valid_df["gender"].replace("", "Unknown").value_counts().to_dict() if not valid_df.empty else {}
        ),
        "curvature_distribution": (
            valid_df["curvature"].value_counts().to_dict() if not valid_df.empty else {}
        ),
        "age_stats": {
            "min": float(valid_df["age"].dropna().min()) if not valid_df["age"].dropna().empty else None,
            "max": float(valid_df["age"].dropna().max()) if not valid_df["age"].dropna().empty else None,
            "mean": round(float(valid_df["age"].dropna().mean()), 2) if not valid_df["age"].dropna().empty else None,
        },
        "pixel_equivalent_available": int(valid_df["pixel_equivalent"].notna().sum()) if not valid_df.empty else 0,
    }

    return ValidationReport(records_df=records_df, errors_df=errors_df, summary=summary)


def save_validation_report(report: ValidationReport, output_dir: str | Path) -> Dict[str, Path]:
    """Save EDA summary JSON, CSV tables, error log, and Markdown report for Milestone M1."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    summary_json = out / "eda_summary.json"
    records_csv = out / "eda_records.csv"
    errors_csv = out / "data_errors.csv"
    report_md = out / "eda_report.md"

    with summary_json.open("w", encoding="utf-8") as f:
        json.dump(report.summary, f, indent=2, ensure_ascii=False)

    report.records_df.to_csv(records_csv, index=False, encoding="utf-8-sig")
    report.errors_df.to_csv(errors_csv, index=False, encoding="utf-8-sig")

    s = report.summary
    md_lines = [
        "# Báo cáo Kiểm tra & Mô tả Dữ liệu CSXA V3.0 (Milestone M1)",
        "",
        "## 1. Tổng quan kiểm tra tự động (100% ảnh & nhãn)",
        f"- Tổng số mẫu quét: **{s['total_stems_scanned']}**",
        f"- Số ảnh tìm thấy: **{s['total_images_found']}** | Số tệp JSON tìm thấy: **{s['total_jsons_found']}**",
        f"- Số mẫu hợp lệ (đủ 23 điểm chuẩn & không lỗi nghiêm trọng): **{s['valid_samples']}**",
        f"- Số mẫu lỗi cần loại bỏ/xử lý: **{s['invalid_samples']}**",
        f"- Số mẫu có cảnh báo nhẹ (warnings): **{s['samples_with_warnings']}**",
        f"- Số mẫu có `pixel_equivalent`: **{s['pixel_equivalent_available']}**",
        "",
        "## 2. Thống kê độ phân giải ảnh",
        f"- Chiều rộng (px): min={s['resolution_stats']['min_width']}, median={s['resolution_stats']['median_width']}, max={s['resolution_stats']['max_width']}",
        f"- Chiều cao (px): min={s['resolution_stats']['min_height']}, median={s['resolution_stats']['median_height']}, max={s['resolution_stats']['max_height']}",
        "",
        "## 3. Phân bố giới tính & tuổi",
        f"- Giới tính: `{s['gender_distribution']}`",
        f"- Tuổi: min={s['age_stats']['min']}, mean={s['age_stats']['mean']}, max={s['age_stats']['max']}",
        "",
        "## 4. Phân bố nhóm độ cong cột sống cổ (Modified Toyama)",
    ]
    for k, v in s["curvature_distribution"].items():
        md_lines.append(f"- **{k}**: {v}")

    report_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return {
        "summary_json": summary_json,
        "records_csv": records_csv,
        "errors_csv": errors_csv,
        "report_md": report_md,
    }
