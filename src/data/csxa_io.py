"""I/O parsers for Cervical Spine X-ray Atlas (CSXA V3.0) PNG images, LabelMe JSONs, and Excel metadata."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image


@dataclass
class FilenameMetadata:
    """Parsed metadata from CSXA 7-digit filename convention (e.g., '0101120')."""

    stem: str
    sequence_id: Optional[str] = None
    gender_code: Optional[int] = None
    gender: Optional[str] = None  # "F" (1) or "M" (0)
    age: Optional[int] = None
    is_valid_convention: bool = False


@dataclass
class LabelMeParseResult:
    """Structured parse output for a single CSXA LabelMe JSON annotation."""

    json_path: Path
    keypoints_xy: np.ndarray  # shape (23, 2), float64; NaN where missing
    visibility: np.ndarray  # shape (23,), int64; 2=visible, 0=missing
    image_width_json: Optional[int] = None
    image_height_json: Optional[int] = None
    image_path_json: Optional[str] = None
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


def _normalize_label(label: str) -> str:
    """Normalize whitespace and casing for forgiving label comparison."""
    return " ".join(label.strip().lower().split())


def parse_csxa_filename(stem: str) -> FilenameMetadata:
    """Parse CSXA V3.0 7-digit filename: DDDD (seq) + G (1=F, 0=M) + AA (age)."""
    match = re.fullmatch(r"(\d{4})([01])(\d{2})", stem)
    if not match:
        return FilenameMetadata(stem=stem, is_valid_convention=False)

    seq_id, gender_str, age_str = match.groups()
    gender_code = int(gender_str)
    return FilenameMetadata(
        stem=stem,
        sequence_id=seq_id,
        gender_code=gender_code,
        gender="F" if gender_code == 1 else "M",
        age=int(age_str),
        is_valid_convention=True,
    )


def get_image_size(image_path: str | Path) -> Tuple[int, int]:
    """Return (width, height) of an image without decoding full pixel buffer."""
    with Image.open(image_path) as img:
        return img.size


def load_labelme_keypoints(
    json_path: str | Path,
    landmark_names: List[str],
) -> LabelMeParseResult:
    """Parse a LabelMe JSON annotation into canonical ordered (N, 2) pixel coordinates."""
    path = Path(json_path)
    num_kpts = len(landmark_names)
    keypoints_xy = np.full((num_kpts, 2), np.nan, dtype=np.float64)
    visibility = np.zeros((num_kpts,), dtype=np.int64)
    errors: List[str] = []
    warnings: List[str] = []

    if not path.exists():
        errors.append("missing_json_file")
        return LabelMeParseResult(path, keypoints_xy, visibility, errors=errors)

    try:
        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
    except Exception as exc:
        errors.append(f"invalid_json:{exc}")
        return LabelMeParseResult(path, keypoints_xy, visibility, errors=errors)

    exact_map: Dict[str, int] = {name: idx for idx, name in enumerate(landmark_names)}
    norm_map: Dict[str, int] = {_normalize_label(name): idx for idx, name in enumerate(landmark_names)}

    shapes = payload.get("shapes", [])
    if not isinstance(shapes, list):
        errors.append("invalid_shapes_field")
        return LabelMeParseResult(path, keypoints_xy, visibility, errors=errors)

    seen_indices: Dict[int, int] = {}
    for shape in shapes:
        if not isinstance(shape, dict):
            warnings.append("non_dict_shape_skipped")
            continue

        raw_label = str(shape.get("label", ""))
        if raw_label in exact_map:
            idx = exact_map[raw_label]
        else:
            norm_label = _normalize_label(raw_label)
            if norm_label in norm_map:
                idx = norm_map[norm_label]
                warnings.append(f"non_exact_label_case_or_space:{raw_label}")
            else:
                warnings.append(f"unknown_label:{raw_label}")
                continue

        points = shape.get("points", [])
        if isinstance(points, list) and len(points) == 1 and isinstance(points[0], (list, tuple)) and len(points[0]) >= 2:
            x_val, y_val = float(points[0][0]), float(points[0][1])
        elif isinstance(points, list) and len(points) == 2 and all(isinstance(v, (int, float)) for v in points):
            x_val, y_val = float(points[0]), float(points[1])
        elif (
            isinstance(points, list)
            and len(points) >= 2
            and all(isinstance(pt, (list, tuple)) and len(pt) >= 2 for pt in points)
        ):
            # CSXA V3.0 real data edge case: annotator micro-double-clicked with LabelMe polygon tool
            arr = np.asarray([[float(pt[0]), float(pt[1])] for pt in points], dtype=np.float64)
            spread = float(np.max(np.linalg.norm(arr - arr.mean(axis=0, keepdims=True), axis=1)))
            if np.all(np.isfinite(arr)) and spread <= 10.0:
                x_val, y_val = float(arr[:, 0].mean()), float(arr[:, 1].mean())
                warnings.append(f"micro_polygon_averaged:{landmark_names[idx]}(n={len(points)},spread={spread:.2f}px)")
            else:
                errors.append(f"invalid_point_format:{landmark_names[idx]}")
                continue
        else:
            errors.append(f"invalid_point_format:{landmark_names[idx]}")
            continue

        if not (math.isfinite(x_val) and math.isfinite(y_val)):
            errors.append(f"non_finite_coord:{landmark_names[idx]}")
            continue

        if idx in seen_indices:
            errors.append(f"duplicate_landmark:{landmark_names[idx]}")
        seen_indices[idx] = seen_indices.get(idx, 0) + 1

        keypoints_xy[idx, 0] = x_val
        keypoints_xy[idx, 1] = y_val
        visibility[idx] = 2

    missing = [landmark_names[i] for i in range(num_kpts) if visibility[i] == 0]
    if missing:
        errors.append(f"missing_landmarks({len(missing)}):{','.join(missing[:5])}")

    img_w = payload.get("imageWidth")
    img_h = payload.get("imageHeight")
    return LabelMeParseResult(
        json_path=path,
        keypoints_xy=keypoints_xy,
        visibility=visibility,
        image_width_json=int(img_w) if img_w is not None else None,
        image_height_json=int(img_h) if img_h is not None else None,
        image_path_json=payload.get("imagePath"),
        errors=errors,
        warnings=warnings,
    )


CURVATURE_CODE_MAP: Dict[str, str] = {
    "1": "Lordotic",
    "1.0": "Lordotic",
    "2": "Straight",
    "2.0": "Straight",
    "3": "Sigmoid1",
    "3.0": "Sigmoid1",
    "4": "Sigmoid2",
    "4.0": "Sigmoid2",
    "5": "Kyphotic",
    "5.0": "Kyphotic",
}


def load_metadata_excel(excel_path: Optional[str | Path]) -> Optional[pd.DataFrame]:
    """Load CSXA datasets.xlsx metadata (supports both official 2-row header CSXA V3.0 & flat 1-row Excel)."""
    if excel_path is None:
        return None
    path = Path(excel_path)
    if not path.exists():
        return None

    # Detect official CSXA V3.0 2-row grouped header (row 0 = 'Order'/'Basic information', row 1 = 'Number'/...)
    preview = pd.read_excel(path, nrows=2)
    is_csxa_two_row = (
        len(preview) >= 1
        and str(preview.columns[0]).strip().lower() == "order"
        and str(preview.iloc[0, 0]).strip().lower() == "number"
    )
    df = pd.read_excel(path, header=1 if is_csxa_two_row else 0)
    if df.empty:
        return None

    col_lookup = {str(c).strip().lower(): c for c in df.columns}
    out = pd.DataFrame()

    if is_csxa_two_row:
        num_col = col_lookup.get("number", df.columns[0])
        gender_col = next((v for k, v in col_lookup.items() if k.startswith("gender")), df.columns[1])
        age_col = col_lookup.get("age", df.columns[2])

        valid_rows = df[num_col].notna() & df[gender_col].notna() & df[age_col].notna()
        df = df[valid_rows].reset_index(drop=True)

        out["stem"] = [
            f"{int(round(float(n))):04d}{int(round(float(g)))}{int(round(float(a))):02d}"
            for n, g, a in zip(df[num_col], df[gender_col], df[age_col])
        ]
    else:
        id_candidates = ["stem", "image_id", "image", "filename", "file_name", "name", "id", "number", "no"]
        id_col = next((col_lookup[c] for c in id_candidates if c in col_lookup), df.columns[0])
        out["stem"] = (
            df[id_col]
            .astype(str)
            .str.strip()
            .str.replace(r"\.(png|jpg|jpeg|json)$", "", regex=True, case=False)
            .str.replace(r"\.0$", "", regex=True)
        )
        out["stem"] = out["stem"].apply(lambda s: s.zfill(7) if s.isdigit() and len(s) < 7 else s)

    # Curvature column (Modified Toyama: supports text names OR official numeric codes 1..5)
    curv_col = next(
        (v for k, v in col_lookup.items() if any(t in k for t in ("curvature", "toyama", "doctor label", "group"))),
        None,
    )
    if curv_col is not None:
        raw_curv = df[curv_col].astype(str).str.strip()
        out["curvature"] = raw_curv.map(lambda s: CURVATURE_CODE_MAP.get(s, s))

    # Pixel equivalent column:
    # Official CSXA V3.0 datasets.xlsx stores Pixel equivalent in px/cm (median ~40-50 px/cm = linear_scale in cm).
    # We standardize pixel_equivalent to px/mm (dividing by 10 when scale is in cm) so mm = px / pixel_equivalent!
    pe_col = next(
        (v for k, v in col_lookup.items() if k in ("pixel_equivalent", "pixel equivalent", "pixel_scale", "px_per_mm", "scale")),
        None,
    )
    if pe_col is not None:
        pe_num = pd.to_numeric(df[pe_col], errors="coerce")
        has_linear_scale_cm = "linear scale" in col_lookup and float(pe_num.dropna().median()) > 15.0
        if has_linear_scale_cm:
            out["pixel_equivalent_raw_px_per_cm"] = pe_num
            out["pixel_equivalent"] = pe_num / 10.0  # Exact px/mm!
        else:
            out["pixel_equivalent"] = pe_num

    # Optional patient_id column
    pid_col = next((col_lookup[c] for c in ("patient_id", "patient", "subject_id", "case_id") if c in col_lookup), None)
    if pid_col is not None:
        out["patient_id"] = df[pid_col].astype(str).str.strip()

    # Optional reference C2-C7 Cobb angle from Excel (official column name is 'C2-7Cobb')
    cobb_col = next(
        (
            v
            for k, v in col_lookup.items()
            if k.replace(" ", "").replace("_", "").replace("-", "") in ("c27cobb", "c2c7cobb", "cobbc2c7")
        ),
        None,
    )
    if cobb_col is not None:
        out["c2_c7_cobb_excel"] = pd.to_numeric(df[cobb_col], errors="coerce")

    return out.drop_duplicates(subset=["stem"]).reset_index(drop=True)
