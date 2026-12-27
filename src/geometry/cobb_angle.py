"""Geometric module for computing C2-C7 and C2-C6 Cobb angles on 23 CSXA landmarks (Week 15 / Milestone M4)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np


@dataclass
class CobbAngleResult:
    """Structured clinical Cobb angle measurement between two vertebral endplates."""

    valid: bool
    signed_deg: float  # Positive = Lordosis (physiological extension), Negative = Kyphosis
    abs_deg: float  # |signed_deg| in [0, 180]
    acute_line_deg: float  # Acute angle between undirected endplate lines in [0, 90]
    upper_segment_len_px: float
    lower_segment_len_px: float
    intersection_xy: Optional[Tuple[float, float]] = None
    curvature_hint: str = "Unknown"
    warnings: List[str] = field(default_factory=list)


def compute_line_intersection(
    p1: np.ndarray,
    p2: np.ndarray,
    q1: np.ndarray,
    q2: np.ndarray,
    parallel_eps: float = 1e-6,
) -> Optional[Tuple[float, float]]:
    """Compute 2D intersection point of infinite lines (p1-p2) and (q1-q2), or None if nearly parallel."""
    d1 = np.asarray(p2, dtype=np.float64) - np.asarray(p1, dtype=np.float64)
    d2 = np.asarray(q2, dtype=np.float64) - np.asarray(q1, dtype=np.float64)
    denom = float(d1[0] * d2[1] - d1[1] * d2[0])
    scale = float(np.linalg.norm(d1) * np.linalg.norm(d2))
    if scale <= 1e-12 or abs(denom) <= parallel_eps * scale:
        return None

    diff = np.asarray(q1, dtype=np.float64) - np.asarray(p1, dtype=np.float64)
    t = float(diff[0] * d2[1] - diff[1] * d2[0]) / denom
    inter = np.asarray(p1, dtype=np.float64) + t * d1
    return (float(inter[0]), float(inter[1]))


def classify_cobb_curvature_hint(signed_deg: float, straight_threshold_deg: float = 5.0) -> str:
    """Return a simple clinical alignment hint from signed C2-C7 Cobb angle."""
    if not math.isfinite(signed_deg):
        return "Invalid"
    if signed_deg > straight_threshold_deg:
        return "Lordotic (+)"
    if signed_deg < -straight_threshold_deg:
        return "Kyphotic (-)"
    return "Straight"


def compute_angle_between_segments(
    p1: np.ndarray,
    p2: np.ndarray,
    q1: np.ndarray,
    q2: np.ndarray,
    min_segment_length_px: float = 2.0,
    sign_convention: str = "lordosis_positive",
) -> CobbAngleResult:
    """Compute signed and undirected Cobb angle (degrees) between upper (p1->p2) and lower (q1->q2) endplates.

    Coordinate convention (standard image space: +x right/posterior, +y down/inferior; CSXA spine faces left):
      - p1 = C2 bottom left (anterior),  p2 = C2 bottom right (posterior) -> vector u = p2 - p1
      - q1 = C7 bottom left (anterior),  q2 = C7 bottom right (posterior) -> vector v = q2 - q1
      - For physiological lordosis (forward-convex '(' arc facing left), C2 endplate slopes down-right (u_y > 0)
        and C7 endplate slopes up-right (v_y < 0), converging posteriorly on the right.
      - Thus u_y*v_x - u_x*v_y > 0 corresponds to positive Lordosis (+) under 'lordosis_positive'.
    """
    p1_a = np.asarray(p1, dtype=np.float64)
    p2_a = np.asarray(p2, dtype=np.float64)
    q1_a = np.asarray(q1, dtype=np.float64)
    q2_a = np.asarray(q2, dtype=np.float64)
    warnings: List[str] = []

    if not (
        np.all(np.isfinite(p1_a))
        and np.all(np.isfinite(p2_a))
        and np.all(np.isfinite(q1_a))
        and np.all(np.isfinite(q2_a))
    ):
        return CobbAngleResult(
            valid=False,
            signed_deg=float("nan"),
            abs_deg=float("nan"),
            acute_line_deg=float("nan"),
            upper_segment_len_px=float("nan"),
            lower_segment_len_px=float("nan"),
            curvature_hint="Invalid",
            warnings=["non_finite_endpoints"],
        )

    u = p2_a - p1_a
    v = q2_a - q1_a
    len_u = float(np.linalg.norm(u))
    len_v = float(np.linalg.norm(v))

    if len_u < min_segment_length_px:
        warnings.append(f"degenerate_upper_segment(len={len_u:.3f}px<{min_segment_length_px}px)")
    if len_v < min_segment_length_px:
        warnings.append(f"degenerate_lower_segment(len={len_v:.3f}px<{min_segment_length_px}px)")
    if warnings:
        return CobbAngleResult(
            valid=False,
            signed_deg=float("nan"),
            abs_deg=float("nan"),
            acute_line_deg=float("nan"),
            upper_segment_len_px=len_u,
            lower_segment_len_px=len_v,
            curvature_hint="Invalid",
            warnings=warnings,
        )

    # Posterior convergence (Lordosis on left-facing X-ray in +x right, +y down coords) => u_y*v_x - u_x*v_y > 0
    lordosis_cross = float(u[1] * v[0] - u[0] * v[1])
    dot = float(u[0] * v[0] + u[1] * v[1])
    signed_deg = float(math.degrees(math.atan2(lordosis_cross, dot)))

    if sign_convention == "kyphosis_positive":
        signed_deg = -signed_deg
    elif sign_convention != "lordosis_positive":
        raise ValueError(f"Unknown sign_convention='{sign_convention}'. Use 'lordosis_positive' or 'kyphosis_positive'.")

    abs_deg = abs(signed_deg)
    # Undirected acute angle between two lines is always in [0, 90]
    cos_acute = min(1.0, abs(dot) / (len_u * len_v))
    acute_line_deg = float(math.degrees(math.acos(cos_acute)))

    if abs_deg > 90.0 + 1e-6:
        warnings.append(f"obtuse_vector_angle({abs_deg:.2f}deg):check_left_right_landmark_orientation")

    inter = compute_line_intersection(p1_a, p2_a, q1_a, q2_a)
    hint = classify_cobb_curvature_hint(signed_deg)

    return CobbAngleResult(
        valid=True,
        signed_deg=signed_deg,
        abs_deg=abs_deg,
        acute_line_deg=acute_line_deg,
        upper_segment_len_px=len_u,
        lower_segment_len_px=len_v,
        intersection_xy=inter,
        curvature_hint=hint,
        warnings=warnings,
    )


def compute_c2_c7_cobb(
    keypoints_xy: np.ndarray,
    upper_indices: Tuple[int, int] = (0, 1),
    lower_indices: Tuple[int, int] = (21, 22),
    min_segment_length_px: float = 2.0,
    sign_convention: str = "lordosis_positive",
) -> CobbAngleResult:
    """Compute C2-C7 Cobb angle from 23 CSXA keypoints (inferior endplate of C2 vs inferior endplate of C7)."""
    pts = np.asarray(keypoints_xy, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] < 23 or pts.shape[1] != 2:
        raise ValueError(f"Expected keypoints_xy of shape (23, 2), got {pts.shape}")
    return compute_angle_between_segments(
        pts[upper_indices[0]],
        pts[upper_indices[1]],
        pts[lower_indices[0]],
        pts[lower_indices[1]],
        min_segment_length_px=min_segment_length_px,
        sign_convention=sign_convention,
    )


def compute_c2_c6_cobb(
    keypoints_xy: np.ndarray,
    upper_indices: Tuple[int, int] = (0, 1),
    lower_indices: Tuple[int, int] = (17, 18),
    min_segment_length_px: float = 2.0,
    sign_convention: str = "lordosis_positive",
) -> CobbAngleResult:
    """Compute secondary C2-C6 Cobb angle (inferior endplate of C2 vs inferior endplate of C6)."""
    return compute_c2_c7_cobb(
        keypoints_xy,
        upper_indices=upper_indices,
        lower_indices=lower_indices,
        min_segment_length_px=min_segment_length_px,
        sign_convention=sign_convention,
    )


def compute_batch_c2_c7_cobb(
    keypoints_batch: np.ndarray,
    upper_indices: Tuple[int, int] = (0, 1),
    lower_indices: Tuple[int, int] = (21, 22),
    min_segment_length_px: float = 2.0,
    sign_convention: str = "lordosis_positive",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute signed_deg, abs_deg, and valid mask for a batch of 23-keypoint predictions (N, 23, 2)."""
    arr = np.asarray(keypoints_batch, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[1] < 23 or arr.shape[2] != 2:
        raise ValueError(f"Expected batch shape (N, 23, 2), got {arr.shape}")

    n = arr.shape[0]
    signed = np.full((n,), np.nan, dtype=np.float64)
    abs_ang = np.full((n,), np.nan, dtype=np.float64)
    valid = np.zeros((n,), dtype=bool)

    for i in range(n):
        res = compute_c2_c7_cobb(
            arr[i],
            upper_indices=upper_indices,
            lower_indices=lower_indices,
            min_segment_length_px=min_segment_length_px,
            sign_convention=sign_convention,
        )
        valid[i] = res.valid
        signed[i] = res.signed_deg
        abs_ang[i] = res.abs_deg
    return signed, abs_ang, valid
