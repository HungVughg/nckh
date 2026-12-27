"""End-to-end Hybrid YOLO11-Pose–GCN pipeline and PACS-style clinical Cobb angle visualization (Milestone M4)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from src.geometry.cobb_angle import CobbAngleResult, compute_c2_c6_cobb, compute_c2_c7_cobb
from src.models.anatomical_graph import get_anatomical_edges
from src.models.gcn_refiner import TORCH_AVAILABLE, load_gcn_checkpoint, predict_with_gcn_refiner
from src.models.yolo_pose import YOLO11PoseModel
from src.utils.visualization import VERTEBRA_COLORS, VERTEBRA_GROUPS


@dataclass
class HybridPrediction:
    """Complete end-to-end output for one cervical radiograph (23 points + graph + C2-C7 Cobb angle)."""

    image_path: str
    image_size: Tuple[int, int]
    detected: bool
    bbox_xyxy: np.ndarray
    bbox_conf: float
    raw_kpts_xy: np.ndarray  # YOLO11-Pose 23 points (23, 2)
    raw_conf: np.ndarray  # YOLO11-Pose confidences (23,)
    refined_kpts_xy: np.ndarray  # GCN-refined 23 points (23, 2)
    gcn_applied: bool
    cobb_c2_c7_raw: Optional[CobbAngleResult]
    cobb_c2_c7_refined: Optional[CobbAngleResult]
    cobb_c2_c6_refined: Optional[CobbAngleResult]
    c2_c7_mean_conf: float
    clinical_review_flag: bool  # True if confidence on C2/C7 endplates is below safety threshold

    def to_dict(self) -> Dict[str, Any]:
        return {
            "image_path": self.image_path,
            "image_size": list(self.image_size),
            "detected": self.detected,
            "bbox_conf": round(float(self.bbox_conf), 4),
            "gcn_applied": self.gcn_applied,
            "c2_c7_mean_conf": round(float(self.c2_c7_mean_conf), 4),
            "clinical_review_flag": self.clinical_review_flag,
            "cobb_c2_c7_raw_deg": (
                round(float(self.cobb_c2_c7_raw.signed_deg), 3)
                if (self.cobb_c2_c7_raw and self.cobb_c2_c7_raw.valid)
                else None
            ),
            "cobb_c2_c7_refined_deg": (
                round(float(self.cobb_c2_c7_refined.signed_deg), 3)
                if (self.cobb_c2_c7_refined and self.cobb_c2_c7_refined.valid)
                else None
            ),
            "cobb_c2_c6_refined_deg": (
                round(float(self.cobb_c2_c6_refined.signed_deg), 3)
                if (self.cobb_c2_c6_refined and self.cobb_c2_c6_refined.valid)
                else None
            ),
            "curvature_hint": self.cobb_c2_c7_refined.curvature_hint if self.cobb_c2_c7_refined else "Invalid",
            "raw_keypoints_xy": np.round(self.raw_kpts_xy, 2).tolist(),
            "refined_keypoints_xy": np.round(self.refined_kpts_xy, 2).tolist(),
            "keypoint_confidences": np.round(self.raw_conf, 4).tolist(),
        }


class HybridYOLO11PoseGCN:
    """Unified end-to-end YOLO11-Pose -> 23-Node Anatomical GCN -> C2-C7 Cobb Angle pipeline."""

    def __init__(
        self,
        yolo_weights: Optional[str | Path] = None,
        gcn_checkpoint: Optional[str | Path] = None,
        device: str = "cpu",
        imgsz: int = 640,
        sign_convention: str = "lordosis_positive",
        clinical_conf_threshold: float = 0.55,
    ) -> None:
        self.device = device
        self.imgsz = int(imgsz)
        self.sign_convention = sign_convention
        self.clinical_conf_threshold = float(clinical_conf_threshold)

        self.yolo_model = YOLO11PoseModel(str(yolo_weights), num_keypoints=23) if yolo_weights else None
        self.gcn_model = None
        self.gcn_meta: Dict[str, Any] = {}
        if gcn_checkpoint is not None:
            self.gcn_model, self.gcn_meta = load_gcn_checkpoint(gcn_checkpoint, device=device)

    def refine_batch(self, raw_kpts_px: np.ndarray, raw_conf: Optional[np.ndarray] = None) -> np.ndarray:
        """Apply trained Anatomical GCN refiner to a batch (N, 23, 2) or single sample (23, 2)."""
        if self.gcn_model is None:
            return np.asarray(raw_kpts_px, dtype=np.float64).copy()
        return predict_with_gcn_refiner(self.gcn_model, raw_kpts_px, raw_conf, device=self.device)

    def predict_from_coarse(
        self,
        image_path: str | Path,
        image_size: Tuple[int, int],
        raw_kpts_xy: np.ndarray,
        raw_conf: Optional[np.ndarray] = None,
        bbox_xyxy: Optional[np.ndarray] = None,
        bbox_conf: float = 1.0,
    ) -> HybridPrediction:
        """Run Stage-2 GCN refinement + Cobb C2-C7 calculation from pre-computed coarse landmarks."""
        raw_pts = np.asarray(raw_kpts_xy, dtype=np.float64)
        confs = np.asarray(raw_conf, dtype=np.float64) if raw_conf is not None else np.ones((23,), dtype=np.float64)
        bbox = np.asarray(bbox_xyxy, dtype=np.float64) if bbox_xyxy is not None else np.array([0, 0, image_size[0], image_size[1]], dtype=np.float64)

        gcn_applied = self.gcn_model is not None and TORCH_AVAILABLE
        refined_pts = self.refine_batch(raw_pts, confs) if gcn_applied else raw_pts.copy()

        cobb_raw = compute_c2_c7_cobb(raw_pts, sign_convention=self.sign_convention)
        cobb_ref = compute_c2_c7_cobb(refined_pts, sign_convention=self.sign_convention)
        c2_c6_ref = compute_c2_c6_cobb(refined_pts, sign_convention=self.sign_convention)

        # Clinical safety check: monitor confidence specifically on the 4 endplate landmarks defining C2-C7 Cobb
        c2_c7_mean_conf = float(np.mean(confs[[0, 1, 21, 22]]))
        review_flag = (c2_c7_mean_conf < self.clinical_conf_threshold) or (not cobb_ref.valid) or bool(cobb_ref.warnings)

        return HybridPrediction(
            image_path=str(image_path),
            image_size=image_size,
            detected=True,
            bbox_xyxy=bbox,
            bbox_conf=bbox_conf,
            raw_kpts_xy=raw_pts,
            raw_conf=confs,
            refined_kpts_xy=refined_pts,
            gcn_applied=gcn_applied,
            cobb_c2_c7_raw=cobb_raw,
            cobb_c2_c7_refined=cobb_ref,
            cobb_c2_c6_refined=c2_c6_ref,
            c2_c7_mean_conf=c2_c7_mean_conf,
            clinical_review_flag=review_flag,
        )

    def predict_image(self, image_path: str | Path, conf: float = 0.15) -> HybridPrediction:
        """Run full end-to-end inference on an X-ray: YOLO11-Pose -> GCN -> C2-C7 Cobb Angle."""
        if self.yolo_model is None:
            raise ValueError("yolo_weights must be provided to call predict_image().")

        pose_pred = self.yolo_model.predict_image(
            image_path=image_path,
            imgsz=self.imgsz,
            conf=conf,
            device=self.device,
        )
        if not pose_pred.detected:
            return HybridPrediction(
                image_path=str(image_path),
                image_size=pose_pred.image_size,
                detected=False,
                bbox_xyxy=pose_pred.bbox_xyxy,
                bbox_conf=0.0,
                raw_kpts_xy=pose_pred.keypoints_xy,
                raw_conf=pose_pred.keypoint_conf,
                refined_kpts_xy=pose_pred.keypoints_xy.copy(),
                gcn_applied=False,
                cobb_c2_c7_raw=None,
                cobb_c2_c7_refined=None,
                cobb_c2_c6_refined=None,
                c2_c7_mean_conf=0.0,
                clinical_review_flag=True,
            )

        return self.predict_from_coarse(
            image_path=image_path,
            image_size=pose_pred.image_size,
            raw_kpts_xy=pose_pred.keypoints_xy,
            raw_conf=pose_pred.keypoint_conf,
            bbox_xyxy=pose_pred.bbox_xyxy,
            bbox_conf=pose_pred.bbox_conf,
        )


def _extend_segment(p1: np.ndarray, p2: np.ndarray, extend_factor: float = 1.6) -> Tuple[np.ndarray, np.ndarray]:
    """Extend a finite vertebral endplate segment outward on both sides for PACS-style Cobb visualization."""
    mid = 0.5 * (p1 + p2)
    half = 0.5 * (p2 - p1) * extend_factor
    return mid - half, mid + half


def draw_hybrid_clinical_overlay(
    image_path: str | Path,
    refined_kpts_xy: np.ndarray,
    cobb_result: CobbAngleResult,
    save_path: str | Path,
    raw_kpts_xy: Optional[np.ndarray] = None,
    gt_cobb_deg: Optional[float] = None,
    topology: str = "full_anatomical",
    show_graph: bool = True,
    title: Optional[str] = None,
) -> Path:
    """Render clinical PACS-style overlay with 23 landmarks, anatomical graph, C2/C7 Cobb lines & angle panel."""
    img_np = np.asarray(Image.open(image_path).convert("RGB"))
    h, w = img_np.shape[:2]

    fig, ax = plt.subplots(figsize=(7.0, 8.8), dpi=140)
    ax.imshow(img_np)

    # 1. Optional anatomical graph edges (subtle translucent web)
    if show_graph:
        edges = get_anatomical_edges(topology)
        for u, v in edges:
            ax.plot(
                [refined_kpts_xy[u, 0], refined_kpts_xy[v, 0]],
                [refined_kpts_xy[u, 1], refined_kpts_xy[v, 1]],
                color="#E2E8F0",
                linewidth=0.75,
                alpha=0.45,
                zorder=2,
            )

    # 2. Optional coarse YOLO points + displacement vectors (shows GCN refinement clearly!)
    if raw_kpts_xy is not None and np.all(np.isfinite(raw_kpts_xy)):
        ax.scatter(
            raw_kpts_xy[:, 0],
            raw_kpts_xy[:, 1],
            s=22,
            facecolors="none",
            edgecolors="#FDE047",
            linewidths=0.9,
            alpha=0.85,
            zorder=4,
            label="YOLO11-Pose (Raw)",
        )
        for i in range(23):
            if np.linalg.norm(refined_kpts_xy[i] - raw_kpts_xy[i]) >= 1.0:
                ax.plot(
                    [raw_kpts_xy[i, 0], refined_kpts_xy[i, 0]],
                    [raw_kpts_xy[i, 1], refined_kpts_xy[i, 1]],
                    color="#FDE047",
                    linewidth=0.9,
                    alpha=0.8,
                    zorder=4,
                )

    # 3. Refined 23 landmarks colored by vertebra
    for v_name, idxs in VERTEBRA_GROUPS.items():
        pts = refined_kpts_xy[idxs]
        color = VERTEBRA_COLORS[v_name]
        ax.scatter(
            pts[:, 0],
            pts[:, 1],
            s=30,
            c=color,
            edgecolors="black",
            linewidths=0.6,
            zorder=6,
            label=v_name,
        )

    # 4. Extended C2 & C7 inferior endplate reference lines (PACS Cobb measurement lines)
    c2_a, c2_b = _extend_segment(refined_kpts_xy[0], refined_kpts_xy[1], extend_factor=2.3)
    c7_a, c7_b = _extend_segment(refined_kpts_xy[21], refined_kpts_xy[22], extend_factor=2.3)

    ax.plot([c2_a[0], c2_b[0]], [c2_a[1], c2_b[1]], color="#FF006E", linewidth=2.4, zorder=7, label="C2 Inf. Endplate")
    ax.plot([c7_a[0], c7_b[0]], [c7_a[1], c7_b[1]], color="#00F5D4", linewidth=2.4, zorder=7, label="C7 Inf. Endplate")

    # Draw dashed rays toward intersection point if it falls near the image frame
    if cobb_result.valid and cobb_result.intersection_xy is not None:
        ix, iy = cobb_result.intersection_xy
        if -0.35 * w <= ix <= 1.35 * w and -0.35 * h <= iy <= 1.35 * h:
            c2_mid = 0.5 * (refined_kpts_xy[0] + refined_kpts_xy[1])
            c7_mid = 0.5 * (refined_kpts_xy[21] + refined_kpts_xy[22])
            ax.plot([c2_mid[0], ix], [c2_mid[1], iy], color="#FF006E", linestyle=":", linewidth=1.3, alpha=0.85, zorder=5)
            ax.plot([c7_mid[0], ix], [c7_mid[1], iy], color="#00F5D4", linestyle=":", linewidth=1.3, alpha=0.85, zorder=5)
            ax.scatter([ix], [iy], s=42, c="#FFFFFF", edgecolors="#FF006E", linewidths=1.3, zorder=8)

    # 5. Clinical info overlay box
    if cobb_result.valid:
        info_lines = [
            f"C2-C7 Cobb: {cobb_result.signed_deg:+.2f} deg ({cobb_result.curvature_hint})",
            f"Acute Line Angle: {cobb_result.acute_line_deg:.2f} deg",
        ]
        if gt_cobb_deg is not None and np.isfinite(gt_cobb_deg):
            err = abs(cobb_result.signed_deg - gt_cobb_deg)
            info_lines.append(f"GT Cobb: {gt_cobb_deg:+.2f} deg | Abs Err: {err:.2f} deg")
    else:
        info_lines = ["C2-C7 Cobb: INVALID", f"Warnings: {', '.join(cobb_result.warnings)}"]

    ax.text(
        0.03,
        0.97,
        "\n".join(info_lines),
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=8.8,
        fontweight="bold",
        color="white",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#0F172A", alpha=0.82, edgecolor="#38BDF8"),
        zorder=9,
    )

    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.set_title(title or f"YOLO11-Pose–GCN Clinical Overlay: {Path(image_path).name}", fontsize=10, fontweight="bold")
    ax.axis("off")
    ax.legend(loc="lower right", fontsize=7.0, framealpha=0.78)
    plt.tight_layout()

    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return out
