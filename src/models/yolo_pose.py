"""YOLO11-Pose 23-keypoint training, inference, and training-curve plotting wrapper (Milestone M2)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.csxa_io import get_image_size, load_labelme_keypoints


@dataclass
class PosePrediction:
    """Standardized 23-keypoint prediction returned by YOLO11-Pose for one cervical X-ray."""

    image_path: str
    image_size: Tuple[int, int]  # (width, height)
    detected: bool
    bbox_xyxy: np.ndarray  # shape (4,)
    bbox_conf: float
    keypoints_xy: np.ndarray  # shape (23, 2), float64
    keypoint_conf: np.ndarray  # shape (23,), float64


def merge_experiment_config(experiments_yaml_cfg: Dict[str, Any], exp_name: str) -> Dict[str, Any]:
    """Merge default YOLO11-Pose hyperparameters with a named experiment override."""
    defaults = dict(experiments_yaml_cfg.get("defaults", {}))
    exps = experiments_yaml_cfg.get("experiments", {})
    if exp_name not in exps:
        available = ", ".join(sorted(exps.keys()))
        raise KeyError(f"Experiment '{exp_name}' not found. Available: {available}")
    merged = {**defaults, **exps[exp_name]}
    merged["exp_name"] = exp_name
    return merged


class YOLO11PoseModel:
    """Thin, clean research wrapper around Ultralytics YOLO11-Pose for 23 cervical landmarks."""

    def __init__(self, weights_path: str = "yolo11s-pose.pt", num_keypoints: int = 23) -> None:
        self.weights_path = str(weights_path)
        self.num_keypoints = int(num_keypoints)
        self._model = None

    def _ensure_loaded(self) -> Any:
        if self._model is None:
            try:
                from ultralytics import YOLO
            except ImportError as exc:
                raise ImportError(
                    "Ultralytics is not installed in this environment. "
                    "Install via `pip install ultralytics` or run on Google Colab GPU."
                ) from exc
            self._model = YOLO(self.weights_path)
        return self._model

    def train(
        self,
        dataset_yaml: str | Path,
        exp_cfg: Dict[str, Any],
        project_dir: str | Path = "runs/yolo11_pose",
        run_name: Optional[str] = None,
        device: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Train YOLO11-Pose using controlled research hyperparameters from yolo_experiments.yaml."""
        model = self._ensure_loaded()
        name = run_name or str(exp_cfg.get("exp_name", "yolo11_pose_run"))

        train_kwargs: Dict[str, Any] = {
            "data": str(Path(dataset_yaml).resolve()),
            "project": str(Path(project_dir).resolve()),
            "name": name,
            "exist_ok": True,
            "seed": int(exp_cfg.get("seed", 42)),
            "deterministic": True,
            "epochs": int(exp_cfg.get("epochs", 100)),
            "patience": int(exp_cfg.get("patience", 25)),
            "imgsz": int(exp_cfg.get("imgsz", 640)),
            "batch": int(exp_cfg.get("batch", 16)),
            "workers": int(exp_cfg.get("workers", 2)),
            "optimizer": str(exp_cfg.get("optimizer", "AdamW")),
            "lr0": float(exp_cfg.get("lr0", 1e-3)),
            "lrf": float(exp_cfg.get("lrf", 0.01)),
            "weight_decay": float(exp_cfg.get("weight_decay", 5e-4)),
            "cos_lr": bool(exp_cfg.get("cos_lr", True)),
            "warmup_epochs": float(exp_cfg.get("warmup_epochs", 3.0)),
            "degrees": float(exp_cfg.get("degrees", 10.0)),
            "translate": float(exp_cfg.get("translate", 0.08)),
            "scale": float(exp_cfg.get("scale", 0.20)),
            "shear": float(exp_cfg.get("shear", 2.0)),
            "fliplr": float(exp_cfg.get("fliplr", 0.0)),
            "flipud": float(exp_cfg.get("flipud", 0.0)),
            "hsv_h": float(exp_cfg.get("hsv_h", 0.0)),
            "hsv_s": float(exp_cfg.get("hsv_s", 0.0)),
            "hsv_v": float(exp_cfg.get("hsv_v", 0.25)),
            "mosaic": float(exp_cfg.get("mosaic", 0.3)),
            "close_mosaic": int(exp_cfg.get("close_mosaic", 15)),
            "box": float(exp_cfg.get("box", 7.5)),
            "pose": float(exp_cfg.get("pose", 12.0)),
            "kobj": float(exp_cfg.get("kobj", 1.5)),
            "cls": float(exp_cfg.get("cls", 0.5)),
            "plots": True,
            "save": True,
        }

        freeze_layers = int(exp_cfg.get("freeze", 0))
        if freeze_layers > 0:
            train_kwargs["freeze"] = freeze_layers
        if device is not None:
            train_kwargs["device"] = device

        results = model.train(**train_kwargs)
        save_dir = Path(getattr(results, "save_dir", Path(project_dir) / name))
        best_weights = save_dir / "weights" / "best.pt"
        last_weights = save_dir / "weights" / "last.pt"
        results_csv = save_dir / "results.csv"

        return {
            "save_dir": save_dir,
            "best_weights": best_weights if best_weights.exists() else last_weights,
            "results_csv": results_csv if results_csv.exists() else None,
        }

    def predict_image(
        self,
        image_path: str | Path,
        imgsz: int = 640,
        conf: float = 0.10,
        device: Optional[str] = None,
    ) -> PosePrediction:
        """Predict 23 keypoints on a single cervical spine radiograph, selecting top-confidence spine box."""
        model = self._ensure_loaded()
        img_path = Path(image_path)
        img_w, img_h = get_image_size(img_path)

        kwargs: Dict[str, Any] = {"imgsz": imgsz, "conf": conf, "verbose": False}
        if device is not None:
            kwargs["device"] = device

        res_list = model.predict(source=str(img_path), **kwargs)
        res = res_list[0]

        if res.boxes is None or len(res.boxes) == 0 or res.keypoints is None:
            return PosePrediction(
                image_path=str(img_path),
                image_size=(img_w, img_h),
                detected=False,
                bbox_xyxy=np.full((4,), np.nan, dtype=np.float64),
                bbox_conf=0.0,
                keypoints_xy=np.full((self.num_keypoints, 2), np.nan, dtype=np.float64),
                keypoint_conf=np.zeros((self.num_keypoints,), dtype=np.float64),
            )

        confs = res.boxes.conf.cpu().numpy()
        best_idx = int(np.argmax(confs))
        bbox = res.boxes.xyxy[best_idx].cpu().numpy().astype(np.float64)
        kpts_xy = res.keypoints.xy[best_idx].cpu().numpy().astype(np.float64)
        if res.keypoints.conf is not None:
            kpts_conf = res.keypoints.conf[best_idx].cpu().numpy().astype(np.float64)
        else:
            kpts_conf = np.ones((kpts_xy.shape[0],), dtype=np.float64)

        return PosePrediction(
            image_path=str(img_path),
            image_size=(img_w, img_h),
            detected=True,
            bbox_xyxy=bbox,
            bbox_conf=float(confs[best_idx]),
            keypoints_xy=kpts_xy,
            keypoint_conf=kpts_conf,
        )

    def predict_split(
        self,
        splits_csv: str | Path,
        landmark_names: List[str],
        split: str = "val",
        imgsz: int = 640,
        conf: float = 0.05,
        device: Optional[str] = None,
        save_npz: Optional[str | Path] = None,
        fallback_images_dir: Optional[str | Path] = None,
        fallback_labels_dir: Optional[str | Path] = None,
    ) -> Dict[str, np.ndarray]:
        """Run inference across a fixed split (train/val/test) and optionally save standardized .npz bundle.

        The exported .npz bundle directly feeds both Milestone M2 evaluation and Stage-1 GCN training!
        """
        df = pd.read_csv(splits_csv, dtype={"stem": str})
        sub_df = df[df["split"] == split].reset_index(drop=True)
        if sub_df.empty:
            raise ValueError(f"No samples found for split='{split}' in {splits_csv}")

        n = len(sub_df)
        k = len(landmark_names)
        pred_kpts = np.full((n, k, 2), np.nan, dtype=np.float64)
        pred_conf = np.zeros((n, k), dtype=np.float64)
        pred_bboxes = np.full((n, 4), np.nan, dtype=np.float64)
        gt_kpts = np.full((n, k, 2), np.nan, dtype=np.float64)
        img_sizes = np.zeros((n, 2), dtype=np.int64)
        detected = np.zeros((n,), dtype=bool)
        pixel_eq = np.full((n,), np.nan, dtype=np.float64)

        stems = sub_df["stem"].astype(str).to_numpy()
        curvatures = (
            sub_df["curvature"].fillna("Unknown").astype(str).to_numpy()
            if "curvature" in sub_df.columns
            else np.array(["Unknown"] * n)
        )
        raw_img_col = (
            sub_df["yolo_image_path"].astype(str).to_numpy()
            if "yolo_image_path" in sub_df.columns
            else sub_df["image_path"].astype(str).to_numpy()
        )
        resolved_image_paths: List[str] = []

        fb_img_dir = Path(fallback_images_dir) if fallback_images_dir else None
        fb_lbl_dir = Path(fallback_labels_dir) if fallback_labels_dir else None

        for i, row in sub_df.iterrows():
            stem = str(stems[i])
            img_p = Path(str(raw_img_col[i]))
            if not img_p.exists():
                img_p = Path(str(row["image_path"]))
            if not img_p.exists() and fb_img_dir is not None:
                cand = fb_img_dir / f"{stem}.png"
                if cand.exists():
                    img_p = cand
            if not img_p.exists():
                raise FileNotFoundError(
                    f"Image not found for stem='{stem}'. Checked: {raw_img_col[i]}, {row['image_path']}"
                    + (f", {fb_img_dir / (stem + '.png')}" if fb_img_dir else "")
                )

            json_p = Path(str(row["json_path"]))
            if not json_p.exists() and fb_lbl_dir is not None:
                cand_j = fb_lbl_dir / f"{stem}.json"
                if cand_j.exists():
                    json_p = cand_j
            if not json_p.exists():
                raise FileNotFoundError(
                    f"Label JSON not found for stem='{stem}'. Checked: {row['json_path']}"
                    + (f", {fb_lbl_dir / (stem + '.json')}" if fb_lbl_dir else "")
                )

            resolved_image_paths.append(str(img_p))
            parsed = load_labelme_keypoints(json_p, landmark_names)
            gt_kpts[i] = parsed.keypoints_xy
            if "pixel_equivalent" in sub_df.columns and pd.notna(row["pixel_equivalent"]):
                pixel_eq[i] = float(row["pixel_equivalent"])

            pred = self.predict_image(img_p, imgsz=imgsz, conf=conf, device=device)
            img_sizes[i] = pred.image_size
            detected[i] = pred.detected
            if pred.detected:
                pred_kpts[i] = pred.keypoints_xy
                pred_conf[i] = pred.keypoint_conf
                pred_bboxes[i] = pred.bbox_xyxy

        bundle: Dict[str, np.ndarray] = {
            "stems": stems,
            "curvatures": curvatures,
            "image_paths": np.asarray(resolved_image_paths, dtype=object),
            "img_sizes": img_sizes,
            "detected": detected,
            "pred_kpts": pred_kpts,
            "pred_conf": pred_conf,
            "pred_bboxes": pred_bboxes,
            "gt_kpts": gt_kpts,
            "pixel_equivalent": pixel_eq,
        }
        if save_npz is not None:
            out_path = Path(save_npz)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out_path, **bundle)
        return bundle


def plot_yolo_training_curves(results_csv_path: str | Path, save_path: str | Path) -> Path:
    """Plot clean research-grade train/val loss and pose mAP curves from Ultralytics results.csv."""
    df = pd.read_csv(results_csv_path)
    df.columns = [c.strip() for c in df.columns]
    epochs = df["epoch"] if "epoch" in df.columns else np.arange(1, len(df) + 1)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=130)

    # Panel 1: Pose Loss (train vs val)
    if "train/pose_loss" in df.columns:
        axes[0].plot(epochs, df["train/pose_loss"], label="Train Pose Loss", color="#1F77B4", linewidth=2)
    if "val/pose_loss" in df.columns:
        axes[0].plot(epochs, df["val/pose_loss"], label="Val Pose Loss", color="#D62728", linewidth=2)
    axes[0].set_title("Keypoint Pose Loss", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend()

    # Panel 2: Box Loss (train vs val)
    if "train/box_loss" in df.columns:
        axes[1].plot(epochs, df["train/box_loss"], label="Train Box Loss", color="#2CA02C", linewidth=2)
    if "val/box_loss" in df.columns:
        axes[1].plot(epochs, df["val/box_loss"], label="Val Box Loss", color="#FF7F0E", linewidth=2)
    axes[1].set_title("Bounding Box Loss", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend()

    # Panel 3: Pose mAP50 and mAP50-95
    if "metrics/mAP50(P)" in df.columns:
        axes[2].plot(epochs, df["metrics/mAP50(P)"], label="Pose mAP@50", color="#9467BD", linewidth=2)
    if "metrics/mAP50-95(P)" in df.columns:
        axes[2].plot(epochs, df["metrics/mAP50-95(P)"], label="Pose mAP@50-95", color="#17BECF", linewidth=2)
    axes[2].set_title("Validation Pose mAP", fontweight="bold")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("mAP")
    axes[2].set_ylim(0.0, 1.05)
    axes[2].grid(True, linestyle="--", alpha=0.4)
    axes[2].legend()

    plt.suptitle("YOLO11-Pose Training & Validation Curves (CSXA V3.0 - 23 Keypoints)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out
