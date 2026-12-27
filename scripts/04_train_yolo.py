"""CLI Script 04 (Milestone M2 & Week 9-10): Train & evaluate YOLO11-Pose 23-keypoint models."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.eval.landmark_metrics import compute_landmark_metrics, save_landmark_eval_report
from src.models.yolo_pose import YOLO11PoseModel, merge_experiment_config, plot_yolo_training_curves
from src.utils.config import get_landmark_names, load_yaml_config
from src.utils.seed import set_global_seed
from src.utils.visualization import draw_landmarks_overlay


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate YOLO11-Pose on CSXA V3.0 (23 keypoints).")
    parser.add_argument("--project-config", type=str, default=str(PROJECT_ROOT / "configs/project.yaml"))
    parser.add_argument("--exp-config", type=str, default=str(PROJECT_ROOT / "configs/yolo_experiments.yaml"))
    parser.add_argument("--exp", type=str, default="exp02_baseline_yolo11s_img640", help="Experiment name in YAML")
    parser.add_argument("--dataset-yaml", type=str, required=True, help="Path to generated yolo_dataset.yaml")
    parser.add_argument("--splits-csv", type=str, required=True, help="Path to fixed splits.csv")
    parser.add_argument("--output-root", type=str, default=str(PROJECT_ROOT / "runs/yolo11_pose"))
    parser.add_argument("--report-dir", type=str, default=None, help="Output dir for M2 evaluation report")
    parser.add_argument("--epochs", type=int, default=None, help="Optional override for number of epochs")
    parser.add_argument("--batch", type=int, default=None, help="Optional override for batch size")
    parser.add_argument("--device", type=str, default=None, help="Device e.g. '0' for GPU or 'cpu'")
    parser.add_argument("--eval-only-weights", type=str, default=None, help="Skip training and evaluate existing .pt")
    parser.add_argument("--fallback-images-dir", type=str, default=None, help="Fallback dir for PNGs across Colab sessions")
    parser.add_argument("--fallback-labels-dir", type=str, default=None, help="Fallback dir for JSONs across Colab sessions")
    parser.add_argument("--export-splits", nargs="+", default=["val"], help="Splits to predict & export .npz for GCN")
    parser.add_argument("--num-vis", type=int, default=12, help="Number of predicted validation overlays to render")
    args = parser.parse_args()

    proj_cfg = load_yaml_config(args.project_config)
    exp_yaml = load_yaml_config(args.exp_config)
    exp_cfg = merge_experiment_config(exp_yaml, args.exp)

    if args.epochs is not None:
        exp_cfg["epochs"] = args.epochs
    if args.batch is not None:
        exp_cfg["batch"] = args.batch

    set_global_seed(int(exp_cfg.get("seed", proj_cfg["project"]["seed"])))
    landmark_names = get_landmark_names(args.project_config)

    report_dir = Path(args.report_dir) if args.report_dir else (PROJECT_ROOT / "reports" / f"m2_{args.exp}")
    report_dir.mkdir(parents=True, exist_ok=True)

    # 1. Train (or load pre-trained weights for eval-only mode)
    if args.eval_only_weights:
        best_weights = Path(args.eval_only_weights)
        results_csv = None
        print(f"[INFO] Eval-only mode using weights: {best_weights}")
    else:
        print(f"[INFO] Starting experiment: {args.exp} ({exp_cfg.get('description', '')})")
        trainer = YOLO11PoseModel(weights_path=str(exp_cfg["model"]), num_keypoints=len(landmark_names))
        train_out = trainer.train(
            dataset_yaml=args.dataset_yaml,
            exp_cfg=exp_cfg,
            project_dir=args.output_root,
            run_name=args.exp,
            device=args.device,
        )
        best_weights = Path(train_out["best_weights"])
        results_csv = train_out["results_csv"]

        # Copy best checkpoint into standardized checkpoints/ directory
        ckpt_dst = PROJECT_ROOT / "checkpoints" / f"{args.exp}_best.pt"
        ckpt_dst.parent.mkdir(parents=True, exist_ok=True)
        if best_weights.exists():
            shutil.copy2(best_weights, ckpt_dst)
            print(f"[OK] Saved reusable checkpoint: {ckpt_dst}")

        if results_csv is not None and Path(results_csv).exists():
            curve_path = plot_yolo_training_curves(results_csv, report_dir / "training_curves.png")
            print(f"[OK] Saved training loss/mAP curves: {curve_path}")

    # 2. Evaluate on requested splits and export standardized .npz bundles (for Stage-1 GCN)
    evaluator = YOLO11PoseModel(weights_path=str(best_weights), num_keypoints=len(landmark_names))
    imgsz = int(exp_cfg.get("imgsz", 640))
    eval_cfg = proj_cfg["evaluation"]

    for split_name in args.export_splits:
        split_dir = report_dir / f"eval_{split_name}"
        npz_path = split_dir / f"{args.exp}_{split_name}_preds.npz"
        bundle = evaluator.predict_split(
            splits_csv=args.splits_csv,
            landmark_names=landmark_names,
            split=split_name,
            imgsz=imgsz,
            device=args.device,
            save_npz=npz_path,
            fallback_images_dir=args.fallback_images_dir,
            fallback_labels_dir=args.fallback_labels_dir,
        )

        metrics = compute_landmark_metrics(
            pred_kpts=bundle["pred_kpts"],
            gt_kpts=bundle["gt_kpts"],
            landmark_names=landmark_names,
            stems=bundle["stems"],
            detected_mask=bundle["detected"],
            pixel_equivalent=bundle["pixel_equivalent"],
            sdr_thresholds_px=eval_cfg["sdr_thresholds_px"],
            sdr_thresholds_mm=eval_cfg["sdr_thresholds_mm"],
            pck_alphas=eval_cfg["pck_alphas"],
        )
        saved_eval = save_landmark_eval_report(metrics, split_dir, title=f"{args.exp} ({split_name})")

        # Render sample prediction overlays for qualitative inspection
        vis_dir = split_dir / "prediction_overlays"
        n_vis = min(args.num_vis, len(bundle["stems"]))
        for i in range(n_vis):
            if not bundle["detected"][i]:
                continue
            img_p = Path(str(bundle["image_paths"][i]))
            if not img_p.exists():
                continue
            err_px = float(np.nanmean(metrics.radial_errors_px[i]))
            draw_landmarks_overlay(
                image_path=img_p,
                keypoints_xy=bundle["pred_kpts"][i],
                landmark_names=landmark_names,
                bbox_xyxy=tuple(bundle["pred_bboxes"][i]),
                title=f"Pred: {bundle['stems'][i]} ({split_name}) | Mean Err = {err_px:.2f} px",
                save_path=vis_dir / f"{bundle['stems'][i]}_pred.png",
            )

        print(f"[OK] Split '{split_name}' evaluation saved to: {split_dir}")
        print(f"  - Predictions NPZ (ready for GCN): {npz_path}")
        print(f"  - Report Markdown:                 {saved_eval['report_md']}")
        print(f"  - Overall MRE (px):                {metrics.overall['mre_px']} ± {metrics.overall['sd_px']} px")
        if "mre_mm" in metrics.overall:
            print(f"  - Overall MRE (mm):                {metrics.overall['mre_mm']} ± {metrics.overall['sd_mm']} mm")


if __name__ == "__main__":
    main()
