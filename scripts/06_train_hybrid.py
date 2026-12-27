"""CLI Script 06 (Milestone M4): Train Hybrid YOLO11-Pose–GCN with calibrated anti-leakage noise & compare vs YOLO."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.eval.landmark_metrics import compute_landmark_metrics
from src.geometry.cobb_angle import compute_batch_c2_c7_cobb, compute_c2_c7_cobb
from src.models.gcn_refiner import (
    TORCH_AVAILABLE,
    augment_train_with_leakfree_noise,
    predict_with_gcn_refiner,
    train_gcn_refiner,
)
from src.models.hybrid_pipeline import draw_hybrid_clinical_overlay
from src.utils.config import get_landmark_names, load_yaml_config
from src.utils.seed import set_global_seed


def _cobb_summary(pred_kpts: np.ndarray, gt_kpts: np.ndarray) -> dict:
    p_ang, _, p_ok = compute_batch_c2_c7_cobb(pred_kpts)
    g_ang, _, g_ok = compute_batch_c2_c7_cobb(gt_kpts)
    mask = p_ok & g_ok
    if not np.any(mask):
        return {"valid_count": 0, "mae_deg": None, "rmse_deg": None, "bias_deg": None}
    diff = p_ang[mask] - g_ang[mask]
    abs_err = np.abs(diff)
    return {
        "valid_count": int(np.sum(mask)),
        "mae_deg": round(float(np.mean(abs_err)), 4),
        "rmse_deg": round(float(np.sqrt(np.mean(diff**2))), 4),
        "bias_deg": round(float(np.mean(diff)), 4),
        "within_3deg_pct": round(100.0 * float(np.mean(abs_err <= 3.0)), 2),
        "within_5deg_pct": round(100.0 * float(np.mean(abs_err <= 5.0)), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage-1 Hybrid YOLO11-Pose–GCN training & validation comparison.")
    parser.add_argument("--project-config", type=str, default=str(PROJECT_ROOT / "configs/project.yaml"))
    parser.add_argument("--gcn-config", type=str, default=str(PROJECT_ROOT / "configs/hybrid_gcn.yaml"))
    parser.add_argument("--train-npz", type=str, required=True, help="YOLO11-Pose predictions on train (or OOF) split (.npz)")
    parser.add_argument("--val-npz", type=str, required=True, help="YOLO11-Pose predictions on clean val split (.npz)")
    parser.add_argument("--topology", type=str, default=None, help="Override graph topology")
    parser.add_argument("--no-confidence", action="store_true", help="Ablation: disable YOLO confidence input")
    parser.add_argument("--no-calibrated-noise", action="store_true", help="Disable leak-free train noise augmentation")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--run-name", type=str, default="hybrid_v1_full_anatomical")
    parser.add_argument("--output-dir", type=str, default=str(PROJECT_ROOT / "reports/m4_hybrid_v1"))
    parser.add_argument("--num-vis", type=int, default=10, help="Number of clinical PACS overlays to render")
    args = parser.parse_args()

    if not TORCH_AVAILABLE:
        raise SystemExit("[ERROR] PyTorch is required for scripts/06_train_hybrid.py. Run on Google Colab GPU.")

    proj_cfg = load_yaml_config(args.project_config)
    gcn_cfg = load_yaml_config(args.gcn_config)
    seed = int(proj_cfg["project"]["seed"])
    set_global_seed(seed)
    landmark_names = get_landmark_names(args.project_config)

    if args.topology:
        gcn_cfg["graph"]["topology"] = args.topology
    if args.no_confidence:
        gcn_cfg["gcn"]["use_confidence"] = False
    if args.epochs is not None:
        gcn_cfg["training"]["stage1_freeze_yolo"]["epochs"] = args.epochs

    tr_b = np.load(args.train_npz, allow_pickle=True)
    va_b = np.load(args.val_npz, allow_pickle=True)

    tr_mask = tr_b["detected"].astype(bool)
    va_mask = va_b["detected"].astype(bool)

    tr_coarse, tr_conf, tr_gt = tr_b["pred_kpts"][tr_mask], tr_b["pred_conf"][tr_mask], tr_b["gt_kpts"][tr_mask]
    va_coarse, va_conf, va_gt = va_b["pred_kpts"][va_mask], va_b["pred_conf"][va_mask], va_b["gt_kpts"][va_mask]
    va_pe = va_b["pixel_equivalent"][va_mask]

    rng = np.random.default_rng(seed)
    if not args.no_calibrated_noise:
        # Strictly zero-val-leakage: noise std estimated ONLY from train split + anatomical C7 prior
        tr_coarse_use, tr_gt_use, tr_conf_use = augment_train_with_leakfree_noise(
            tr_coarse, tr_gt, tr_conf, rng, extra_copies=3
        )
    else:
        tr_coarse_use, tr_gt_use, tr_conf_use = tr_coarse, tr_gt, tr_conf

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_res = train_gcn_refiner(
        train_coarse_px=tr_coarse_use,
        train_gt_px=tr_gt_use,
        val_coarse_px=va_coarse,
        val_gt_px=va_gt,
        train_conf=tr_conf_use,
        val_conf=va_conf,
        gcn_cfg=gcn_cfg,
        save_dir=out_dir / "gcn_run",
        device=args.device,
        seed=seed,
    )

    # Save reusable hybrid GCN checkpoint
    ckpt_dst = PROJECT_ROOT / "checkpoints" / f"{args.run_name}_gcn_best.pt"
    ckpt_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(train_res["best_checkpoint"], ckpt_dst)

    # Evaluate YOLO-only vs Hybrid YOLO+GCN on validation set
    va_refined = predict_with_gcn_refiner(train_res["model"], va_coarse, va_conf, device=args.device)
    lm_yolo = compute_landmark_metrics(va_coarse, va_gt, landmark_names, pixel_equivalent=va_pe)
    lm_hyb = compute_landmark_metrics(va_refined, va_gt, landmark_names, pixel_equivalent=va_pe)
    cobb_yolo = _cobb_summary(va_coarse, va_gt)
    cobb_hyb = _cobb_summary(va_refined, va_gt)

    comparison = {
        "run_name": args.run_name,
        "topology": gcn_cfg["graph"]["topology"],
        "use_confidence": gcn_cfg["gcn"]["use_confidence"],
        "calibrated_noise": not args.no_calibrated_noise,
        "best_epoch": train_res["best_epoch"],
        "checkpoint": str(ckpt_dst),
        "yolo_only": {"landmarks": lm_yolo.overall, "cobb_c2_c7": cobb_yolo},
        "yolo_plus_gcn": {"landmarks": lm_hyb.overall, "cobb_c2_c7": cobb_hyb},
    }
    (out_dir / "hybrid_comparison.json").write_text(json.dumps(comparison, indent=2, ensure_ascii=False), encoding="utf-8")

    # Export refined .npz bundle for Month 5 comprehensive statistical analysis
    np.savez_compressed(
        out_dir / f"{args.run_name}_val_refined.npz",
        stems=va_b["stems"][va_mask],
        curvatures=va_b["curvatures"][va_mask],
        image_paths=va_b["image_paths"][va_mask],
        yolo_kpts=va_coarse,
        refined_kpts=va_refined,
        pred_conf=va_conf,
        gt_kpts=va_gt,
        pixel_equivalent=va_pe,
    )

    # Markdown report comparing YOLO vs Hybrid
    md = [
        f"# Báo cáo So sánh Mô hình Lai: {args.run_name} (Milestone M4)",
        "",
        f"- Đồ thị giải phẫu: `{gcn_cfg['graph']['topology']}` | Confidence: `{gcn_cfg['gcn']['use_confidence']}` | Calibrated Noise: `{not args.no_calibrated_noise}`",
        f"- Checkpoint GCN: `{ckpt_dst}` (Best epoch: {train_res['best_epoch']})",
        "",
        "| Mô hình | MRE (px) | MRE (mm) | SDR ≤2mm (%) | Cobb C2–C7 MAE (°) | Cobb C2–C7 RMSE (°) |",
        "|---|---:|---:|---:|---:|---:|",
        f"| YOLO11-Pose (Only) | {lm_yolo.overall['mre_px']} | {lm_yolo.overall.get('mre_mm', 'N/A')} | {lm_yolo.overall.get('sdr_2mm_pct', 'N/A')} | {cobb_yolo['mae_deg']} | {cobb_yolo['rmse_deg']} |",
        f"| **YOLO11-Pose + GCN** | **{lm_hyb.overall['mre_px']}** | **{lm_hyb.overall.get('mre_mm', 'N/A')}** | **{lm_hyb.overall.get('sdr_2mm_pct', 'N/A')}** | **{cobb_hyb['mae_deg']}** | **{cobb_hyb['rmse_deg']}** |",
    ]
    (out_dir / "hybrid_v1_comparison.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # Render clinical PACS overlays comparing YOLO raw vs GCN refined
    vis_dir = out_dir / "clinical_overlays"
    img_paths = va_b["image_paths"][va_mask]
    stems = va_b["stems"][va_mask]
    n_vis = min(args.num_vis, len(stems))
    for i in range(n_vis):
        img_p = Path(str(img_paths[i]))
        if not img_p.exists():
            continue
        c_pred = compute_c2_c7_cobb(va_refined[i])
        c_gt = compute_c2_c7_cobb(va_gt[i])
        draw_hybrid_clinical_overlay(
            image_path=img_p,
            refined_kpts_xy=va_refined[i],
            raw_kpts_xy=va_coarse[i],
            cobb_result=c_pred,
            gt_cobb_deg=c_gt.signed_deg if c_gt.valid else None,
            topology=str(gcn_cfg["graph"]["topology"]),
            save_path=vis_dir / f"{stems[i]}_hybrid_clinical.png",
        )

    print(f"[OK] Hybrid training & comparison saved to: {out_dir}")
    print(f"  - YOLO11-Pose Only: MRE={lm_yolo.overall['mre_px']} px | Cobb MAE={cobb_yolo['mae_deg']} deg")
    print(f"  - YOLO11-Pose+GCN:  MRE={lm_hyb.overall['mre_px']} px | Cobb MAE={cobb_hyb['mae_deg']} deg")


if __name__ == "__main__":
    main()
