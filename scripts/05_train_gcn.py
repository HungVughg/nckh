"""CLI Script 05 (Milestone M3 & Stage-1 Hybrid): Export 23-node graph diagrams and train Anatomical GCN Refiner."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.csxa_io import load_labelme_keypoints
from src.eval.landmark_metrics import compute_landmark_metrics
from src.models.anatomical_graph import plot_anatomical_graph_and_adjacency
from src.models.gcn_refiner import (
    TORCH_AVAILABLE,
    inject_realistic_pose_noise,
    predict_with_gcn_refiner,
    train_gcn_refiner,
)
from src.utils.config import get_landmark_names, load_yaml_config
from src.utils.seed import set_global_seed


def _load_gt_from_splits(splits_csv: str | Path, split: str, landmark_names: list[str]) -> Tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(splits_csv)
    sub = df[df["split"] == split].reset_index(drop=True)
    gt_list = []
    pe_list = []
    for _, row in sub.iterrows():
        parsed = load_labelme_keypoints(row["json_path"], landmark_names)
        gt_list.append(parsed.keypoints_xy)
        pe_list.append(float(row["pixel_equivalent"]) if "pixel_equivalent" in sub.columns and pd.notna(row["pixel_equivalent"]) else np.nan)
    return np.stack(gt_list, axis=0), np.asarray(pe_list, dtype=np.float64)


def _plot_gcn_history(history: list[dict], save_path: Path) -> None:
    epochs = [h["epoch"] for h in history]
    tr = [h["train_loss"] for h in history]
    va = [h["val_loss"] for h in history]
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=130)
    ax.plot(epochs, tr, label="Train Loss", linewidth=2)
    ax.plot(epochs, va, label="Val Loss", linewidth=2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Geometric Refinement Loss")
    ax.set_title("Anatomical GCN Refiner Training Curve", fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export 23-node anatomical graphs and train GCN Refiner.")
    parser.add_argument("--project-config", type=str, default=str(PROJECT_ROOT / "configs/project.yaml"))
    parser.add_argument("--gcn-config", type=str, default=str(PROJECT_ROOT / "configs/hybrid_gcn.yaml"))
    parser.add_argument("--export-graph-figs", action="store_true", help="Render 23-node graph & adjacency heatmaps")
    parser.add_argument("--graph-fig-dir", type=str, default=str(PROJECT_ROOT / "reports/m3_graph"))
    parser.add_argument("--mode", choices=["standalone", "hybrid_stage1"], default="standalone")
    parser.add_argument("--splits-csv", type=str, default=None, help="Required for --mode standalone")
    parser.add_argument("--train-npz", type=str, default=None, help="YOLO train predictions .npz for hybrid_stage1")
    parser.add_argument("--val-npz", type=str, default=None, help="YOLO val predictions .npz for hybrid_stage1")
    parser.add_argument("--topology", type=str, default=None, help="Override topology: chain|intra_vertebral|full_anatomical")
    parser.add_argument("--epochs", type=int, default=None, help="Override training epochs")
    parser.add_argument("--device", type=str, default="cpu", help="cpu or cuda")
    parser.add_argument("--output-dir", type=str, default=str(PROJECT_ROOT / "runs/gcn_refiner"))
    args = parser.parse_args()

    proj_cfg = load_yaml_config(args.project_config)
    gcn_cfg = load_yaml_config(args.gcn_config)
    seed = int(proj_cfg["project"]["seed"])
    set_global_seed(seed)
    landmark_names = get_landmark_names(args.project_config)

    if args.topology:
        gcn_cfg["graph"]["topology"] = args.topology
    if args.epochs is not None:
        gcn_cfg["training"]["stage1_freeze_yolo"]["epochs"] = args.epochs

    if args.export_graph_figs:
        for topo in ("chain", "intra_vertebral", "full_anatomical"):
            out = plot_anatomical_graph_and_adjacency(topology=topo, save_dir=args.graph_fig_dir)
            print(f"[OK] Exported {topo}: {out['graph_png'].name}, {out['adjacency_png'].name}")
        if args.splits_csv is None and args.train_npz is None:
            return

    if not TORCH_AVAILABLE:
        raise SystemExit(
            "[ERROR] PyTorch is not installed in this environment. "
            "Use `--export-graph-figs` locally, or run GCN training on Google Colab GPU."
        )

    rng = np.random.default_rng(seed)
    if args.mode == "standalone":
        if not args.splits_csv:
            raise ValueError("--splits-csv is required for --mode standalone")
        tr_gt, _ = _load_gt_from_splits(args.splits_csv, "train", landmark_names)
        va_gt, va_pe = _load_gt_from_splits(args.splits_csv, "val", landmark_names)
        # Repeat noisy realizations of training spine shapes to train standalone prototype robustly
        noise_std = float(gcn_cfg["training"]["stage1_freeze_yolo"].get("synthetic_noise_std", 0.015))
        tr_gt_aug = np.concatenate([tr_gt] * 8, axis=0)
        tr_coarse, tr_conf = inject_realistic_pose_noise(tr_gt_aug, rng, base_noise_ratio=noise_std)
        va_coarse, va_conf = inject_realistic_pose_noise(va_gt, rng, base_noise_ratio=noise_std)
        tr_gt_use = tr_gt_aug
    else:
        if not args.train_npz or not args.val_npz:
            raise ValueError("--train-npz and --val-npz are required for --mode hybrid_stage1")
        tr_b = np.load(args.train_npz, allow_pickle=True)
        va_b = np.load(args.val_npz, allow_pickle=True)
        tr_mask = tr_b["detected"].astype(bool)
        va_mask = va_b["detected"].astype(bool)
        tr_coarse, tr_conf, tr_gt_use = tr_b["pred_kpts"][tr_mask], tr_b["pred_conf"][tr_mask], tr_b["gt_kpts"][tr_mask]
        va_coarse, va_conf, va_gt = va_b["pred_kpts"][va_mask], va_b["pred_conf"][va_mask], va_b["gt_kpts"][va_mask]
        va_pe = va_b["pixel_equivalent"][va_mask]

    res = train_gcn_refiner(
        train_coarse_px=tr_coarse,
        train_gt_px=tr_gt_use,
        val_coarse_px=va_coarse,
        val_gt_px=va_gt,
        train_conf=tr_conf,
        val_conf=va_conf,
        gcn_cfg=gcn_cfg,
        save_dir=args.output_dir,
        device=args.device,
        seed=seed,
    )

    out_dir = Path(args.output_dir)
    _plot_gcn_history(res["history"], out_dir / "gcn_training_curve.png")

    # Compare before-GCN vs after-GCN validation MRE
    val_refined = predict_with_gcn_refiner(res["model"], va_coarse, va_conf, device=args.device)
    m_before = compute_landmark_metrics(va_coarse, va_gt, landmark_names, pixel_equivalent=va_pe)
    m_after = compute_landmark_metrics(val_refined, va_gt, landmark_names, pixel_equivalent=va_pe)

    print(f"[OK] GCN ({gcn_cfg['graph']['topology']}) finished! Best epoch={res['best_epoch']}, val_loss={res['best_val_loss']:.5f}")
    print(f"  - Checkpoint:  {res['best_checkpoint']}")
    print(f"  - Before GCN:  MRE = {m_before.overall['mre_px']} ± {m_before.overall['sd_px']} px")
    print(f"  - After GCN:   MRE = {m_after.overall['mre_px']} ± {m_after.overall['sd_px']} px")


if __name__ == "__main__":
    main()
