"""CLI Script 07 (Milestone M5): Locked test-set evaluation, multi-seed Ablation Study & paper table/figure export."""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.eval.ablation import (
    FullModelEvaluation,
    aggregate_multi_seed_metrics,
    build_ablation_comparison_table,
    categorize_best_and_failure_cases,
    evaluate_prediction_bundle,
    export_paper_tables,
    plot_ablation_comparison,
)
from src.eval.angle_metrics import plot_correlation_and_bland_altman
from src.eval.benchmark import benchmark_gcn_latency, estimate_gcn_complexity, export_efficiency_table
from src.eval.landmark_metrics import save_landmark_eval_report
from src.geometry.cobb_angle import compute_batch_c2_c7_cobb
from src.models.gcn_refiner import (
    TORCH_AVAILABLE,
    augment_train_with_leakfree_noise,
    predict_with_gcn_refiner,
    train_gcn_refiner,
)
from src.utils.config import get_landmark_names, load_yaml_config
from src.utils.seed import set_global_seed


def _save_detailed_model_outputs(
    ev: FullModelEvaluation,
    pred_kpts: np.ndarray,
    gt_kpts: np.ndarray,
    detected: np.ndarray,
    out_dir: Path,
) -> None:
    model_slug = ev.model_name.lower().replace(" ", "_").replace("+", "plus").replace("(", "").replace(")", "").replace(",", "").replace("/", "_")
    sub = out_dir / "per_model" / model_slug
    sub.mkdir(parents=True, exist_ok=True)

    save_landmark_eval_report(ev.landmark_eval, sub, title=ev.model_name)
    ev.angle_eval.per_curvature_df.to_csv(sub / "cobb_by_curvature.csv", index=False, encoding="utf-8-sig")
    ev.angle_eval.per_sample_df.to_csv(sub / "cobb_per_sample.csv", index=False, encoding="utf-8-sig")
    (sub / "cobb_overall.json").write_text(json.dumps(ev.angle_eval.overall, indent=2, ensure_ascii=False), encoding="utf-8")

    # Correlation + Bland-Altman figure
    p_cobb, _, p_ok = compute_batch_c2_c7_cobb(pred_kpts)
    g_cobb, _, _ = compute_batch_c2_c7_cobb(gt_kpts)
    p_cobb = np.where(detected & p_ok, p_cobb, np.nan)
    plot_correlation_and_bland_altman(p_cobb, g_cobb, sub / "cobb_correlation_bland_altman.png", model_name=ev.model_name)

    # Best & Failure Case analysis (Week 21)
    cases = categorize_best_and_failure_cases(ev, top_k=10)
    cases["best_cases"].to_csv(sub / "top10_best_cases.csv", index=False, encoding="utf-8-sig")
    cases["failure_cases"].to_csv(sub / "top10_failure_cases.csv", index=False, encoding="utf-8-sig")


def main() -> None:
    parser = argparse.ArgumentParser(description="Locked test-set evaluation and Ablation Study (Milestone M5).")
    parser.add_argument("--project-config", type=str, default=str(PROJECT_ROOT / "configs/project.yaml"))
    parser.add_argument("--gcn-config", type=str, default=str(PROJECT_ROOT / "configs/hybrid_gcn.yaml"))
    parser.add_argument("--mode", choices=["compare_npz", "full_ablation"], default="compare_npz")
    # For --mode compare_npz:
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="List of Name=path/to/preds.npz entries evaluated on the SAME locked test set",
    )
    # For --mode full_ablation:
    parser.add_argument("--train-npz", type=str, default=None, help="YOLO train (or OOF) .npz (for full_ablation)")
    parser.add_argument("--val-npz", type=str, default=None, help="YOLO clean val .npz (for full_ablation)")
    parser.add_argument("--test-npz", type=str, default=None, help="LOCKED YOLO test .npz (for full_ablation)")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2025], help="Multi-seed list for M5")
    parser.add_argument("--epochs", type=int, default=None, help="Optional epoch override for ablation runs")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--output-dir", type=str, default=str(PROJECT_ROOT / "reports/m5_ablation"))
    args = parser.parse_args()

    landmark_names = get_landmark_names(args.project_config)
    gcn_base_cfg = load_yaml_config(args.gcn_config)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    evaluations: List[FullModelEvaluation] = []
    baseline_name = None
    efficiency_records: List[dict] = []

    if args.mode == "compare_npz":
        if not args.models:
            raise ValueError("Provide --models Name1=file1.npz Name2=file2.npz for --mode compare_npz")

        for idx, spec in enumerate(args.models):
            if "=" not in spec:
                raise ValueError(f"Expected 'ModelName=path.npz', got '{spec}'")
            m_name, npz_path = spec.split("=", 1)
            b = np.load(npz_path, allow_pickle=True)
            pred_kpts = b["refined_kpts"] if "refined_kpts" in b.files else b["pred_kpts"]
            gt_kpts = b["gt_kpts"]
            detected = b["detected"].astype(bool) if "detected" in b.files else np.all(np.isfinite(pred_kpts), axis=(1, 2))
            stems = b["stems"] if "stems" in b.files else None
            curvs = b["curvatures"] if "curvatures" in b.files else None
            pe = b["pixel_equivalent"] if "pixel_equivalent" in b.files else None

            ev = evaluate_prediction_bundle(
                model_name=m_name,
                pred_kpts=pred_kpts,
                gt_kpts=gt_kpts,
                landmark_names=landmark_names,
                stems=stems,
                curvatures=curvs,
                pixel_equivalent=pe,
                detected_mask=detected,
            )
            if idx == 0:
                baseline_name = m_name
            evaluations.append(ev)
            _save_detailed_model_outputs(ev, pred_kpts, gt_kpts, detected, out_dir)

        # Always export analytical complexity record for GCN
        gcn_comp = estimate_gcn_complexity(
            hidden_dim=int(gcn_base_cfg["gcn"]["hidden_dim"]),
            num_layers=int(gcn_base_cfg["gcn"]["num_layers"]),
        )
        efficiency_records.append(
            {
                "Component": "AnatomicalGCNRefiner (Analytical)",
                "Device": "N/A",
                "Params (M)": gcn_comp["params_M"],
                "Size FP32 (MB)": gcn_comp["approx_fp32_size_MB"],
                "MFLOPs": gcn_comp["mflops"],
            }
        )

    else:
        if not TORCH_AVAILABLE:
            raise SystemExit("[ERROR] PyTorch is required for --mode full_ablation. Run on Google Colab GPU.")
        if not (args.train_npz and args.val_npz and args.test_npz):
            raise ValueError("--train-npz, --val-npz, and --test-npz are all required for --mode full_ablation")

        tr_b = np.load(args.train_npz, allow_pickle=True)
        va_b = np.load(args.val_npz, allow_pickle=True)
        te_b = np.load(args.test_npz, allow_pickle=True)

        tr_m, va_m, te_m = tr_b["detected"].astype(bool), va_b["detected"].astype(bool), te_b["detected"].astype(bool)
        tr_c, tr_cf, tr_gt = tr_b["pred_kpts"][tr_m], tr_b["pred_conf"][tr_m], tr_b["gt_kpts"][tr_m]
        va_c, va_cf, va_gt = va_b["pred_kpts"][va_m], va_b["pred_conf"][va_m], va_b["gt_kpts"][va_m]
        te_c, te_cf, te_gt = te_b["pred_kpts"], te_b["pred_conf"], te_b["gt_kpts"]
        te_stems = te_b["stems"]
        te_curvs = te_b["curvatures"] if "curvatures" in te_b.files else None
        te_pe = te_b["pixel_equivalent"] if "pixel_equivalent" in te_b.files else None

        # 1. Baseline: YOLO11-Pose Only on locked test set
        baseline_name = "YOLO11-Pose (Only)"
        ev_yolo = evaluate_prediction_bundle(
            model_name=baseline_name,
            pred_kpts=te_c,
            gt_kpts=te_gt,
            landmark_names=landmark_names,
            stems=te_stems,
            curvatures=te_curvs,
            pixel_equivalent=te_pe,
            detected_mask=te_m,
        )
        evaluations.append(ev_yolo)
        _save_detailed_model_outputs(ev_yolo, te_c, te_gt, te_m, out_dir)

        # 2. Controlled Ablation Variants (evaluated across multiple seeds on the SAME locked test set)
        ablation_specs = [
            ("YOLO+GCN (chain)", {"topology": "chain", "use_conf": True, "geo_loss": True, "cal_noise": True}),
            ("YOLO+GCN (intra_vertebral)", {"topology": "intra_vertebral", "use_conf": True, "geo_loss": True, "cal_noise": True}),
            ("YOLO+GCN (no_confidence)", {"topology": "full_anatomical", "use_conf": False, "geo_loss": True, "cal_noise": True}),
            ("YOLO+GCN (no_geo_loss)", {"topology": "full_anatomical", "use_conf": True, "geo_loss": False, "cal_noise": True}),
            ("YOLO+GCN (no_leakfree_noise)", {"topology": "full_anatomical", "use_conf": True, "geo_loss": True, "cal_noise": False}),
            ("YOLO+GCN (Full Proposed)", {"topology": "full_anatomical", "use_conf": True, "geo_loss": True, "cal_noise": True}),
        ]

        multi_seed_summary: Dict[str, dict] = {}
        for var_name, spec in ablation_specs:
            seed_preds = []
            seed_metrics = []
            last_model = None
            for seed in args.seeds:
                set_global_seed(seed)
                cfg = copy.deepcopy(gcn_base_cfg)
                cfg["graph"]["topology"] = spec["topology"]
                cfg["gcn"]["use_confidence"] = spec["use_conf"]
                if not spec["geo_loss"]:
                    cfg["loss"]["bone_length_weight"] = 0.0
                    cfg["loss"]["cobb_angle_weight"] = 0.0
                if args.epochs is not None:
                    cfg["training"]["stage1_freeze_yolo"]["epochs"] = args.epochs

                rng = np.random.default_rng(seed)
                if spec["cal_noise"]:
                    # Strictly zero-val-leakage: uses ONLY train split statistics + anatomical C7 prior
                    tr_in, tr_y, tr_w = augment_train_with_leakfree_noise(tr_c, tr_gt, tr_cf, rng, extra_copies=3)
                else:
                    tr_in, tr_y, tr_w = tr_c, tr_gt, tr_cf

                run_dir = out_dir / "ablation_runs" / f"{var_name.replace(' ', '_')}_s{seed}"
                res = train_gcn_refiner(
                    train_coarse_px=tr_in,
                    train_gt_px=tr_y,
                    val_coarse_px=va_c,
                    val_gt_px=va_gt,
                    train_conf=tr_w,
                    val_conf=va_cf,
                    gcn_cfg=cfg,
                    save_dir=run_dir,
                    device=args.device,
                    seed=seed,
                )
                last_model = res["model"]

                te_ref = te_c.copy()
                if np.any(te_m):
                    te_ref[te_m] = predict_with_gcn_refiner(res["model"], te_c[te_m], te_cf[te_m], device=args.device)
                seed_preds.append(te_ref)

                ev_s = evaluate_prediction_bundle(
                    model_name=f"{var_name}_s{seed}",
                    pred_kpts=te_ref,
                    gt_kpts=te_gt,
                    landmark_names=landmark_names,
                    stems=te_stems,
                    curvatures=te_curvs,
                    pixel_equivalent=te_pe,
                    detected_mask=te_m,
                )
                seed_metrics.append(
                    {
                        "mre_px": ev_s.landmark_eval.overall["mre_px"],
                        "mre_mm": ev_s.landmark_eval.overall.get("mre_mm", np.nan),
                        "sdr_2mm_pct": ev_s.landmark_eval.overall.get("sdr_2mm_pct", np.nan),
                        "cobb_mae_deg": ev_s.angle_eval.overall["mae_deg"],
                        "cobb_rmse_deg": ev_s.angle_eval.overall["rmse_deg"],
                        "icc_2_1": ev_s.angle_eval.overall["icc_2_1"],
                    }
                )

            if var_name == "YOLO+GCN (Full Proposed)" and last_model is not None:
                efficiency_records.append(benchmark_gcn_latency(last_model, device=args.device))
                if str(args.device) != "cpu":
                    efficiency_records.append(benchmark_gcn_latency(last_model, device="cpu"))

            multi_seed_summary[var_name] = aggregate_multi_seed_metrics(seed_metrics)
            mean_pred = np.mean(np.stack(seed_preds, axis=0), axis=0)
            ev_var = evaluate_prediction_bundle(
                model_name=var_name,
                pred_kpts=mean_pred,
                gt_kpts=te_gt,
                landmark_names=landmark_names,
                stems=te_stems,
                curvatures=te_curvs,
                pixel_equivalent=te_pe,
                detected_mask=te_m,
            )
            evaluations.append(ev_var)
            _save_detailed_model_outputs(ev_var, mean_pred, te_gt, te_m, out_dir)

        (out_dir / "multi_seed_summary.json").write_text(
            json.dumps(multi_seed_summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    # Export unified comparison/ablation tables (CSV, Markdown, LaTeX) + bar comparison figure + efficiency table
    comp_df = build_ablation_comparison_table(evaluations, baseline_name=baseline_name)
    exported = export_paper_tables(comp_df, out_dir, prefix="ablation_results")
    bar_fig = plot_ablation_comparison(comp_df, out_dir / "ablation_comparison.png")
    if efficiency_records:
        export_efficiency_table(efficiency_records, out_dir)

    print(f"[OK] Milestone M5 Evaluation & Ablation completed -> {out_dir}")
    print(f"  - CSV Table:      {exported['csv']}")
    print(f"  - Markdown Table: {exported['markdown']}")
    print(f"  - LaTeX Table:    {exported['latex']}")
    print(f"  - Bar Comparison: {bar_fig}")
    print("\n" + exported["markdown"].read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
