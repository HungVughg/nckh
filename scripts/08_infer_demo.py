"""CLI Script 08 (Milestone M4): One-command end-to-end inference (X-ray -> 23 points -> GCN -> Cobb C2-C7 -> Overlay)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.csxa_io import get_image_size, load_labelme_keypoints
from src.geometry.cobb_angle import compute_c2_c7_cobb
from src.models.hybrid_pipeline import HybridYOLO11PoseGCN, draw_hybrid_clinical_overlay
from src.utils.config import get_landmark_names


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run end-to-end YOLO11-Pose–GCN inference on a cervical spine X-ray."
    )
    parser.add_argument("--project-config", type=str, default=str(PROJECT_ROOT / "configs/project.yaml"))
    parser.add_argument("--image", type=str, required=True, help="Path to input cervical spine X-ray (.png/.jpg)")
    parser.add_argument("--yolo-weights", type=str, default=None, help="Path to trained YOLO11-Pose best.pt")
    parser.add_argument("--gcn-checkpoint", type=str, default=None, help="Optional path to trained GCN checkpoint .pt")
    parser.add_argument("--demo-from-json", type=str, default=None, help="Offline demo mode: read 23 points from LabelMe JSON")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--output-dir", type=str, default=str(PROJECT_ROOT / "reports/m4_demo_output"))
    args = parser.parse_args()

    img_path = Path(args.image)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    landmark_names = get_landmark_names(args.project_config)

    if args.demo_from_json:
        # Offline demonstration mode (works locally without GPU/PyTorch to preview full Cobb + PACS overlay)
        parsed = load_labelme_keypoints(args.demo_from_json, landmark_names)
        img_size = get_image_size(img_path)
        pipeline = HybridYOLO11PoseGCN(gcn_checkpoint=args.gcn_checkpoint, device=args.device)
        pred = pipeline.predict_from_coarse(
            image_path=img_path,
            image_size=img_size,
            raw_kpts_xy=parsed.keypoints_xy,
            raw_conf=np.full((23,), 0.95, dtype=np.float64),
        )
    else:
        if not args.yolo_weights:
            raise ValueError("Provide either --yolo-weights <best.pt> or --demo-from-json <labelme.json>")
        pipeline = HybridYOLO11PoseGCN(
            yolo_weights=args.yolo_weights,
            gcn_checkpoint=args.gcn_checkpoint,
            device=args.device,
            imgsz=args.imgsz,
        )
        pred = pipeline.predict_image(img_path)

    json_out = out_dir / f"{img_path.stem}_prediction.json"
    json_out.write_text(json.dumps(pred.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    if pred.detected and pred.cobb_c2_c7_refined is not None:
        overlay_out = out_dir / f"{img_path.stem}_clinical_overlay.png"
        draw_hybrid_clinical_overlay(
            image_path=img_path,
            refined_kpts_xy=pred.refined_kpts_xy,
            raw_kpts_xy=pred.raw_kpts_xy if pred.gcn_applied else None,
            cobb_result=pred.cobb_c2_c7_refined,
            save_path=overlay_out,
        )
        print(f"[OK] End-to-End Inference completed for {img_path.name}:")
        print(f"  - GCN Applied:         {pred.gcn_applied}")
        print(f"  - C2-C7 Cobb Angle:    {pred.cobb_c2_c7_refined.signed_deg:+.2f} deg ({pred.cobb_c2_c7_refined.curvature_hint})")
        if pred.cobb_c2_c6_refined and pred.cobb_c2_c6_refined.valid:
            print(f"  - C2-C6 Cobb (aux):    {pred.cobb_c2_c6_refined.signed_deg:+.2f} deg")
        print(f"  - Clinical Review Flag:{pred.clinical_review_flag} (C2/C7 mean conf={pred.c2_c7_mean_conf:.3f})")
        print(f"  - Clinical Overlay:    {overlay_out}")
        print(f"  - JSON Output:         {json_out}")
    else:
        print(f"[WARN] Spine not detected in {img_path.name}. Saved status to {json_out}")


if __name__ == "__main__":
    main()
