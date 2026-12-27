"""Interactive Streamlit Demo App for Thesis Defense: YOLO11-Pose–GCN (23 Landmarks & C2-C7 Cobb Angle)."""

from __future__ import annotations

import io
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.csxa_io import get_image_size, load_labelme_keypoints
from src.models.hybrid_pipeline import HybridYOLO11PoseGCN, draw_hybrid_clinical_overlay
from src.utils.config import get_landmark_names


def run_app() -> None:
    import streamlit as st

    st.set_page_config(
        page_title="YOLO11-Pose–GCN | Định vị 23 Điểm & Góc C2–C7",
        page_icon="🩻",
        layout="wide",
    )

    st.title("🩻 Hệ thống Lai YOLO11-Pose–GCN — X-quang Cột sống Cổ (CSXA V3.0)")
    st.caption(
        "Đề tài NCKH: Phát triển khung mô hình lai YOLO11-Pose–GCN cho định vị 23 điểm chuẩn giải phẫu "
        "và dự đoán góc Cobb C2–C7 trên ảnh X-quang cột sống cổ."
    )

    landmark_names = get_landmark_names(PROJECT_ROOT / "configs/project.yaml")

    with st.sidebar:
        st.header("⚙️ Cấu hình suy luận")
        mode = st.radio(
            "Chế độ chạy:",
            [
                "Demo Offline (Ảnh X-quang + Nhãn JSON / Mẫu có sẵn)",
                "Suy luận Mô hình Thật (YOLO11-Pose + GCN Checkpoints)",
            ],
        )
        topology = st.selectbox("Đồ thị giải phẫu 23 node", ["full_anatomical", "intra_vertebral", "chain"], index=0)
        show_graph = st.checkbox("Hiển thị đồ thị giải phẫu 23 node", value=True)
        conf_threshold = st.slider("Ngưỡng cảnh báo an toàn lâm sàng (C2/C7 conf)", 0.20, 0.90, 0.55, 0.05)

        yolo_weights_path = ""
        gcn_ckpt_path = ""
        if mode.startswith("Suy luận"):
            yolo_weights_path = st.text_input(
                "Đường dẫn YOLO11-Pose (.pt)",
                value=str(PROJECT_ROOT / "checkpoints/exp02_baseline_yolo11s_img640_best.pt"),
            )
            gcn_ckpt_path = st.text_input(
                "Đường dẫn GCN Refiner (.pt, để trống nếu chỉ chạy YOLO)",
                value=str(PROJECT_ROOT / "checkpoints/hybrid_v1_full_anatomical_gcn_best.pt"),
            )
            imgsz = st.selectbox("Kích thước ảnh đầu vào (imgsz)", [640, 800], index=0)
            device = st.selectbox("Thiết bị", ["cpu", "0"], index=0)

    # Input selection
    img_path_to_run: Path | None = None
    json_path_to_run: Path | None = None
    temp_dir = Path(tempfile.mkdtemp(prefix="yolo_nckh_demo_"))

    if mode.startswith("Demo Offline"):
        st.info(
            "Chế độ **Demo Offline** cho phép trình diễn đầy đủ 23 điểm chuẩn, đồ thị giải phẫu, "
            "đường tham chiếu C2–C7 và góc Cobb ngay trên laptop không có GPU."
        )
        use_sample = st.checkbox("Sử dụng ảnh X-quang thật có sẵn trong `data/raw/`", value=True)
        if use_sample:
            raw_img_dir = PROJECT_ROOT / "data/raw/datasets-PNG"
            raw_json_dir = PROJECT_ROOT / "data/raw/datasets-JSON"
            sample_imgs = sorted(raw_img_dir.glob("*.png"))[:200] if raw_img_dir.exists() else []
            if not sample_imgs:
                st.warning("Chưa có ảnh X-quang trong `data/raw/datasets-PNG`. Hãy bỏ chọn để tải ảnh thủ công.")
                return
            chosen_name = st.selectbox("Chọn ảnh X-quang (200 ảnh đầu):", [p.name for p in sample_imgs])
            img_path_to_run = raw_img_dir / chosen_name
            json_path_to_run = raw_json_dir / f"{img_path_to_run.stem}.json"
        else:
            col_u1, col_u2 = st.columns(2)
            up_img = col_u1.file_uploader("Tải ảnh X-quang (.png/.jpg)", type=["png", "jpg", "jpeg"])
            up_json = col_u2.file_uploader("Tải tệp nhãn LabelMe (.json)", type=["json"])
            if up_img and up_json:
                img_path_to_run = temp_dir / up_img.name
                json_path_to_run = temp_dir / up_json.name
                img_path_to_run.write_bytes(up_img.getvalue())
                json_path_to_run.write_bytes(up_json.getvalue())
    else:
        up_img = st.file_uploader("Tải ảnh X-quang cột sống cổ (.png/.jpg)", type=["png", "jpg", "jpeg"])
        if up_img:
            img_path_to_run = temp_dir / up_img.name
            img_path_to_run.write_bytes(up_img.getvalue())

    if img_path_to_run is None:
        st.stop()

    if st.button("🚀 Chạy phân tích 23 điểm & tính góc Cobb C2–C7", type="primary"):
        with st.spinner("Đang chạy pipeline YOLO11-Pose–GCN..."):
            if mode.startswith("Demo Offline"):
                assert json_path_to_run is not None
                parsed = load_labelme_keypoints(json_path_to_run, landmark_names)
                img_size = get_image_size(img_path_to_run)
                pipeline = HybridYOLO11PoseGCN(clinical_conf_threshold=conf_threshold)
                pred = pipeline.predict_from_coarse(
                    image_path=img_path_to_run,
                    image_size=img_size,
                    raw_kpts_xy=parsed.keypoints_xy,
                    raw_conf=np.full((23,), 0.95, dtype=np.float64),
                )
            else:
                if not Path(yolo_weights_path).exists():
                    st.error(f"Không tìm thấy tệp trọng số YOLO: `{yolo_weights_path}`")
                    return
                gcn_path = gcn_ckpt_path if (gcn_ckpt_path.strip() and Path(gcn_ckpt_path).exists()) else None
                pipeline = HybridYOLO11PoseGCN(
                    yolo_weights=yolo_weights_path,
                    gcn_checkpoint=gcn_path,
                    device=device,
                    imgsz=imgsz,
                    clinical_conf_threshold=conf_threshold,
                )
                pred = pipeline.predict_image(img_path_to_run)

        if not pred.detected or pred.cobb_c2_c7_refined is None:
            st.error("Không phát hiện được vùng cột sống cổ C2–C7 trên ảnh đầu vào.")
            return

        cobb = pred.cobb_c2_c7_refined
        c2_c6 = pred.cobb_c2_c6_refined

        # KPI Row
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Góc Cobb C2–C7", f"{cobb.signed_deg:+.2f}°" if cobb.valid else "Invalid")
        k2.metric("Phân loại sơ bộ", cobb.curvature_hint)
        k3.metric("Góc Cobb C2–C6 (phụ)", f"{c2_c6.signed_deg:+.2f}°" if (c2_c6 and c2_c6.valid) else "N/A")
        k4.metric(
            "An toàn lâm sàng",
            "⚠️ Cần bác sĩ kiểm tra" if pred.clinical_review_flag else "✅ Đạt độ tin cậy",
            f"C2/C7 conf: {pred.c2_c7_mean_conf:.2f}",
        )

        # Render PACS clinical overlay
        overlay_path = temp_dir / f"{img_path_to_run.stem}_clinical_overlay.png"
        draw_hybrid_clinical_overlay(
            image_path=img_path_to_run,
            refined_kpts_xy=pred.refined_kpts_xy,
            raw_kpts_xy=pred.raw_kpts_xy if pred.gcn_applied else None,
            cobb_result=cobb,
            topology=topology,
            show_graph=show_graph,
            save_path=overlay_path,
        )

        c_left, c_right = st.columns(2)
        with c_left:
            st.subheader("Ảnh X-quang đầu vào")
            st.image(Image.open(img_path_to_run), use_container_width=True)
        with c_right:
            st.subheader("Kết quả định vị 23 điểm & góc C2–C7")
            st.image(Image.open(overlay_path), use_container_width=True)

        # Landmark coordinates table
        with st.expander("📋 Bảng tọa độ 23 điểm chuẩn giải phẫu (px)", expanded=False):
            tbl = pd.DataFrame(
                {
                    "Index": range(23),
                    "Landmark": landmark_names,
                    "X_refined (px)": np.round(pred.refined_kpts_xy[:, 0], 2),
                    "Y_refined (px)": np.round(pred.refined_kpts_xy[:, 1], 2),
                    "Confidence": np.round(pred.raw_conf, 4),
                }
            )
            st.dataframe(tbl, use_container_width=True)

        # Download buttons
        d1, d2 = st.columns(2)
        json_bytes = json.dumps(pred.to_dict(), indent=2, ensure_ascii=False).encode("utf-8")
        d1.download_button(
            "⬇️ Tải kết quả JSON",
            data=json_bytes,
            file_name=f"{img_path_to_run.stem}_prediction.json",
            mime="application/json",
        )
        d2.download_button(
            "⬇️ Tải ảnh PACS Overlay (.png)",
            data=overlay_path.read_bytes(),
            file_name=f"{img_path_to_run.stem}_clinical_overlay.png",
            mime="image/png",
        )


if __name__ == "__main__":
    run_app()
