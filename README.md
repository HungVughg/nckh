# YOLO11-Pose–GCN cho Định vị 23 Điểm chuẩn Giải phẫu và Dự đoán Góc C2–C7 trên Ảnh X-quang Cột sống Cổ

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![Ultralytics YOLO11](https://img.shields.io/badge/Ultralytics-YOLO11--Pose-00FFFF.svg)](https://docs.ultralytics.com/)
[![Dataset: CSXA V3.0](https://img.shields.io/badge/Dataset-CSXA%20V3.0-green.svg)](https://doi.org/10.57760/sciencedb.15391)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HungVughg/nckh/blob/main/notebooks/00_colab_run_all_in_one.ipynb)

> **Đề tài Nghiên cứu Khoa học**: *Phát triển khung mô hình lai YOLO11-Pose–GCN cho định vị 23 điểm chuẩn giải phẫu và dự đoán góc C2–C7 trên ảnh X-quang cột sống cổ.*

---

## 1. Tổng quan đề tài

Việc đo đạc thủ công các thông số hình học cột sống cổ (đặc biệt là **góc Cobb C2–C7**) trên phim X-quang nghiêng phụ thuộc nhiều vào kinh nghiệm bác sĩ, tốn thời gian và dễ có sai số giữa các người đo. Đề tài xây dựng một khung mô hình lai hai giai đoạn kết hợp:

1. **YOLO11-Pose (23 keypoints)**: Phát hiện nhanh vùng cột sống cổ và dự đoán tọa độ sơ bộ kèm điểm tin cậy (confidence) của **23 điểm chuẩn giải phẫu** từ đốt sống C2 đến C7.
2. **Anatomical Graph Convolutional Network (GCN)**: Biểu diễn 23 điểm chuẩn thành một **đồ thị giải phẫu** mô tả cấu trúc từng thân đốt sống và mối liên kết liên đốt sống, từ đó tinh chỉnh tọa độ $(\Delta x, \Delta y)$ giúp giảm sai số ở các ảnh nhiễu, bóng mờ, gai xương hoặc loãng xương.
3. **Mô-đun hình học tính góc Cobb C2–C7**: Tính góc giữa bờ dưới đốt sống C2 (`C2 bottom left` – `C2 bottom right`) và bờ dưới đốt sống C7 (`C7 bottom left` – `C7 bottom right`) kèm quy ước dấu chuẩn lâm sàng (ưỡn cổ / thẳng / gù cổ).

---

## 2. Bộ dữ liệu sử dụng (CSXA V3.0)

Nghiên cứu sử dụng bộ dữ liệu mở **Cervical Spine X-ray Atlas (CSXA) V3.0**:
- **Bài báo gốc**: Ran, Y., Qin, W., Qin, C., et al. *A high-quality dataset featuring classified and annotated cervical spine X-ray atlas*. **Scientific Data** 11, 625 (2024). DOI: [10.1038/s41597-024-03383-0](https://doi.org/10.1038/s41597-024-03383-0)
- **Kho tải ảnh & nhãn (Science Data Bank)**: [https://doi.org/10.57760/sciencedb.15391](https://doi.org/10.57760/sciencedb.15391)
- **Kho metadata (`dataset.xlsx`) & code tính thông số gốc**: [https://github.com/yran888/CSXA-dataset](https://github.com/yran888/CSXA-dataset)
- **Quy mô**: 4.963 ảnh X-quang nghiêng cột sống cổ (`.png`) và 4.963 tệp nhãn LabelMe (`.json`) gồm đúng **23 điểm chuẩn** (3 điểm C2 + 4 góc mỗi đốt C3–C7), kèm tuổi, giới tính, `pixel equivalent`, phân loại độ cong cổ theo Modified Toyama (5 nhóm) và 118 thông số định lượng.

> **Lưu ý**: Dữ liệu thô (`data/raw/`) không được đẩy lên GitHub để tránh vượt giới hạn dung lượng. Hãy tải bộ dữ liệu và đặt vào `data/raw/` (hoặc trên Google Drive khi huấn luyện trên Google Colab).

---

## 3. Cấu trúc thư mục chuẩn NCKH

```text
YOLO-NCKH/
├── README.md                        # Tài liệu tổng quan dự án
├── .gitignore                       # Loại trừ dữ liệu nặng & checkpoint khi đẩy GitHub
├── requirements.txt                 # Danh sách thư viện Python
├── configs/
│   ├── project.yaml                 # Danh sách 23 điểm chuẩn, seed, splits, chỉ số đánh giá
│   ├── yolo11_pose_csxa.yaml        # Cấu hình dataset 23 keypoints cho YOLO11-Pose
│   └── hybrid_gcn.yaml              # Cấu hình đồ thị 23 node, GCN & huấn luyện lai
├── data/
│   ├── raw/                         # (Không đẩy Git) Ảnh PNG, JSON & datasets.xlsx của CSXA V3.0
│   └── processed/                   # (Không đẩy Git) Dữ liệu định dạng YOLO & splits cố định
├── docs/
│   ├── 01_problem_specification.md  # Đặc tả bài toán, phân tích dữ liệu CSXA & công thức đánh giá
│   ├── 02_literature_review.md      # Tổng hợp tài liệu & khoảng trống nghiên cứu
│   └── 03_github_and_colab_guide.md # Hướng dẫn đẩy GitHub & chạy huấn luyện trên Google Colab GPU
├── src/
│   ├── data/                        # EDA, kiểm tra nhãn, chuyển đổi LabelMe->YOLO, chia tập
│   ├── models/                      # YOLO11-Pose wrapper, Đồ thị 23 node, GCN Refiner, Hybrid Pipeline
│   ├── geometry/                    # Tính góc Cobb C2-C7 & kiểm soát trường hợp biên
│   ├── eval/                        # Đánh giá MRE, SDR/PCK, MAE/RMSE, ICC, Bland-Altman, xuất LaTeX
│   └── utils/                       # Cố định seed, trực quan hóa ảnh X-quang & đồ thị
├── scripts/                         # Các script dòng lệnh chạy theo từng giai đoạn (01 -> 08)
├── notebooks/                       # Notebook chạy huấn luyện GPU trên Google Colab
├── app/                             # Ứng dụng Demo trực quan (Streamlit) phục vụ bảo vệ
├── tests/                           # Bộ kiểm thử tự động (pytest)
├── checkpoints/                     # (Không đẩy Git) Lưu trọng số mô hình tốt nhất
└── reports/
    ├── figures/                     # Biểu đồ loss, sai số từng điểm, Bland-Altman, ca tốt/xấu
    └── tables/                      # Bảng kết quả thực nghiệm & Ablation Study (CSV/LaTeX)
```

---

## 4. Lộ trình thực hiện theo 6 Milestone (M1–M6)

- [x] **Bước 1 (Tháng 1 – Tuần 1–2)**: Khởi tạo cấu trúc kho mã nguồn chuẩn NCKH, cấu hình 23 điểm chuẩn, đặc tả bài toán & tổng quan tài liệu.
- [x] **Bước 2 (Tháng 1 – Tuần 3–4 | M1)**: Pipeline EDA, kiểm tra 100% ảnh/nhãn, chuyển đổi LabelMe → YOLO11-Pose, chia tập stratified cố định & bộ sinh dữ liệu mẫu test.
- [x] **Bước 3 (Tháng 2 & Tuần 9–10 | M2)**: Huấn luyện YOLO11-Pose Baseline & ma trận tối ưu trên Google Colab GPU.
- [x] **Bước 4 (Tháng 3 – Tuần 11–12 | M3)**: Thiết kế đồ thị giải phẫu 23 node & xây dựng mô hình GCN tinh chỉnh tọa độ.
- [x] **Bước 5 (Tháng 4 | M4)**: Tích hợp mô hình lai YOLO11-Pose–GCN end-to-end & mô-đun tính góc Cobb C2–C7 (kèm unit test hình học).
- [x] **Bước 6 (Tháng 5 | M5)**: Protocol đánh giá khóa tập test, đánh giá toàn diện 23 điểm + góc C2–C7 & Ablation Study.
- [x] **Bước 7 (Tháng 6 | M6)**: Đóng gói Demo trình diễn (`app/demo_app.py`), khung báo cáo & phản biện bảo vệ, hoàn thiện đẩy GitHub.

---

## 5. Hướng dẫn Cài đặt, Huấn luyện & Chạy Demo

### 5.1. Cài đặt môi trường cục bộ (Anaconda / Python 3.10+)
```bash
conda create -n yolo-nckh python=3.10 -y
conda activate yolo-nckh
pip install -r requirements.txt
pytest -v
```

### 5.2. Kiểm thử nhanh toàn bộ pipeline cục bộ (không cần GPU)
```bash
python scripts/01_generate_mock_data.py --num-samples 30
python scripts/02_eda_and_validate.py --images-dir data/sample_mock/datasets-PNG --labels-dir data/sample_mock/datasets-JSON --metadata-excel data/sample_mock/dataset.xlsx --output-dir reports/m1_eda_mock --num-vis 20
python scripts/03_prepare_yolo_dataset.py --images-dir data/sample_mock/datasets-PNG --labels-dir data/sample_mock/datasets-JSON --metadata-excel data/sample_mock/dataset.xlsx --output-dir data/processed/yolo_csxa_mock
python scripts/05_train_gcn.py --export-graph-figs --graph-fig-dir reports/figures
```

### 5.3. Huấn luyện & Đánh giá trên dữ liệu thật CSXA V3.0 (Google Colab GPU)
Khuyên dùng **Notebook All-in-One** (chạy trọn gói M1 → M2 → M4 → M5 bằng 1 lần bấm *Run all*, tự sao lưu & tự đóng gói `KET_QUA_NCKH.zip`), hoặc chạy rời 3 Notebook theo từng giai đoạn:

| Thứ tự | Notebook Google Colab | Mở nhanh trên Colab | Nội dung thực hiện |
|---:|---|---|---|
| **0 (Khuyên dùng)** | [00_colab_run_all_in_one.ipynb](notebooks/00_colab_run_all_in_one.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HungVughg/nckh/blob/main/notebooks/00_colab_run_all_in_one.ipynb) | **Chạy trọn gói M1–M5 (tự Resume nếu ngắt phiên) → xuất 1 tệp `KET_QUA_NCKH.zip`** |
| 1 | [01_colab_train_yolo11_pose.ipynb](notebooks/01_colab_train_yolo11_pose.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HungVughg/nckh/blob/main/notebooks/01_colab_train_yolo11_pose.ipynb) | Giải nén CSXA V3.0 → EDA & chia tập cố định → Train YOLO11-Pose → Xuất `.npz` |
| 2 | [02_colab_train_hybrid_gcn.ipynb](notebooks/02_colab_train_hybrid_gcn.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HungVughg/nckh/blob/main/notebooks/02_colab_train_hybrid_gcn.ipynb) | Huấn luyện mô hình lai **YOLO11-Pose–GCN** → So sánh YOLO vs Hybrid + vẽ PACS overlay |
| 3 | [03_colab_evaluate_and_ablation.ipynb](notebooks/03_colab_evaluate_and_ablation.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HungVughg/nckh/blob/main/notebooks/03_colab_evaluate_and_ablation.ipynb) | Khóa tập Test → **7 cấu hình Ablation × 3 seed** → Xuất CSV/MD/LaTeX + Bland–Altman |

### 5.4. Chạy Suy luận 1 lệnh & Ứng dụng Web Demo (Bảo vệ đề tài)
```bash
# Suy luận CLI 1 lệnh (ảnh X-quang -> 23 điểm + góc Cobb C2-C7 + PACS overlay)
python scripts/08_infer_demo.py --image path/to/xray.png --yolo-weights checkpoints/exp02_baseline_yolo11s_img640_best.pt --gcn-checkpoint checkpoints/hybrid_v1_full_anatomical_gcn_best.pt

# Khởi chạy ứng dụng Web Demo trực quan (hỗ trợ cả chế độ Offline không cần GPU)
streamlit run app/demo_app.py
```

---

## 6. Tài liệu NCKH trong kho mã nguồn
- [docs/01_problem_specification.md](docs/01_problem_specification.md) — Đặc tả bài toán, phân tích bộ dữ liệu CSXA V3.0 và chỉ số đánh giá.
- [docs/02_literature_review.md](docs/02_literature_review.md) — Tổng quan tài liệu & bảng so sánh định lượng từ thư viện Zotero + Đạo đức nghiên cứu.
- [docs/references.bib](docs/references.bib) — Tệp trích dẫn BibTeX chuẩn (16 tài liệu đã lọc trùng từ Zotero).
- [docs/03_github_and_colab_guide.md](docs/03_github_and_colab_guide.md) — Hướng dẫn từng bước đẩy GitHub & tối ưu tốc độ trên Google Colab.
- [docs/04_anatomical_graph.md](docs/04_anatomical_graph.md) — Cơ sở giải phẫu và toán học của Đồ thị 23 nút & Residual GCN.
- [docs/05_evaluation_protocol.md](docs/05_evaluation_protocol.md) — Giao thức khóa tập Test (zero-val-leakage) & ma trận đối chứng/Ablation.
- [docs/06_thesis_report_outline.md](docs/06_thesis_report_outline.md) — Đề cương & 8 câu hỏi phản biện bảo vệ kèm gợi ý trả lời.
- [docs/07_full_thesis_report_draft.md](docs/07_full_thesis_report_draft.md) — **Bản thảo Báo cáo NCKH hoàn chỉnh** (chèn sẵn sơ đồ kiến trúc, đồ thị 23 node & tài liệu Zotero).

---

## 7. Trích dẫn bộ dữ liệu (BibTeX)
```bibtex
@article{ran2024csxa,
  title={A high-quality dataset featuring classified and annotated cervical spine X-ray atlas},
  author={Ran, Yu and Qin, Wanli and Qin, Changlong and Li, Xiaobin and Liu, Yixing and Xu, Lin and Mu, Xiaohong and Yan, Li and Wang, Bei and Dai, Yuxiang and Chen, Jiang and Han, Dongran},
  journal={Scientific Data},
  volume={11},
  number={1},
  pages={625},
  year={2024},
  doi={10.1038/s41597-024-03383-0}
}
```
