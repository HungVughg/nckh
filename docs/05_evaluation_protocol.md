# Giao thức Thực nghiệm Chính thức & Khóa Tập Test (Milestone M5 – Tuần 17)

Tài liệu này cố định giao thức thực nghiệm nhằm đảm bảo **tính khách quan, chống rò rỉ dữ liệu (zero test-set tuning)** và **khả năng tái lập 100%** cho báo cáo/bài báo NCKH.

---

## 1. Quy tắc Khóa Tập Test & Chống Rò rỉ Tuyệt đối (Zero-Leakage Protocol)
1. **Chia tập cố định duy nhất 1 lần** bằng `scripts/03_prepare_yolo_dataset.py` (`seed = 42`, tỷ lệ `70% Train / 15% Val / 15% Test`, phân tầng theo 5 nhóm Modified Toyama và tách ở mức bệnh nhân) lưu trong `splits.csv`.
2. **Tuyệt đối không dùng tập `val` hay `test` trong khâu tạo/hiệu chuẩn dữ liệu train GCN**: Cơ chế `augment_train_with_leakfree_noise` chỉ ước lượng phân bố lỗi trên chính tập `train` kết hợp hệ số phóng đại tiên nghiệm (`1.5×`, và `1.4×` bổ sung cho vùng C7 bị vai che khuất), giữ `val` hoàn toàn sạch chỉ phục vụ Early Stopping và chọn mô hình.
3. **Đánh giá cuối cùng**: Toàn bộ các mô hình đối chứng (bao gồm đối chứng ngoài họ YOLO11 như `YOLOv8s-Pose`) và các biến thể Ablation được đánh giá trên **cùng một tập `test` đã khóa** thông qua `scripts/07_evaluate_all.py`, kèm bảng đo hiệu năng tính toán (**Params, Size MB, Latency ms/ảnh, FPS**).

---

## 2. Chạy Đa Seed & Kiểm định Thống kê
- **Danh sách seed cố định cho GCN/Hybrid**: `seeds = [42, 123, 2025]` (3 lần chạy độc lập để báo cáo **Trung bình ± Độ lệch chuẩn**).
- **Kiểm định ý nghĩa thống kê**: Dùng **Paired Wilcoxon signed-rank test** ($\alpha = 0.05$) trên sai số ghép cặp theo từng ảnh của tập `test` giữa mô hình cơ sở (`YOLO11-Pose`) và mô hình đề xuất (`YOLO11-Pose + GCN`), cho cả sai số điểm mốc (MRE) và sai số góc Cobb C2–C7 (MAE).

---

## 3. Ma trận Đối chứng & Nghiên cứu Loại bỏ Thành phần (Ablation Study Matrix)

| STT | Cấu hình mô hình | Đồ thị 23 node | Dùng Confidence | Loss Hình học + Cobb | Train Noise Aug (Zero-Leak) | Mục đích chứng minh |
|---:|---|---|:---:|:---:|:---:|---|
| 0 | `YOLOv8s-Pose (External)` | — | — | — | — | Đối chứng thế hệ trước ngoài họ YOLO11 |
| 1 | `YOLO11-Pose Baseline` | — | — | — | — | Mốc cơ sở Tháng 2 (`yolo11s-pose`) |
| 2 | `YOLO11-Pose Tuned` | — | — | — | — | Hiệu quả tối ưu YOLO (Tuần 9–10) |
| 3 | `YOLO + GCN (chain)` | `chain` | Có | Có | Có | So sánh đồ thị chuỗi tối giản |
| 4 | `YOLO + GCN (intra_vertebral)` | `intra_vertebral` | Có | Có | Có | Đánh giá riêng ràng buộc thân đốt sống |
| 5 | `YOLO + GCN (no_confidence)` | `full_anatomical` | **Không** | Có | Có | Chứng minh vai trò tín hiệu confidence (đặc biệt tại C7) |
| 6 | `YOLO + GCN (no_geo_loss)` | `full_anatomical` | Có | **Không** | Có | Chứng minh vai trò Geometric + Cobb Loss |
| 7 | `YOLO + GCN (no_leakfree_noise)` | `full_anatomical` | Có | Có | **Không** | Chứng minh vai trò tăng cường nhiễu không rò rỉ |
| 8 | **`YOLO + GCN (Full Proposed)`** | **`full_anatomical`** | **Có** | **Có** | **Có** | **Mô hình lai đề xuất hoàn chỉnh** |
