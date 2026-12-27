# Khung Báo cáo Nghiên cứu Khoa học & Bộ Câu hỏi Phản biện Bảo vệ (Milestone M6)

---

## Phần 1: Đề cương chi tiết Báo cáo / Bài báo Khoa học

### 1. Tóm tắt (Abstract)
- **Bối cảnh**: Đo góc Cobb C2–C7 trên X-quang nghiêng cột sống cổ là tiêu chuẩn đánh giá đường cong cổ nhưng phụ thuộc chuyên gia và dễ sai số do vùng C7 bị khớp vai che mờ.
- **Phương pháp**: Đề xuất khung lai hai giai đoạn **YOLO11-Pose–GCN** định vị đồng thời 23 điểm chuẩn giải phẫu (C2–C7) và tinh chỉnh tọa độ qua đồ thị giải phẫu 23 nút (`full_anatomical`) kết hợp hàm mất mát bảo toàn hình học (Wing + Bone-Length + Cobb Loss), từ đó tính tự động góc Cobb C2–C7.
- **Dữ liệu & Thực nghiệm**: Đánh giá trên bộ dữ liệu mở **CSXA V3.0 (4.963 ảnh X-quang, chia cố định 70/15/15 phân tầng theo 5 nhóm Modified Toyama)**.
- **Kết quả chính**: Điền số liệu thực tế từ `reports/m5_ablation_final/ablation_results.md` (MRE px/mm, SDR ≤ 2mm, Cobb MAE/RMSE, ICC(2,1), Wilcoxon $p$-value).

### 2. Chương 1 — Đặt vấn đề & Tổng quan Tài liệu
- Sử dụng bảng so sánh & khoảng trống nghiên cứu từ [02_literature_review.md](02_literature_review.md).
- Trình bày rõ đóng góp khoa học (Contributions):
  1. Chuẩn hóa pipeline chuyển đổi & đánh giá chuẩn trên bộ **CSXA V3.0 (23 điểm chuẩn)**.
  2. Thiết kế **Đồ thị giải phẫu 23 nút** mã hóa đồng thời tính cứng nội thân đốt sống (4 cạnh + 2 đường chéo) và liên kết đĩa đệm liên đốt.
  3. Đề xuất cơ chế **Calibrated Anti-Leakage Noise** + **Geometric Refinement Loss** cho mô hình lai **YOLO11-Pose–GCN** và cờ an toàn lâm sàng `clinical_review_flag`.

### 3. Chương 2 — Dữ liệu & Phương pháp đề xuất
- **Dữ liệu CSXA V3.0**: Chèn bảng phân bố 5 nhóm Modified Toyama từ [01_problem_specification.md](01_problem_specification.md) và hình `eda_distributions.png`.
- **Giai đoạn 1 — YOLO11-Pose Baseline & Tối ưu**: Trình bày lý do tắt `fliplr` trên phim X-quang nghiêng, kiểm chứng augmentation (`aug_checks/`) và ma trận thí nghiệm (`configs/yolo_experiments.yaml`).
- **Giai đoạn 2 — Residual Anatomical GCN**: Chèn công thức từ [04_anatomical_graph.md](04_anatomical_graph.md), hình sơ đồ `graph_23nodes_full_anatomical.png` và ma trận kề `adjacency_matrix_full_anatomical.png`.
- **Mô-đun tính góc Cobb C2–C7**: Công thức vector giữa bờ dưới C2 (`0→1`) và bờ dưới C7 (`21→22`), quy ước dấu lâm sàng (hội tụ sau = Lordotic `+`, hội tụ trước = Kyphotic `-`).

### 4. Chương 3 — Thực nghiệm, Kết quả & Nghiên cứu Loại bỏ (Ablation Study)
- Giao thức khóa tập Test & chạy 3 seed (`42, 123, 2025`) từ [05_evaluation_protocol.md](05_evaluation_protocol.md).
- **Bảng 1**: So sánh cấu hình YOLO11-Pose (Baseline vs Tuned trên tập `val`).
- **Bảng 2 (Chính)**: Bảng Ablation Study trên tập `test` (lấy thẳng từ `ablation_results.tex` kèm $p$-value Wilcoxon).
- **Bảng 3**: Sai số từng điểm chuẩn (1..23) và theo từng đốt sống (C2–C7) — nhấn mạnh mức giảm sai số tại **đốt sống C7**.
- **Hình kết quả**: `per_landmark_error_mm.png`, `cobb_correlation_bland_altman.png`, `ablation_comparison.png`, và bộ ảnh PACS overlay so sánh ca tốt / ca lỗi.

### 5. Chương 4 — Thảo luận, Hạn chế & Hướng phát triển
- Phân tích nhóm ca thất bại từ `top10_failure_cases.csv` (chồng lấp vai nặng tại C7, biến dạng chữ S/gù nặng, loãng xương mất ranh giới bờ xương, gai xương lớn).
- **Hạn chế**:
  1. Dữ liệu CSXA V3.0 đến từ 1 trung tâm (bệnh viện Đông Trực Môn – Bắc Kinh), cần kiểm chứng mở rộng đa trung tâm (external validation).
  2. Giai đoạn hiện tại huấn luyện lai 2 bước (đóng băng YOLO, train GCN trên tọa độ + confidence); chưa trích xuất đặc trưng ảnh cục bộ (ROI visual features) nối trực tiếp vào từng node GCN.
- **Hướng phát triển**: Fine-tune end-to-end tích hợp ROI visual features từ neck YOLO11 vào node GCN; mở rộng dự đoán toàn bộ 77 thông số định lượng của CSXA (SVA, CCI, chiều cao đĩa đệm, trượt đốt sống).

---

## Phần 2: Bộ 8 Câu hỏi Phản biện Thường gặp & Gợi ý Trả lời Chuẩn Khoa học

1. **Hỏi: Tại sao nhóm không dùng HRNet hay U-Net (heatmap-based) mà chọn YOLO11-Pose?**
   - *Trả lời*: Các mô hình heatmap truyền thống dự đoán từng điểm độc lập trên toàn ảnh nên dễ nhầm thứ tự giữa các đốt sống giống nhau (như C4↔C5) khi ảnh thiếu vùng hoặc mờ, đồng thời tốc độ chậm hơn. YOLO11-Pose phát hiện đồng thời khung bao cột sống cổ C2–C7 và hồi quy cả 23 điểm trong 1 lượt chạy với tốc độ thời gian thực, rất phù hợp tích hợp hệ thống hỗ trợ bác sĩ; sau đó phần hạn chế về ràng buộc hình học được khắc phục triệt để bằng nhánh **GCN**.

2. **Hỏi: Tại sao lại cần thêm GCN? Bằng chứng nào cho thấy GCN thực sự có ích?**
   - *Trả lời*: Trên phim nghiêng cột sống cổ, 23 điểm tuân theo cấu trúc hình học cứng của từng thân đốt sống và trục cong liên đốt. Nhờ đồ thị giải phẫu `full_anatomical` và tín hiệu `confidence`, GCN truyền thông tin từ các đốt rõ nét (C3–C6) sang hiệu chỉnh các điểm mờ/nhiễu (đặc biệt C7 bị khớp vai che lấp). Nhóm chứng minh đóng góp này bằng **Ablation Study** (so sánh `YOLO Only` vs `chain` vs `intra_vertebral` vs `full_anatomical`, bỏ `confidence`, bỏ `Geometric Loss`) trên cùng tập Test đã khóa với kiểm định ghép cặp **Wilcoxon ($p < 0.05$)**.

3. **Hỏi: Tại sao trong augmentation lại tắt lật ngang (`fliplr = 0.0`)?**
   - *Trả lời*: Trong CSXA V3.0, các điểm được định danh theo phương ảnh (`left` = bờ trước, `right` = bờ sau) trên tư thế chuẩn nhìn sang trái. Nếu lật ngang mà không hoán đổi đúng `flip_idx` sẽ làm đảo ngược hoàn toàn giải phẫu trước–sau và đảo dấu góc Cobb (ưỡn thành gù). Nhóm giữ mặc định `fliplr = 0.0` để bảo toàn tuyệt đối định hướng lâm sàng, đồng thời vẫn kiểm chứng bằng unit test cơ chế `flip_idx` nếu cần mở rộng sang phim chụp hướng ngược lại.

4. **Hỏi: Làm sao đảm bảo không bị rò rỉ dữ liệu (`data leakage`) khi huấn luyện mô hình lai 2 giai đoạn?**
   - *Trả lời*: Nhóm áp dụng 3 lớp bảo vệ nghiêm ngặt: (1) Tập `test` được khóa ngay từ Milestone M1 bằng `splits.csv` cố định (`seed=42`, phân tách ở mức `patient_id` và phân tầng theo Modified Toyama); (2) Tập `val` được giữ sạch tuyệt đối chỉ cho Early Stopping và chọn siêu tham số; (3) Khi train GCN Giai đoạn 1 trên đầu ra `train` của YOLO, nhóm áp dụng **Leak-Free Train Noise Augmentation** (`augment_train_with_leakfree_noise`) chỉ ước lượng độ lệch chuẩn lỗi ngay trên tập `train` kết hợp hệ số tiên nghiệm ($1.5\times$ tổng thể, $1.4\times$ cho vùng vai C7) — hoàn toàn không chạm tới thống kê của tập `val` hay `test`.

5. **Hỏi: Góc Cobb C2–C7 có thể tính theo nhiều cách (bờ dưới C2–C7, bờ sau C2–C7...). Nhóm chọn cách nào và kiểm chứng công thức thế nào?**
   - *Trả lời*: Nhóm tuân thủ đúng định nghĩa trong bài báo gốc CSXA V3.0 (*Nature Scientific Data*, 2024, trang 5): góc giữa **đường bờ dưới đốt sống C2** (`C2 bottom left` – `C2 bottom right`) và **đường bờ dưới đốt sống C7** (`C7 bottom left` – `C7 bottom right`). Công thức được kiểm chứng bằng bộ **unit test hình học** (góc song song ngang/dọc $0^\circ$, vuông $90^\circ$, ưỡn dương $+25^\circ$, gù âm $-25^\circ$, góc tù, bất biến phép xoay và bảo vệ trường hợp 2 điểm quá gần nhau $< 2\text{ px}$).

6. **Hỏi: Vì sao nhóm đánh giá bằng ICC(2,1) và Bland–Altman chứ không chỉ dùng MAE và Pearson $r$?**
   - *Trả lời*: Hệ số tương quan Pearson $r$ chỉ đo tính tuyến tính mà bỏ qua sai số hệ thống (ví dụ mô hình luôn cộng thừa $+5^\circ$ vẫn cho $r = 1.0$). Trong y khoa chỉnh hình, **ICC(2,1)** (absolute agreement) kết hợp **biểu đồ Bland–Altman (Mean Bias ± 1.96 SD)** mới phản ánh chính xác mức độ đồng thuận lâm sàng giữa AI và bác sĩ.

7. **Hỏi: Nếu ngoài thực tế gặp ảnh X-quang cực mờ ở C7 khiến AI dự đoán sai thì hệ thống xử lý thế nào?**
   - *Trả lời*: Ngoài việc dùng GCN để ổn định tọa độ C7 dựa trên C5–C6, hệ thống còn tích hợp cơ chế **cảnh báo an toàn lâm sàng (`clinical_review_flag`)**: theo dõi trực tiếp điểm tin cậy trung bình của đúng 4 điểm tạo góc Cobb (`C2 bottom left/right`, `C7 bottom left/right`) và tự động gắn cờ yêu cầu bác sĩ rà soát lại khi độ tin cậy thấp hơn ngưỡng an toàn.

8. **Hỏi: Thời gian suy luận và khả năng triển khai thực tế của hệ thống?**
   - *Trả lời*: Nhánh GCN chỉ gồm 3 tầng tích chập đồ thị trên ma trận cố định $23 \times 23$ (chi phí tính toán $< 1\text{ ms}$ trên CPU/GPU), hầu như không làm tăng độ trễ so với YOLO11-Pose, cho phép chạy trực tiếp qua giao diện Web Streamlit (`app/demo_app.py`) trên máy tính bệnh viện phổ thông.
