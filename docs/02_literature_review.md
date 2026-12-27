# Tổng quan Tài liệu, So sánh Định lượng & Khoảng trống Nghiên cứu (Từ Thư viện Zotero)

Tài liệu này tổng hợp các công trình khoa học trích xuất trực tiếp từ thư viện **Zotero** của đề tài (lưu chuẩn BibTeX tại [references.bib](references.bib)), phân nhóm theo 4 trục lý thuyết chính và chỉ rõ khoảng trống nghiên cứu dẫn tới kiến trúc **YOLO11-Pose–GCN**.

---

## 1. Bảng So sánh Định lượng các Nghiên cứu Liên quan Trực tiếp

| Nghiên cứu | Năm | Dữ liệu & Quy mô | Phương pháp chính | Kết quả định lượng nổi bật | Hạn chế còn tồn tại |
|---|---:|---|---|---|---|
| **Fujimori et al.** (`fujimori2022lordosis`, *Sci. Rep.*) | 2022 | 4.546 ảnh X-quang cổ nghiêng (1.674 BN, nội bộ) | CNN định vị bờ dưới C2–C7 (5-fold CV) | C2–C7 Cobb **MAE = 3.3°** (median 2.2°); vượt 2 bác sĩ (`3.1°` vs `3.9°/3.8°`, $p<0.05$) | Dữ liệu không công khai; tác giả thừa nhận **sai số lớn ở các ca biến dạng nặng**, chỉ phát hiện riêng bờ C2/C7 chứ không tái dựng đủ 23 điểm C2–C7 |
| **Wang, C. et al.** (`wang2023cobb_ct`, *BMC Med. Imaging*) | 2023 | 991 nội bộ + 112 ngoại viện (CT cổ) | VB-Net phân đoạn + phát hiện điểm mốc (4 điểm & khớp đường thẳng) | Nội bộ: **MAE = 3.23°** (line-fitting) vs `5.42°` (4-point), ICC = `0.97`; Ngoại viện: MAE = `4.68°` | Dùng ảnh **CT** (tương phản xương cao, đắt tiền), chưa giải bài toán phim **X-quang 2D** có chồng lấp vai tại C7 |
| **Ran et al. (CSXA V3.0)** (`ran2024csxa`, *Sci. Data*) | 2024 | **4.963 ảnh X-quang cổ nghiêng công khai** | Bộ dữ liệu chuẩn 23 điểm chuẩn (4 bác sĩ kiểm tra chéo 3 vòng) + thuật toán tính 77 thông số | Cung cấp mốc chuẩn mở gồm 5 nhóm độ cong Modified Toyama & `pixel equivalent` | Bài báo chỉ công bố bộ dữ liệu & công thức hình học, **chưa xây dựng mô hình Deep Learning tự động định vị 23 điểm** |
| **Huang, Y.-Y. et al.** (`huang2025cervical`, *Diagnostics*) | 2025 | Ảnh X-quang cột sống cổ C2–C7 | **YOLOv8** phát hiện & phân đoạn đốt sống đo khoảng đĩa đệm/lỗ liên hợp | Độ chính xác định vị đốt `99.5%`, C7 `100%`, tốc độ **17.9 ms/ảnh** | Chỉ đo khoảng cách bằng bounding box/segmentation, **chưa định vị 23 điểm góc chính xác** và chưa tính góc Cobb C2–C7 |
| **Wang, S. et al.** (`wang2025sagittal`, *Eur. Spine J.*) | 2025 | 700 ảnh X-quang cổ (500 train, 100 internal, 100 external) | CNN định vị 34 điểm chuẩn đo 6 thông số mặt phẳng dọc | **MRE = 1.17 ± 1.14 mm**, SDR≤3mm `96.43%`, **C2–C7 Cobb MAE = 2.81°**, ICC = `0.983` | Tập dữ liệu nhỏ (700 ảnh, không công khai); CNN dự đoán điểm độc lập **chưa mô hình hóa đồ thị ràng buộc giải phẫu** |
| **Akre et al.** (`akre2026yolov12`, *Sci. Rep.*) | 2026 | X-quang sọ nghiêng 2D (cephalometric) | **YOLOv12** phát hiện điểm chuẩn giải phẫu | SDR≤1mm `53.47%`, **SDR≤2mm `80.57%`** | Chỉ dùng YOLO thuần 1 giai đoạn, chưa có tầng tinh chỉnh hình học đồ thị cho các điểm mờ |
| **Bansal, Kubíček & Garg** (`bansal2026controlled`, *PLOS ONE*) | 2026 | Tập ảnh cột sống gán 4 góc thân đốt sống | So sánh có kiểm soát **YOLOv8-Pose, YOLOv11-Pose, Detectron2** | **YOLOv11-Pose đạt cân bằng tốt nhất** giữa độ chính xác điểm mốc & tốc độ; Detectron2 chậm và hay trùng lặp box | Chỉ phát hiện rời từng thân đốt sống 4 góc, **chưa liên kết chuỗi C2–C7 bằng GCN** để đo góc Cobb |

---

## 2. Cơ sở Lý thuyết từ Các Công trình Nền tảng về Pose & Graph

1. **Định vị điểm mốc không dùng heatmap (Single-stage YOLO-Pose)**:
   - **Maji et al. (2022)** (`maji2022yolopose`) đề xuất **YOLO-Pose** tối ưu trực tiếp mất mát OKS (Object Keypoint Similarity) trong một lượt suy luận duy nhất, kết hợp ưu điểm của cả nhánh top-down và bottom-up. Nghiên cứu có kiểm soát của **Bansal et al. (2026)** (`bansal2026controlled`) chứng minh trên phim cột sống rằng **YOLO11-Pose** vượt trội hơn Keypoint R-CNN (Detectron2) về cả độ chính xác, tốc độ và không bị dự đoán trùng lặp, đồng thời cân bằng tốt hơn YOLOv8-Pose.
2. **Tinh chỉnh tọa độ điểm mốc bằng Mô hình Đồ thị & GCN**:
   - **Tompson et al. (2014)** (`tompson2014joint`) đặt nền móng kết hợp CNN với mô hình đồ thị để khai thác ràng buộc hình học giữa các khớp giải phẫu.
   - **Kipf & Welling (2017)** (`kipf2017gcn`) chuẩn hóa phép tích chập đồ thị phổ bậc nhất $\tilde{D}^{-1/2}\tilde{A}\tilde{D}^{-1/2} H W$ có độ phức tạp tuyến tính theo số cạnh.
   - **Wang, J. et al. (2020)** (**Graph-PCNN**, `wang2020graphpcnn`) khẳng định nguyên lý hai giai đoạn: *định vị sơ bộ bằng mạng thị giác, sau đó tinh chỉnh chính xác bằng mạng đồ thị khai thác quan hệ giữa các điểm chuẩn*.
   - Trong ảnh X-quang y khoa nhiễu cao, **Huang, L. et al. (2022)** (`huang2022stent`) chứng minh **GCN** giúp ổn định định vị điểm mốc vượt trội trên phim X-quang độ tương phản thấp.

---

## 3. Khoảng trống Nghiên cứu (Research Gap) & Đóng góp của Đề tài

Từ phân tích định lượng trên, có **3 khoảng trống nghiên cứu rõ rệt**:
1. **Thiếu mô hình định vị chuẩn hóa trên bộ dữ liệu mở quy mô lớn CSXA V3.0 (4.963 ảnh)**: Phần lớn nghiên cứu đo góc C2–C7 trước đây (`fujimori2022lordosis`, `wang2025sagittal`) dùng dữ liệu nội bộ không công khai, gây khó khăn cho tái lập và so sánh công bằng.
2. **YOLO-Pose thuần thiếu ràng buộc hình học giải phẫu toàn cục**: Dù `bansal2026controlled` và `huang2025cervical` khẳng định ưu thế tốc độ và độ chính xác của họ YOLO trên cột sống, đầu ra keypoint của YOLO dự đoán tương đối độc lập — dễ bị lệch ở các ca thoái hóa, biến dạng mạnh hoặc **đốt sống C7 bị vai che khuất** (ảnh hưởng trực tiếp đến góc Cobb C2–C7).
3. **Thiếu cơ chế tối ưu trực tiếp góc lâm sàng & cảnh báo an toàn**: Như `fujimori2022lordosis` đã chỉ ra, các mô hình AI thường gặp sai số lớn ở ca biến dạng hiếm gặp nhưng chưa có cơ chế tự cảnh báo ca độ tin cậy thấp cho bác sĩ.

**Đóng góp khoa học của đề tài**:
- Xây dựng khung lai **YOLO11-Pose–GCN** đầu tiên kết hợp sức mạnh tốc độ/định vị của YOLO11-Pose với **Đồ thị Giải phẫu 23 nút (`full_anatomical`)** mã hóa cả hình học cứng nội thân đốt sống (4 cạnh + 2 đường chéo) lẫn liên kết đĩa đệm liên đốt C2–C7.
- Đề xuất hàm mất mát **Geometric Refinement Loss** (Wing Loss `feng2018wing` + bảo toàn độ dài cạnh thân đốt + ràng buộc trực tiếp góc Cobb C2–C7) và kỹ thuật tăng cường nhiễu **không rò rỉ tập validation** (`augment_train_with_leakfree_noise`).
- Tích hợp **cờ an toàn lâm sàng (`clinical_review_flag`)** theo dõi trực tiếp độ tin cậy của 4 điểm tạo góc Cobb (C2 & C7) và đánh giá nghiêm ngặt bằng **ICC(2,1), Bland–Altman, Paired Wilcoxon test** trên tập Test khóa của **CSXA V3.0**.

---

## 4. Tuyên bố Đạo đức Nghiên cứu & Bản quyền Dữ liệu (Ethics & Data Governance)

Nghiên cứu này sử dụng hoàn toàn dữ liệu thứ cấp công khai từ bộ **Cervical Spine X-ray Atlas (CSXA) V3.0** (`ran2024csxa`, `ran2024csxa_dataset`):
- **Phê duyệt y đức gốc**: Hội đồng Đạo đức Bệnh viện Đông Trực Môn – Đại học Trung y dược Bắc Kinh (*Ethics Committee of Dongzhimen Hospital, Beijing University of Chinese Medicine*, mã phê duyệt: **`2024DZMEC-126`**), được miễn trừ phiếu đồng thuận cá nhân do nghiên cứu hồi cứu trên ảnh đã ẩn danh.
- **Bảo mật thông tin bệnh nhân**: Toàn bộ thông tin định danh cá nhân đã được loại bỏ trước khi công bố (chỉ giữ giới tính và tuổi dưới dạng mã 7 chữ số).
- **Giấy phép sử dụng**: Phát hành mở theo giấy phép **Creative Commons Attribution 4.0 International (CC BY 4.0)**, cho phép sử dụng hợp pháp cho mục đích nghiên cứu khoa học có trích dẫn nguồn đầy đủ.
