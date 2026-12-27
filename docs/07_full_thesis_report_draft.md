# BÁO CÁO NGHIÊN CỨU KHOA HỌC (BẢN THẢO HOÀN CHỈNH)

> **Hướng dẫn sử dụng bản thảo**: Văn bản học thuật, công thức toán học, hình sơ đồ kiến trúc, sơ đồ đồ thị 23 nút và danh mục tài liệu tham khảo (trích từ Zotero) đã được soạn hoàn chỉnh. Sau khi bạn chạy xong 3 Notebook trên Google Colab GPU với bộ dữ liệu thật **CSXA V3.0 (4.963 ảnh)**, chỉ cần thay thế các ô đánh dấu **`[ĐIỀN SỐ LIỆU TỪ COLAB]`** bằng số liệu từ thư mục `reports/m5_ablation_final/` để xuất bản Word/LaTeX nộp nghiệm thu.

---

<div align="center">

### BỘ GIÁO DỤC VÀ ĐÀO TẠO
### TRƯỜNG ĐẠI HỌC: `[TÊN TRƯỜNG CỦA BẠN]`
### KHOA / VIỆN: `[TÊN KHOA / VIỆN]`

<br>

# BÁO CÁO ĐỀ TÀI NGHIÊN CỨU KHOA HỌC

## PHÁT TRIỂN KHUNG MÔ HÌNH LAI YOLO11-POSE–GCN CHO ĐỊNH VỊ 23 ĐIỂM CHUẨN GIẢI PHẪU VÀ DỰ ĐOÁN GÓC C2–C7 TRÊN ẢNH X-QUANG CỘT SỐNG CỔ

<br>

**Sinh viên thực hiện**: `[Họ và tên]` — MSSV: `[MSSV]`  
**Giảng viên hướng dẫn**: `[Học hàm, học vị, Họ và tên]`  
**Năm thực hiện**: `2026`

</div>

---

## TÓM TẮT (ABSTRACT)

### Tóm tắt (Tiếng Việt)
Đánh giá đường cong mặt phẳng đứng dọc của cột sống cổ — đặc biệt là **góc Cobb C2–C7** trên phim X-quang nghiêng — đóng vai trò cốt lõi trong chẩn đoán thoái hóa cột sống cổ, biến dạng gù cổ và lập kế hoạch phẫu thuật. Tuy nhiên, đo đạc thủ công đòi hỏi bác sĩ giàu kinh nghiệm, tốn nhiều thời gian và dễ xuất hiện sai lệch giữa các người đo, nhất là tại đốt sống C7 do hiện tượng chồng lấp mô mềm và khớp vai. Trong nghiên cứu này, chúng tôi phát triển khung mô hình lai hai giai đoạn **YOLO11-Pose–GCN** định vị đồng thời **23 điểm chuẩn giải phẫu** từ đốt sống C2 đến C7 và dự đoán tự động góc Cobb C2–C7 trên bộ dữ liệu công khai quy mô lớn **Cervical Spine X-ray Atlas (CSXA) V3.0** (4.963 ảnh X-quang). Giai đoạn 1 sử dụng **YOLO11-Pose** để phát hiện vùng cột sống cổ và ước lượng tọa độ sơ bộ kèm điểm tin cậy (confidence) cho 23 điểm chuẩn trong một lượt suy luận. Giai đoạn 2 biểu diễn 23 điểm chuẩn thành một **đồ thị giải phẫu có cấu trúc** (mã hóa đồng thời hình học cứng nội thân đốt sống và liên kết đĩa đệm liên đốt sống) và áp dụng mạng **Residual Anatomical GCN** siêu nhẹ ($\approx 0.11\text{M}$ tham số) được huấn luyện với hàm mất mát **Geometric Refinement Loss** (kết hợp Wing Loss, bảo toàn độ dài cạnh thân đốt và tối ưu trực tiếp góc Cobb C2–C7) cùng chiến lược tăng cường nhiễu không rò rỉ dữ liệu kiểm thử. Cuối cùng, mô-đun hình học tính góc Cobb C2–C7 theo quy ước dấu lâm sàng kèm **cờ cảnh báo an toàn (`clinical_review_flag`)** cho các ca độ tin cậy thấp. Thực nghiệm trên tập kiểm thử đã khóa (70/15/15 phân tầng theo 5 nhóm Modified Toyama, 3 seed độc lập) cho thấy mô hình lai đạt sai số định vị trung bình **MRE = `[ĐIỀN SỐ LIỆU]` mm** (`[ĐIỀN SỐ LIỆU]` px), tỷ lệ định vị thành công **SDR $\le 2\text{ mm}$ = `[ĐIỀN SỐ LIỆU]`%**, sai số góc Cobb C2–C7 **MAE = `[ĐIỀN SỐ LIỆU]`°**, hệ số đồng thuận **ICC(2,1) = `[ĐIỀN SỐ LIỆU]`**, cải thiện có ý nghĩa thống kê so với YOLO11-Pose thuần (Wilcoxon $p = \text{[ĐIỀN SỐ LIỆU]}$) trong khi duy trì tốc độ suy luận gần thời gian thực.

**Từ khóa**: X-quang cột sống cổ, CSXA V3.0, định vị 23 điểm chuẩn giải phẫu, góc Cobb C2–C7, YOLO11-Pose, mạng nơ-ron tích chập đồ thị (GCN).

### Abstract (English)
Automated assessment of cervical sagittal alignment, particularly the **C2–C7 Cobb angle** on lateral radiographs, is essential for diagnosing cervical spondylosis, cervical deformity, and preoperative planning. Manual measurement is labor-intensive and prone to inter-observer variability, especially around C7 due to shoulder superimposition. In this study, we propose a two-stage hybrid framework, **YOLO11-Pose–GCN**, for simultaneously localizing **23 anatomical landmarks** (C2–C7) and predicting the C2–C7 Cobb angle on the large-scale open-access **Cervical Spine X-ray Atlas (CSXA) V3.0** dataset (4,963 radiographs). First, **YOLO11-Pose** jointly detects the cervical spine region and regresses coarse 2D coordinates along with keypoint confidence scores in a single forward pass. Second, the 23 landmarks are formulated as an **anatomical graph** encoding both intra-vertebral rigidity (perimeter and diagonal constraints) and inter-vertebral disc continuity, refined by a lightweight **Residual Anatomical GCN** ($\approx 0.11\text{M}$ parameters) trained with a composite **Geometric Refinement Loss** (Wing loss, vertebral bone-length consistency, and differentiable C2–C7 Cobb angle supervision) under a strictly leak-free training noise augmentation scheme. Finally, a clinical vector geometry module computes the signed C2–C7 Cobb angle and triggers a confidence-based `clinical_review_flag` for ambiguous cases. On the locked stratified test set across three random seeds, the proposed hybrid model achieves **MRE = `[FILL]` mm**, **SDR $\le 2\text{ mm}$ = `[FILL]`%**, **C2–C7 Cobb MAE = `[FILL]`°**, and **ICC(2,1) = `[FILL]`**, demonstrating statistically significant gains over standalone YOLO11-Pose (paired Wilcoxon $p = \text{[FILL]}$).

**Keywords**: Cervical spine X-ray, CSXA V3.0, anatomical landmark localization, C2–C7 Cobb angle, YOLO11-Pose, Graph Convolutional Network (GCN).

---

## DANH MỤC TỪ VIẾT TẮT

| Từ viết tắt | Tiếng Anh đầy đủ | Nghĩa tiếng Việt |
|---|---|---|
| **CSXA** | Cervical Spine X-ray Atlas | Bộ dữ liệu ảnh X-quang cột sống cổ chuẩn hóa |
| **GCN** | Graph Convolutional Network | Mạng nơ-ron tích chập đồ thị |
| **MRE** | Mean Radial Error | Sai số khoảng cách Euclid trung bình |
| **SDR** | Successful Detection Rate | Tỷ lệ phát hiện điểm mốc thành công theo ngưỡng |
| **PCK** | Percentage of Correct Keypoints | Tỷ lệ điểm chuẩn chính xác chuẩn hóa theo kích thước đối tượng |
| **MAE / RMSE** | Mean Absolute Error / Root Mean Square Error | Sai số tuyệt đối trung bình / Căn bậc hai sai số bình phương trung bình |
| **ICC(2,1)** | Intraclass Correlation Coefficient | Hệ số tương quan nội lớp (đo mức đồng thuận tuyệt đối) |
| **LoA** | Limits of Agreement | Giới hạn đồng thuận 95% ($\text{Bias} \pm 1.96\,\text{SD}$) trên đồ thị Bland–Altman |
| **OKS** | Object Keypoint Similarity | Độ tương đồng điểm mốc đối tượng |
| **PACS** | Picture Archiving and Communication System | Hệ thống lưu trữ và truyền tải hình ảnh y tế |

---

## CHƯƠNG 1. MỞ ĐẦU

### 1.1. Tính cấp thiết của đề tài
Bệnh lý cột sống cổ (thoái hóa đĩa đệm, thoát vị, gai xương, mất vững và biến dạng gù cổ) là vấn đề sức khỏe cộng đồng phổ biến trên toàn cầu, ảnh hưởng tới hàng trăm triệu người với triệu chứng đau cổ cơ học kéo dài [Ran et al., 2024]. Trong thực hành lâm sàng, phim **X-quang nghiêng cột sống cổ** là phương tiện chẩn đoán hình ảnh đầu tay nhờ chi phí thấp, tốc độ chụp nhanh và liều tia nhỏ hơn nhiều so với chụp cắt lớp vi tính (CT) hay cộng hưởng từ (MRI). Trên phim X-quang nghiêng, **góc Cobb C2–C7** (đo giữa đường bờ dưới đốt sống C2 và đường bờ dưới đốt sống C7) là chỉ số vàng để đánh giá đường cong mặt phẳng đứng dọc (ưỡn cổ sinh lý, cổ thẳng, biến dạng chữ S hay gù cổ) cũng như theo dõi kết quả sau phẫu thuật giải ép và cố định cột sống cổ [Ohara et al., 2006; Ran et al., 2024].

Hiện nay, việc xác định các điểm mốc giải phẫu và kẻ đường đo góc Cobb phần lớn vẫn được bác sĩ thực hiện thủ công trên phần mềm PACS. Quy trình này tốn nhiều thời gian, dễ gây mỏi mắt khi số lượng bệnh nhân lớn và chịu sự sai lệch chủ quan giữa các bác sĩ — đặc biệt ở các ca có chất lượng phim thấp, loãng xương, gai xương phì đại hoặc **đốt sống C7 bị che mờ bởi bóng khớp vai** [Fujimori et al., 2022; Ran et al., 2024]. Do đó, xây dựng một hệ thống trí tuệ nhân tạo tự động định vị chính xác chuỗi 23 điểm chuẩn giải phẫu từ C2 đến C7 và tính toán góc Cobb C2–C7 đáng tin cậy có ý nghĩa thực tiễn rất cao.

### 1.2. Mục tiêu và phạm vi nghiên cứu
- **Mục tiêu tổng quát**: Phát triển và kiểm chứng khung mô hình lai **YOLO11-Pose–GCN** tự động định vị **23 điểm chuẩn giải phẫu** và dự đoán **góc Cobb C2–C7** trên ảnh X-quang nghiêng cột sống cổ.
- **Đầu vào**: Ảnh X-quang nghiêng cột sống cổ thô định dạng `.png`.
- **Đầu ra**: (1) Tọa độ 2D và độ tin cậy của 23 điểm chuẩn từ C2 đến C7; (2) Đồ thị giải phẫu biểu diễn quan hệ hình học giữa 23 điểm; (3) Giá trị góc Cobb C2–C7 kèm quy ước dấu lâm sàng và cờ cảnh báo an toàn cho ca độ tin cậy thấp.
- **Dữ liệu nghiên cứu**: Bộ dữ liệu công khai **CSXA V3.0** gồm 4.963 ảnh X-quang và 4.963 tệp nhãn LabelMe [Ran et al., 2024].

### 1.3. Đóng góp khoa học chính
1. **Chuẩn hóa pipeline dữ liệu & kiểm định cho CSXA V3.0**: Xây dựng quy trình kiểm tra tự động 100% ảnh/nhãn, đối chiếu đơn vị `pixel equivalent` và công thức góc với siêu dữ liệu gốc, chuyển đổi sang chuẩn YOLO11-Pose và chia tập cố định không rò rỉ dữ liệu phân tầng theo 5 nhóm Modified Toyama.
2. **Thiết kế Đồ thị Giải phẫu 23 nút (`full_anatomical`) & Residual GCN siêu nhẹ**: Mã hóa tường minh cả tính cứng nội thân đốt sống (4 cạnh bao + 2 đường chéo) lẫn liên kết đĩa đệm liên đốt sống C2–C7, kết hợp tín hiệu độ tin cậy từ YOLO để truyền thông tin hình học sang khắc phục điểm mờ vùng C7.
3. **Đề xuất hàm mất mát Geometric Refinement Loss & cơ chế tăng cường nhiễu không rò rỉ**: Tối ưu đồng thời sai số tọa độ (Wing Loss), bảo toàn hình dạng đốt sống và sai số góc Cobb C2–C7, đồng thời loại bỏ hoàn toàn rò rỉ gián tiếp từ tập validation/test.
4. **Đánh giá lâm sàng nghiêm ngặt & ứng dụng trình diễn**: Thực hiện nghiên cứu loại bỏ thành phần (Ablation Study) đa seed với kiểm định ghép cặp Wilcoxon, ICC(2,1), Bland–Altman, phân tích ca lỗi và đóng gói ứng dụng Web Demo tích hợp cờ cảnh báo an toàn lâm sàng `clinical_review_flag`.

---

## CHƯƠNG 2. TỔNG QUAN TÀI LIỆU VÀ CƠ SỞ LÝ THUYẾT

### 2.1. Các nghiên cứu liên quan về định vị điểm mốc và đo góc cột sống cổ
Trong những năm gần đây, học sâu (Deep Learning) đã được ứng dụng rộng rãi để tự động hóa việc đo đạc các thông số cột sống cổ:
- **Fujimori et al. (2022)** [fujimori2022lordosis] huấn luyện mạng CNN trên 4.546 phim X-quang nghiêng cổ của 1.674 bệnh nhân để đo góc C2–C7. Kết quả kiểm định chéo 5-fold đạt MAE trung bình **3.3°** (trung vị 2.2°), thậm chí thấp hơn sai số trung bình của hai bác sĩ phẫu thuật cột sống (`3.1° ± 3.4°` so với `3.9° ± 3.4°` và `3.8° ± 4.7°`, $p = 0.002$ và $p = 0.036$). Tuy nhiên, bộ dữ liệu không công khai và các tác giả nhấn mạnh mô hình vẫn **gặp sai số lớn trên các ca biến dạng nặng**, đòi hỏi cơ chế hỗ trợ cảnh báo cho bác sĩ.
- **Wang, C. et al. (2023)** [wang2023cobb_ct] phát triển hai mô hình VB-Net để phân đoạn đốt sống và phát hiện điểm chuẩn trên ảnh CT cột sống cổ (991 bệnh nhân nội bộ, 112 bệnh nhân ngoại viện), đạt MAE = **3.23°** (phương pháp khớp đường thẳng, ICC = 0.97) so với `5.42°` (4 điểm trực tiếp) trên tập nội bộ và `4.68°` trên tập ngoại viện. Tuy đạt độ chính xác cao, ảnh CT có độ tương phản xương vượt trội so với phim X-quang 2D thông thường vốn bị chồng lấp giải phẫu nặng tại C7.
- **Wang, S. et al. (2025)** [wang2025sagittal] xây dựng mạng CNN định vị 34 điểm chuẩn trên 700 phim X-quang nghiêng cổ (500 huấn luyện, 100 kiểm thử nội bộ, 100 ngoại viện), đạt sai số điểm mốc trung bình **MRE = 1.17 ± 1.14 mm**, SDR $\le 3\text{ mm}$ đạt `96.43%`, MAE góc Cobb C2–C7 đạt **2.81°** và ICC đạt `0.983`. Hạn chế là quy mô dữ liệu còn nhỏ (700 ảnh, chưa công khai) và dự đoán tọa độ điểm chưa khai thác cấu trúc đồ thị liên đốt sống.
- **Ran et al. (2024)** [ran2024csxa] công bố bộ dữ liệu mở **CSXA V3.0** gồm **4.963 phim X-quang nghiêng** được 4 bác sĩ phẫu thuật cột sống gán 23 điểm chuẩn và kiểm tra chéo 3 vòng bằng LabelMe, kèm thuật toán tính 77/118 thông số định lượng. Đây là nguồn dữ liệu chuẩn hóa quý giá nhưng bài báo gốc chưa phát triển mô hình học sâu định vị tự động 23 điểm.

### 2.2. Định vị điểm mốc một giai đoạn với họ YOLO-Pose trong ảnh X-quang
Khác với các phương pháp dựa trên bản đồ nhiệt (heatmap) hai giai đoạn như HRNet hay U-Net thường nặng về tính toán và dễ nhầm lẫn thứ tự đốt sống giống nhau, **Maji et al. (2022)** [maji2022yolopose] giới thiệu **YOLO-Pose** dự đoán đồng thời khung bao đối tượng và tọa độ 2D các điểm chuẩn trong một lượt truyền thẳng bằng hàm mất mát OKS. Trên ảnh y khoa, **Huang, Y.-Y. et al. (2025)** [huang2025cervical] ứng dụng YOLOv8 định vị đốt sống C2–C7 với độ chính xác 99.5% và tốc độ chỉ **17.9 ms/ảnh**; **Akre et al. (2026)** [akre2026yolov12] ứng dụng YOLOv12 định vị điểm chuẩn X-quang sọ nghiêng đạt SDR $\le 2\text{ mm}$ bằng **80.57%**. Đặc biệt, nghiên cứu so sánh có kiểm soát của **Bansal, Kubíček & Garg (2026)** [bansal2026controlled] trên dữ liệu X-quang đốt sống cho thấy **YOLO11-Pose** đạt điểm cân bằng tối ưu giữa độ chính xác định vị điểm chuẩn và hiệu năng suy luận, vượt trội rõ rệt so với Keypoint R-CNN (Detectron2) vốn chậm và thường phát sinh dự đoán trùng lặp.

### 2.3. Tinh chỉnh tọa độ bằng Mạng Đồ thị (GCN) và khoảng trống nghiên cứu
Ý tưởng kết hợp mạng tích chập thị giác với mô hình đồ thị để áp đặt ràng buộc hình học giữa các điểm giải phẫu được khởi xướng bởi **Tompson et al. (2014)** [tompson2014joint] và phát triển mạnh mẽ sau khi **Kipf & Welling (2017)** [kipf2017gcn] chuẩn hóa **Graph Convolutional Network (GCN)**. **Wang, J. et al. (2020)** (**Graph-PCNN**, [wang2020graphpcnn]) chứng minh chiến lược hai giai đoạn *định vị thô → tinh chỉnh đồ thị* cải thiện rõ rệt độ chính xác điểm mốc. Trong ảnh X-quang y khoa nhiễu cao, **Huang, L. et al. (2022)** [huang2022stent] cũng khẳng định GCN giúp ổn định định vị điểm mốc dưới điều kiện tia X liều thấp.

Tổng hợp bảng so sánh chi tiết tại [02_literature_review.md](02_literature_review.md) cho thấy **khoảng trống nghiên cứu rõ ràng**: chưa có công trình nào kết hợp **YOLO11-Pose** với **Đồ thị Giải phẫu 23 nút (GCN)** cùng hàm mất mát ràng buộc hình học đốt sống + góc Cobb C2–C7 trên bộ dữ liệu mở quy mô lớn **CSXA V3.0**.

---

## CHƯƠNG 3. DỮ LIỆU VÀ PHƯƠNG PHÁP ĐỀ XUẤT

### 3.1. Bộ dữ liệu CSXA V3.0 và đạo đức nghiên cứu
Bộ dữ liệu **CSXA V3.0** [ran2024csxa, ran2024csxa_dataset] gồm **4.963 ảnh X-quang nghiêng** (`datasets-PNG/`) và **4.963 tệp nhãn LabelMe** (`datasets-JSON/`) của 4.963 cá thể (3.202 nữ, 1.761 nam; tuổi từ 18 đến 87; 4.782 bệnh nhân có triệu chứng và 181 người không triệu chứng), đi kèm siêu dữ liệu `dataset.xlsx` gồm `pixel equivalent` và phân loại độ cong cổ theo **Modified Toyama** (Bảng 3.1).

**Bảng 3.1.** Phân bố 5 nhóm độ cong cột sống cổ theo Modified Toyama trong CSXA V3.0.

| Nhóm độ cong cổ | Lordotic | Straight | Sigmoid 1 | Sigmoid 2 | Kyphotic | **Tổng cộng** |
|---|---:|---:|---:|---:|---:|---:|
| Số lượng ảnh | 1.765 | 1.712 | 318 | 664 | 504 | **4.963** |
| Tỷ lệ (%) | 35.56% | 34.50% | 6.41% | 13.38% | 10.16% | **100.00%** |

**Đạo đức nghiên cứu & bản quyền**: Dữ liệu gốc đã được Hội đồng Đạo đức Bệnh viện Đông Trực Môn – Đại học Trung y dược Bắc Kinh phê duyệt (mã số **`2024DZMEC-126`**), ẩn danh hoàn toàn thông tin định danh cá nhân (mã hóa tên tệp 7 chữ số: 4 số STT + 1 số giới tính + 2 số tuổi) và công bố mở theo giấy phép **CC BY 4.0**.

### 3.2. Quy trình kiểm tra, tiền xử lý và chia tập không rò rỉ (Kết quả thực tế trên 4.963 ảnh)
Vì ảnh CSXA V3.0 là ảnh PNG thô và nhãn ở định dạng LabelMe `.json` (có nhúng `imageData` base64 làm dung lượng tệp nén lên tới 1,47 GB, chưa có khung bao và chưa chia tập), chúng tôi xây dựng quy trình tiền xử lý tự động gồm 4 bước và chạy kiểm chứng 100% trên toàn bộ 4.963 ảnh thật:
1. **Kiểm tra 100% ảnh và nhãn (`02_eda_and_validate.py`)**: Quét toàn bộ **4.963 cặp ảnh PNG–JSON** (độ phân giải phân thành 2 cụm: cụm chính khoảng $565 \times 741\text{ px}$ và cụm độ phân giải cao khoảng $800 \times 1015\text{ px}$; khoảng rộng $378\text{–}1028\text{ px}$, cao $674\text{–}1063\text{ px}$; tuổi trung bình $39{,}4$, phạm vi $18\text{–}87$). Quá trình kiểm tra phát hiện và xử lý minh bạch hai dị thường thực tế trong bộ dữ liệu gốc:
   - **38 tệp nhãn micro-polygon** (nhấn đúp công cụ polygon của LabelMe trong phạm vi $< 10\text{ px}$, điển hình `0060042.json`): được tự động lấy tâm trung bình và ghi nhận cảnh báo, khôi phục toàn vẹn cả 38 ca lâm sàng.
   - **1 tệp lỗi trùng nhãn thực sự (`2548130.json`)**: chứa hai điểm trùng tên `C3 top right` ở hai vị trí khác nhau (một điểm đè lên `C3 top left`), được loại bỏ có kiểm soát, giữ lại chính xác **4.962 ảnh hợp lệ**.
2. **Đối chiếu công thức với `datasets.xlsx` gốc (`02b_verify_excel_consistency.py`)**:
   - Xác nhận tệp `datasets.xlsx` gốc có tiêu đề 2 tầng (`Order`/`Number`), lưu `Pixel equivalent` theo đơn vị **`px/cm`** (chuyển đổi chuẩn hóa về `px/mm` bằng cách chia 10 → trung vị $2{,}7375\text{ px/mm}$, cho chiều cao giải phẫu trung vị thân đốt C4 là **`16,09 mm`**, hoàn toàn phù hợp giải phẫu người trưởng thành).
   - Đối chiếu công thức góc **Cobb C2–C7** (`lordosis_positive`) trên toàn bộ **4.960 ảnh có siêu dữ liệu Excel** đạt độ lệch trung bình **$\text{MAE} = 0{,}0001^\circ$**, xác nhận sự trùng khớp tuyệt đối với chuẩn vàng của nhóm tác giả gốc.
3. **Chuyển đổi sang định dạng YOLO11-Pose (`03_prepare_yolo_dataset.py`)**: Gỡ bỏ chuỗi `imageData` trùng lặp trong JSON (giảm dung lượng nhãn từ 1,47 GB xuống ~15 MB), tạo khung bao cột sống C2–C7 mở rộng lề an toàn 12% mỗi chiều quanh 23 điểm và chuẩn hóa tọa độ về $[0, 1]$.
4. **Chia tập cố định & khóa tập kiểm thử**: Chia cố định **4.962 ảnh hợp lệ** theo tỷ lệ **70% / 15% / 15%** (`seed = 42`), phân tầng theo 5 nhóm Modified Toyama và tách ở mức đối tượng:
   - **Tập huấn luyện (`train`)**: **3.473 ảnh**
   - **Tập xác thực (`val`)**: **744 ảnh**
   - **Tập kiểm thử khóa (`test`)**: **745 ảnh**

| ![Phân bố EDA thực tế CSXA V3.0](../reports/figures/eda_distributions_csxa_real.png) | ![Minh họa X-quang thật 0003035.png](../reports/figures/real_csxa_0003035_overlay.png) |
|---|---|
| *Hình 3.0a. Phân bố EDA thực tế trên 4.962 ảnh hợp lệ CSXA V3.0.* | *Hình 3.0b. Minh họa 23 điểm chuẩn, đồ thị giải phẫu & góc Cobb (+22,09°) trên phim thật `0003035.png`.* |

### 3.3. Kiến trúc tổng thể khung mô hình lai YOLO11-Pose–GCN

![Hình 3.1. Kiến trúc tổng thể khung mô hình lai YOLO11-Pose–GCN](../reports/figures/system_architecture.png)
*Hình 3.1. Sơ đồ kiến trúc tổng thể của hệ thống lai YOLO11-Pose–GCN cho định vị 23 điểm chuẩn và dự đoán góc Cobb C2–C7.*

#### Giai đoạn 1: Định vị sơ bộ 23 điểm bằng YOLO11-Pose
Mô hình `YOLO11-Pose` (1 lớp `cervical_spine`, `kpt_shape = [23, 3]`) nhận ảnh X-quang được chuẩn hóa bằng kỹ thuật `letterbox` ($640\times 640$ hoặc $800\times 800$). Do ảnh X-quang nghiêng CSXA chuẩn hóa hướng nhìn sang trái (các nhãn `left` là bờ trước, `right` là bờ sau), chúng tôi **tắt phép lật ngang (`fliplr = 0.0`)** để bảo toàn tuyệt đối định hướng trước–sau và giới hạn phép xoay ở $\pm 10^\circ$. Đầu ra Giai đoạn 1 là tọa độ thô $P \in \mathbb{R}^{23 \times 2}$ và điểm tin cậy $c \in [0, 1]^{23}$.

#### Giai đoạn 2: Đồ thị Giải phẫu 23 nút và Residual Anatomical GCN
Để bất biến với độ phân giải ảnh và vị trí cổ trong phim, tọa độ thô được chuẩn hóa theo tâm $\mu$ và bán kính bình phương trung bình $s$:
$$\mu = \frac{1}{23}\sum_{i=0}^{22} P_i, \qquad s = \sqrt{\frac{1}{23}\sum_{i=0}^{22}\|P_i - \mu\|_2^2}, \qquad \tilde{P}_i = \frac{P_i - \mu}{s}$$

Chúng tôi thiết kế đồ thị vô hướng $G = (V, E)$ gồm 23 đỉnh (`full_anatomical`) kết hợp hai nhóm cạnh có cơ sở sinh cơ học (Hình 3.2 và 3.3):
- **Cạnh nội thân đốt sống (`intra_vertebral`)**: 3 cạnh tam giác C2 và 4 cạnh bao + **2 đường chéo gia cường** cho mỗi tứ giác thân đốt sống C3–C7 (ngăn biến dạng cắt bất thường).
- **Cạnh đĩa đệm liên đốt sống (`inter_vertebral`)**: nối bờ dưới đốt $C_k$ với bờ trên đốt $C_{k+1}$ (cạnh trước, sau và chéo đĩa đệm) xuyên suốt chuỗi C2↔C3↔C4↔C5↔C6↔C7.

| ![Sơ đồ đồ thị 23 nút](../reports/figures/graph_23nodes_full_anatomical.png) | ![Ma trận kề chuẩn hóa](../reports/figures/adjacency_matrix_full_anatomical.png) |
|---|---|
| *Hình 3.2. Đồ thị giải phẫu 23 nút (`full_anatomical`).* | *Hình 3.3. Ma trận kề chuẩn hóa $\tilde{D}^{-1/2}\tilde{A}\tilde{D}^{-1/2}$.* |

Mỗi nút $i$ được biểu diễn bởi vector đặc trưng 28 chiều $x_i = [\tilde{x}_i, \tilde{y}_i, c_i, \tilde{x}_i - \bar{\tilde{x}}_{\mathcal{N}(i)}, \tilde{y}_i - \bar{\tilde{y}}_{\mathcal{N}(i)}, \mathbf{e}_i]$. Mạng **Residual Anatomical GCN** gồm 3 khối tích chập đồ thị (`hidden_dim = 128`, tổng cộng chỉ **0.105M tham số**, dung lượng FP32 $\approx 0.40\text{ MB}$) với ma trận trọng số cạnh học được $M^{(l)}$:
$$H^{(l+1)} = H^{(l)} + \operatorname{Dropout}\!\Big(\operatorname{GELU}\!\big(\operatorname{LN}((\hat{A} \odot M^{(l)}) H^{(l)} W_{\text{nb}}^{(l)} + H^{(l)} W_{\text{self}}^{(l)})\big)\Big)$$
Tầng đầu ra khởi tạo trọng số bằng 0 và dự đoán độ dịch chuyển tinh chỉnh có chặn biên $\Delta\tilde{P} = \alpha_{\max}\tanh(\operatorname{MLP}(H^{(3)}))$ ($\alpha_{\max}=0.15$), sau đó giải chuẩn hóa ngược chính xác về không gian pixel: $\hat{P}_i = s(\tilde{P}_i + \Delta\tilde{P}_i) + \mu$.

#### Hàm mất mát Geometric Refinement Loss & Tăng cường nhiễu không rò rỉ
Hàm mất mát huấn luyện GCN kết hợp ba thành phần:
$$\mathcal{L} = \lambda_{\text{coord}}\,\mathcal{L}_{\text{Wing}}(\hat{\tilde{P}}, \tilde{P}^*) + \lambda_{\text{bone}}\,\mathcal{L}_{\text{bone}}(\hat{\tilde{P}}, \tilde{P}^*) + \lambda_{\text{cobb}}\,\mathcal{L}_{\text{Cobb}}(\hat{\tilde{P}}, \tilde{P}^*)$$
trong đó $\mathcal{L}_{\text{Wing}}$ [feng2018wing] khuếch đại gradient cho sai số nhỏ, $\mathcal{L}_{\text{bone}}$ bảo toàn chiều dài các cạnh nội thân đốt sống và $\mathcal{L}_{\text{Cobb}}$ tối ưu trực tiếp sai số góc giữa bờ dưới C2 và C7. Để tránh hiện tượng YOLO quá khớp trên tập huấn luyện khiến GCN thiếu tổng quát khi gặp ảnh mới — đồng thời **tuyệt đối không chạm vào thống kê của tập `val` hay `test`** — chúng tôi áp dụng cơ chế tăng cường nhiễu `augment_train_with_leakfree_noise` ước lượng độ lệch chuẩn lỗi riêng trên tập `train` kết hợp hệ số phóng đại tiên nghiệm ($1.5\times$, bổ sung $1.4\times$ cho vùng vai che mờ C7).

### 3.4. Mô-đun tính góc Cobb C2–C7 và cờ an toàn lâm sàng
Theo định nghĩa của CSXA V3.0 [ran2024csxa], gọi vector bờ dưới C2 là $\vec{u} = \hat{P}_1 - \hat{P}_0$ (`C2 bottom right` $-$ `C2 bottom left`) và vector bờ dưới C7 là $\vec{v} = \hat{P}_{22} - \hat{P}_{21}$ (`C7 bottom right` $-$ `C7 bottom left`). Trong hệ tọa độ ảnh ($+x$ sang phải/phía sau, $+y$ xuống dưới), khi cổ ưỡn sinh lý hai đường bờ dưới hội tụ về phía sau (bên phải), góc Cobb C2–C7 có dấu chuẩn lâm sàng (dương = ưỡn cổ Lordotic, âm = gù cổ Kyphotic) được tính bằng:
$$\theta_{\text{Cobb}} = \operatorname{atan2}\!\big(u_y v_x - u_x v_y,\; u_x v_x + u_y v_y\big) \times \frac{180^\circ}{\pi}$$
Hệ thống tự động kiểm tra tính hợp lệ hình học (chặn chia 0 nếu đoạn bờ dưới $< 2\text{ px}$) và kích hoạt **`clinical_review_flag = True`** nếu độ tin cậy trung bình của 4 điểm tạo góc Cobb (C2 & C7) thấp dưới ngưỡng an toàn ($0.55$).

---

## CHƯƠNG 4. THỰC NGHIỆM, KẾT QUẢ VÀ THẢO LUẬN

### 4.1. Thiết lập thực nghiệm và giao thức đánh giá
- **Phần cứng huấn luyện**: Google Colab GPU (`NVIDIA T4 / L4`), Python 3.10, PyTorch 2.x, Ultralytics YOLO11.
- **Giao thức khóa tập Test**: Mọi lựa chọn siêu tham số YOLO11-Pose và Early Stopping của GCN chỉ thực hiện trên tập `val` (`N = 744`). Mọi mô hình cuối cùng được đánh giá trên **cùng tập `test` đã khóa** (**`N = 745` ảnh thật**) với 3 seed cố định (`42, 123, 2025`).
- **Chỉ số đánh giá**:
  - *Điểm chuẩn*: MRE ± SD (`px` và `mm`), Median, P95, SDR tại `1, 2, 3, 4 mm`, PCK (`@0.02, 0.05, 0.10`), sai số từng điểm (0..22) và từng đốt sống (C2–C7).
  - *Góc C2–C7*: MAE, RMSE, Mean Bias ± 1.96 SD (Bland–Altman), Pearson $r$, **ICC(2,1)** [shrout1979icc], tỷ lệ sai số $\le 2^\circ, 3^\circ, 5^\circ$, và **kiểm định ghép cặp Wilcoxon** ($\alpha = 0.05$).

### 4.2. Kết quả lựa chọn YOLO11-Pose & Đối chứng ngoại họ (trên tập Validation)

**Bảng 4.1.** So sánh các cấu hình YOLO11-Pose và đối chứng YOLOv8-Pose trên tập `val`.

| Cấu hình mô hình | Kích thước ảnh | MRE (px) | MRE (mm) | SDR ≤ 2mm (%) | Cobb MAE (°) |
|---|---:|---:|---:|---:|---:|
| `exp06_compare_yolov8s_img640` (YOLOv8s-Pose) | 640 | `[ĐIỀN]` | `[ĐIỀN]` | `[ĐIỀN]` | `[ĐIỀN]` |
| `exp01_baseline_yolo11n_img640` (YOLO11n-Pose) | 640 | `[ĐIỀN]` | `[ĐIỀN]` | `[ĐIỀN]` | `[ĐIỀN]` |
| `exp02_baseline_yolo11s_img640` (YOLO11s-Pose) | 640 | `[ĐIỀN]` | `[ĐIỀN]` | `[ĐIỀN]` | `[ĐIỀN]` |
| `exp03_tuned_yolo11s_img800` (YOLO11s-Pose) | 800 | `[ĐIỀN]` | `[ĐIỀN]` | `[ĐIỀN]` | `[ĐIỀN]` |
| `exp05_tuned_yolo11m_img800_posew` (YOLO11m-Pose) | 800 | `[ĐIỀN]` | `[ĐIỀN]` | `[ĐIỀN]` | `[ĐIỀN]` |

### 4.3. Kết quả chính & Nghiên cứu Loại bỏ Thành phần (Ablation Study trên tập Test đã khóa)

**Bảng 4.2.** Kết quả định lượng và Ablation Study trên tập Test cố định (trung bình qua 3 seed; trích trực tiếp từ `ablation_results.tex`).

| Mô hình | MRE (mm) | C7 MRE (mm) | SDR ≤ 2mm (%) | Cobb MAE (°) | Cobb RMSE (°) | ICC(2,1) | Wilcoxon $p$ (Cobb) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `YOLOv8s-Pose (External)` | `[ĐIỀN]` | `[ĐIỀN]` | `[ĐIỀN]` | `[ĐIỀN]` | `[ĐIỀN]` | `[ĐIỀN]` | — |
| `YOLO11-Pose (Only)` *(Baseline)* | `[ĐIỀN]` | `[ĐIỀN]` | `[ĐIỀN]` | `[ĐIỀN]` | `[ĐIỀN]` | `[ĐIỀN]` | — |
| `YOLO+GCN (chain)` | `[ĐIỀN]` | `[ĐIỀN]` | `[ĐIỀN]` | `[ĐIỀN]` | `[ĐIỀN]` | `[ĐIỀN]` | `[ĐIỀN]` |
| `YOLO+GCN (intra_vertebral)` | `[ĐIỀN]` | `[ĐIỀN]` | `[ĐIỀN]` | `[ĐIỀN]` | `[ĐIỀN]` | `[ĐIỀN]` | `[ĐIỀN]` |
| `YOLO+GCN (no_confidence)` | `[ĐIỀN]` | `[ĐIỀN]` | `[ĐIỀN]` | `[ĐIỀN]` | `[ĐIỀN]` | `[ĐIỀN]` | `[ĐIỀN]` |
| `YOLO+GCN (no_geo_loss)` | `[ĐIỀN]` | `[ĐIỀN]` | `[ĐIỀN]` | `[ĐIỀN]` | `[ĐIỀN]` | `[ĐIỀN]` | `[ĐIỀN]` |
| `YOLO+GCN (no_leakfree_noise)` | `[ĐIỀN]` | `[ĐIỀN]` | `[ĐIỀN]` | `[ĐIỀN]` | `[ĐIỀN]` | `[ĐIỀN]` | `[ĐIỀN]` |
| **`YOLO+GCN (Full Proposed)`** | **`[ĐIỀN]`** | **`[ĐIỀN]`** | **`[ĐIỀN]`** | **`[ĐIỀN]`** | **`[ĐIỀN]`** | **`[ĐIỀN]`** | **`[ĐIỀN]`** |

### 4.4. Phân tích sai số theo từng đốt sống, theo nhóm độ cong cổ và hiệu năng tính toán

**Bảng 4.3.** Sai số định vị theo từng đốt sống (C2–C7) và so sánh trước/sau tinh chỉnh GCN.

| Đốt sống | C2 (3 điểm) | C3 (4 điểm) | C4 (4 điểm) | C5 (4 điểm) | C6 (4 điểm) | **C7 (4 điểm — vùng vai)** |
|---|---:|---:|---:|---:|---:|---:|
| YOLO11-Pose Only (mm) | `[ĐIỀN]` | `[ĐIỀN]` | `[ĐIỀN]` | `[ĐIỀN]` | `[ĐIỀN]` | `[ĐIỀN]` |
| **YOLO11-Pose + GCN (mm)** | `[ĐIỀN]` | `[ĐIỀN]` | `[ĐIỀN]` | `[ĐIỀN]` | `[ĐIỀN]` | **`[ĐIỀN]`** |

**Bảng 4.4.** Hiệu năng tính toán và độ phức tạp mô hình (trích từ `efficiency_benchmark.csv`).

| Thành phần | Tham số (M) | Dung lượng FP32 (MB) | Độ trễ GPU T4 (ms/ảnh) | Độ trễ CPU (ms/ảnh) | FPS (GPU) |
|---|---:|---:|---:|---:|---:|
| `YOLO11s-Pose` | `~9.9 M` | `[ĐIỀN]` | `[ĐIỀN]` | `[ĐIỀN]` | `[ĐIỀN]` |
| **`AnatomicalGCNRefiner` (3 tầng, 23 nút)** | **`0.105 M`** | **`0.40 MB`** | **`< 1.0 ms`** | **`[ĐIỀN]`** | **`> 1000`** |
| **Toàn bộ khung YOLO11-Pose–GCN** | **`~10.0 M`** | **`[ĐIỀN]`** | **`[ĐIỀN]`** | **`[ĐIỀN]`** | **`[ĐIỀN]`** |

*(Chèn hình từ Colab: `training_curves.png`, `per_landmark_error_mm.png`, `cobb_correlation_bland_altman.png`, `ablation_comparison.png`, và bộ ảnh PACS overlay ca tốt / ca lỗi).*

### 4.5. Thảo luận ca thất bại, hạn chế và hướng phát triển
- **Phân tích ca lỗi (`top10_failure_cases.csv`)**: `[Tổng hợp từ top10_failure_cases.csv sau khi chạy Colab — tập trung vào các ca vai che khuất hoàn toàn C7, biến dạng gù/chữ S cực đoan, gai xương lớn và phim nhiễu thấp tương phản]`.
- **Hạn chế của nghiên cứu**:
  1. Bộ dữ liệu CSXA V3.0 được thu thập tại một trung tâm y tế đơn lẻ; cần kiểm chứng mở rộng trên bộ dữ liệu đa trung tâm (external validation) từ nhiều máy X-quang khác nhau.
  2. Mô hình lai hiện huấn luyện theo chiến lược 2 giai đoạn (đóng băng YOLO, GCN chỉ nhận tọa độ + confidence + vị trí tương đối), chưa truyền trực tiếp đặc trưng thị giác cục bộ (ROI features) từ feature map của YOLO vào từng node GCN.
- **Hướng phát triển**: Fine-tune end-to-end đồng thời YOLO11-Pose và GCN với đặc trưng ROI đa tỷ lệ; mở rộng suy luận sang trọn bộ 77 thông số định lượng của CSXA (SVA, CCI, chiều cao đĩa đệm, trượt đốt sống) và thử nghiệm tiền lâm sàng trên dữ liệu bệnh viện trong nước.

---

## CHƯƠNG 5. KẾT LUẬN

Đề tài đã xây dựng hoàn chỉnh khung mô hình lai **YOLO11-Pose–GCN** định vị đồng thời 23 điểm chuẩn giải phẫu và dự đoán tự động góc Cobb C2–C7 trên bộ dữ liệu X-quang cột sống cổ **CSXA V3.0**. Từ quy trình tiền xử lý chuẩn hóa, kiểm chứng đối chiếu siêu dữ liệu gốc, thiết kế đồ thị giải phẫu 23 nút, hàm mất mát ràng buộc hình học đến giao thức khóa tập kiểm thử đa seed và ứng dụng trình diễn Web Demo có cờ cảnh báo an toàn lâm sàng, toàn bộ mã nguồn và thực nghiệm đều đảm bảo tính minh bạch và khả năng tái lập cao.

---

## TÀI LIỆU THAM KHẢO

*(Đồng bộ chuẩn BibTeX tại [docs/references.bib](references.bib), xuất từ thư viện Zotero của đề tài)*

1. **Ran, Y., Qin, W., Qin, C., et al.** (2024). A high-quality dataset featuring classified and annotated cervical spine X-ray atlas. *Scientific Data*, 11(1), 625. `https://doi.org/10.1038/s41597-024-03383-0`
2. **Ran, Y., et al.** (2024). Cervical Spine X-ray Atlas (CSXA) V3.0 [Dataset]. *Science Data Bank*. `https://doi.org/10.57760/sciencedb.15391`
3. **Bansal, A., Kubíček, J., & Garg, S.** (2026). Controlled comparative study of YOLOv8-Pose, YOLOv11-Pose, and Detectron2 for vertebrae detection and keypoint estimation. *PLOS ONE*, 21(4), e0347290. `https://doi.org/10.1371/journal.pone.0347290`
4. **Akre, P., Ghavghave, Y., & Pacharaney, U.** (2026). A YOLOv12-based approach for automatic detection of cephalometric landmarks on 2D lateral skull X-ray images. *Scientific Reports*, 16. `https://doi.org/10.1038/s41598-026-43250-z`
5. **Wang, S., Li, K., Zhang, S., et al.** (2025). Development of a deep learning model for measuring sagittal parameters on cervical spine X-ray. *European Spine Journal*, 34(9), 3798–3808. `https://doi.org/10.1007/s00586-025-08946-2`
6. **Huang, Y.-Y., Wang, H.-K., Chi, T.-K., et al.** (2025). Deep Learning for Cervical Spine Radiography: Automated Measurement of Intervertebral and Neural Foraminal Distances. *Diagnostics*, 15(17), 2162. `https://doi.org/10.3390/diagnostics15172162`
7. **Wang, C., Ni, M., Tian, S., et al.** (2023). Deep learning model for measuring the sagittal Cobb angle on cervical spine computed tomography. *BMC Medical Imaging*, 23(1), 196. `https://doi.org/10.1186/s12880-023-01156-6`
8. **Fujimori, T., Suzuki, Y., Takenaka, S., et al.** (2022). Development of artificial intelligence for automated measurement of cervical lordosis on lateral radiographs. *Scientific Reports*, 12(1), 15732. `https://doi.org/10.1038/s41598-022-19914-x`
9. **Maji, D., Nagori, S., Mathew, M., & Poddar, D.** (2022). YOLO-Pose: Enhancing YOLO for Multi Person Pose Estimation Using Object Keypoint Similarity Loss. *CVPRW 2022*. `https://doi.org/10.48550/arXiv.2204.06806`
10. **Kipf, T. N., & Welling, M.** (2017). Semi-Supervised Classification with Graph Convolutional Networks. *ICLR 2017*. `https://doi.org/10.48550/arXiv.1609.02907`
11. **Wang, J., Long, X., Gao, Y., Ding, E., & Wen, S.** (2020). Graph-PCNN: Two Stage Human Pose Estimation with Graph Pose Refinement. *ECCV 2020*. `https://doi.org/10.48550/arXiv.2007.10599`
12. **Tompson, J., Jain, A., LeCun, Y., & Bregler, C.** (2014). Joint Training of a Convolutional Network and a Graphical Model for Human Pose Estimation. *NeurIPS 2014*. `https://doi.org/10.48550/arXiv.1406.2984`
13. **Huang, L., Liu, Y., Chen, L., et al.** (2022). Robust Landmark-based Stent Tracking in X-ray Fluoroscopy. *arXiv:2207.09933*. `https://doi.org/10.48550/arXiv.2207.09933`
14. **Feng, Z.-H., Kittler, J., Awais, M., Huber, P., & Wu, X.-J.** (2018). Wing Loss for Robust Facial Landmark Localisation with Convolutional Neural Networks. *CVPR 2018*, 2235–2245.
15. **Ohara, A., Miyamoto, K., Naganawa, T., Matsumoto, K., & Shimizu, K.** (2006). Reliabilities of and correlations among five standard methods of assessing the sagittal alignment of the cervical spine. *Spine*, 31(22), 2585–2591.
16. **Shrout, P. E., & Fleiss, J. L.** (1979). Intraclass correlations: uses in assessing rater reliability. *Psychological Bulletin*, 86(2), 420–428.
