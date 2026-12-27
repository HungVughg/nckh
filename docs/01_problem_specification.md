# Đặc tả Bài toán Nghiên cứu & Phân tích Dữ liệu CSXA V3.0 (Milestone M1)

## 1. Thông tin đề tài
- **Tên đề tài**: Phát triển khung mô hình lai YOLO11-Pose–GCN cho định vị 23 điểm chuẩn giải phẫu và dự đoán góc C2–C7 trên ảnh X-quang cột sống cổ.
- **Đầu vào (Input)**: Ảnh X-quang nghiêng cột sống cổ (`.png`, 1 hoặc 3 kênh màu).
- **Đầu ra chính (Outputs)**:
  1. Tọa độ 2D của **23 điểm chuẩn giải phẫu** $\hat{P} = \{(\hat{x}_i, \hat{y}_i)\}_{i=0}^{22}$ kèm độ tin cậy $c_i \in [0, 1]$.
  2. **Đồ thị giải phẫu** $G = (V, E)$ gồm $|V| = 23$ đỉnh biểu diễn cấu trúc thân đốt sống C2–C7 và quan hệ liên đốt sống.
  3. **Giá trị góc Cobb C2–C7** (đơn vị độ, có quy ước dấu chuẩn lâm sàng).

---

## 2. Phân tích chi tiết Bộ dữ liệu CSXA V3.0 (Dựa trên bài báo *Nature Scientific Data*, 2024)

Nguồn gốc: Ran, Y., Qin, W., Qin, C., et al. (2024). *A high-quality dataset featuring classified and annotated cervical spine X-ray atlas*. Scientific Data, 11:625. DOI: `10.1038/s41597-024-03383-0`.

### 2.1. Quy mô và cấu trúc dữ liệu gốc
- **Tổng số mẫu**: **4.963** ảnh X-quang nghiêng cột sống cổ (mỗi ảnh tương ứng 1 cá thể, gồm 3.202 nữ và 1.761 nam; độ tuổi 18–87; 4.782 bệnh nhân có triệu chứng và 181 người không triệu chứng).
- **Cấu trúc kho tải về** (`https://doi.org/10.57760/sciencedb.15391`):
  - `datasets/datasets-PNG/`: 4.963 ảnh thô `.png`.
  - `datasets/datasets-JSON/`: 4.963 tệp nhãn **LabelMe** `.json` trùng tên với ảnh PNG.
- **Metadata bổ sung** (`https://github.com/yran888/CSXA-dataset`): tệp `dataset.xlsx` chứa giới tính, tuổi, **pixel equivalent**, phân loại độ cong cổ Modified Toyama và 118 thông số định lượng.
- **Quy ước đặt tên tệp (7 chữ số)**, ví dụ `0101120.png`:
  - 4 số đầu (`0101`): số thứ tự mẫu (`0001`–`5000`).
  - Số thứ 5 (`1`): giới tính (`1` = nữ, `0` = nam).
  - 2 số cuối (`20`): tuổi (`<10` có số `0` đứng đầu).
- **Phân bố độ cong cổ (Modified Toyama)**:
  | Nhóm độ cong | Số lượng ảnh | Tỷ lệ (%) |
  |---|---:|---:|
  | Lordotic (Ưỡn sinh lý) | 1.765 | 35.56% |
  | Straight (Thẳng) | 1.712 | 34.50% |
  | Sigmoid 1 (Chữ S – lồi sau C3–C4) | 318 | 6.41% |
  | Sigmoid 2 (Chữ S – lồi sau C5–C6) | 664 | 13.38% |
  | Kyphotic (Gù cổ) | 504 | 10.16% |
  | **Tổng cộng** | **4.963** | **100.00%** |

### 2.2. Đánh giá: Dữ liệu CSXA V3.0 đã được tiền xử lý chưa?

| Hạng mục | Trạng thái trong CSXA V3.0 | Việc cần làm trong đề tài của chúng ta |
|---|---|---|
| Ẩn danh bệnh nhân | **Đã làm** (bỏ thông tin cá nhân, giữ tuổi & giới tính) | Giữ nguyên, không cần xử lý thêm |
| Gán nhãn 23 điểm chuẩn | **Đã làm rất kỹ** (4 bác sĩ cột sống kiểm tra chéo 3 vòng bằng LabelMe) | Viết script tự động kiểm tra lại 100% file (đủ 23 điểm, đúng tên, không nằm ngoài ảnh) |
| Quy đổi kích thước thực (`pixel equivalent`) | **Đã tính sẵn** ($y = a/b$ với $a$: pixel, $b$: khoảng cách thực) | Đọc từ `dataset.xlsx`, kiểm tra đơn vị (px/mm hay px/cm) để quy đổi sai số sang `mm` |
| Chuẩn hóa ảnh cho Deep Learning | **CHƯA làm** (vẫn là ảnh X-quang thô PNG, độ phân giải khác nhau, còn giữ nhiễu, bóng mờ, gai xương, loãng xương và thước đo trên ảnh) | Chuẩn hóa kích thước (letterbox/resize), kiểm tra ảnh lỗi/kênh màu, thử nghiệm tăng cường tương phản (CLAHE) ở bước tối ưu |
| Định dạng nhãn cho YOLO11-Pose | **CHƯA làm** (nhãn đang là LabelMe `.json` chỉ có 23 tọa độ điểm, không có bounding box) | Chuyển đổi `.json` → nhãn `.txt` chuẩn YOLO11-Pose (tạo bbox bao 23 điểm + padding 12%, chuẩn hóa tọa độ $[0, 1]$) |
| Chia tập Train / Validation / Test | **CHƯA làm** (tất cả 4.963 ảnh nằm chung 1 thư mục) | Chia cố định (70/15/15) có **phân tầng (stratified)** theo 5 nhóm Modified Toyama, khóa tập test từ đầu |
| Biểu diễn đồ thị cho GCN | **CHƯA làm** | Thiết kế ma trận kề giải phẫu 23 node và chuẩn hóa đặc trưng tọa độ cục bộ |

---

## 3. Danh sách chuẩn và thứ tự cố định 23 điểm chuẩn (Index 0–22)

Theo Hình 2 (Fig. 2) của bài báo gốc CSXA V3.0:

| Index | Tên nhãn LabelMe | Đốt sống | Ý nghĩa giải phẫu (ảnh nghiêng hướng trái) |
|---:|---|---|---|
| 0 | `C2 bottom left` | C2 | Góc dưới-trước bờ dưới C2 *(dùng tính góc C2–C7)* |
| 1 | `C2 bottom right` | C2 | Góc dưới-sau bờ dưới C2 *(dùng tính góc C2–C7)* |
| 2 | `C2 centroid` | C2 | Tâm thân đốt sống C2 |
| 3 | `C3 top left` | C3 | Góc trên-trước C3 |
| 4 | `C3 top right` | C3 | Góc trên-sau C3 |
| 5 | `C3 bottom left` | C3 | Góc dưới-trước C3 |
| 6 | `C3 bottom right` | C3 | Góc dưới-sau C3 |
| 7–10 | `C4 top left/right`, `C4 bottom left/right` | C4 | 4 góc thân đốt sống C4 |
| 11–14 | `C5 top left/right`, `C5 bottom left/right` | C5 | 4 góc thân đốt sống C5 |
| 15–18 | `C6 top left/right`, `C6 bottom left/right` | C6 | 4 góc thân đốt sống C6 |
| 19 | `C7 top left` | C7 | Góc trên-trước C7 |
| 20 | `C7 top right` | C7 | Góc trên-sau C7 |
| 21 | `C7 bottom left` | C7 | Góc dưới-trước bờ dưới C7 *(dùng tính góc C2–C7)* |
| 22 | `C7 bottom right` | C7 | Góc dưới-sau bờ dưới C7 *(dùng tính góc C2–C7)* |

---

## 4. Định nghĩa Góc Cobb C2–C7 và Tiêu chí Đánh giá

### 4.1. Công thức tính góc Cobb C2–C7
Theo mục 7 trang 5 bài báo CSXA V3.0, góc Cobb C2–C7 được đo từ **bờ dưới C2** đến **bờ dưới C7**:
- Vector bờ dưới C2: $\vec{u} = P_1 - P_0$ (`C2 bottom right` $-$ `C2 bottom left`).
- Vector bờ dưới C7: $\vec{v} = P_{22} - P_{21}$ (`C7 bottom right` $-$ `C7 bottom left`).
- Độ lớn góc (độ):
  $$\theta_{\text{abs}} = \arccos\left(\operatorname{clip}\left(\frac{\vec{u}\cdot\vec{v}}{\|\vec{u}\|\,\|\vec{v}\|},\,-1,\,1\right)\right) \times \frac{180^\circ}{\pi}$$
- Quy ước dấu lâm sàng (sẽ đối chiếu trực tiếp với `dataset.xlsx` ở Bước 5): sử dụng góc có dấu từ $\operatorname{atan2}(\vec{u} \times \vec{v},\, \vec{u} \cdot \vec{v})$ để phân biệt **ưỡn cổ (Lordosis, dương)** và **gù cổ (Kyphosis, âm)**.

### 4.2. Chỉ số đánh giá chính thức (Chốt xuyên suốt M1–M6)
1. **Đánh giá định vị 23 điểm chuẩn**:
   - **MRE (Mean Radial Error / Euclidean Error)** theo cả đơn vị `px` và `mm` (trung bình tổng thể, độ lệch chuẩn SD, sai số cho từng điểm $0\dots 22$ và theo từng đốt sống C2–C7).
   - **SDR (Successful Detection Rate)** tại các ngưỡng `1mm, 2mm, 3mm, 4mm` (và `5px, 10px, 15px, 20px`).
   - **PCK (Percentage of Correct Keypoints)** theo tỷ lệ đường chéo bounding box cột sống (`0.02, 0.05, 0.10`).
2. **Đánh giá dự đoán góc C2–C7**:
   - **MAE** (Mean Absolute Error, độ), **RMSE** (Root Mean Square Error, độ), **Mean Bias** ($\pm 1.96\,\text{SD}$).
   - Tỷ lệ ca có sai số góc nằm trong ngưỡng lâm sàng ($\le 2^\circ, \le 3^\circ, \le 5^\circ$).
   - **Hệ số tương quan Pearson ($r$)**, **ICC (Intraclass Correlation Coefficient)** và biểu đồ **Bland–Altman**.
