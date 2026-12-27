# Thiết kế Đồ thị Giải phẫu 23 Nút và Mạng GCN Tinh chỉnh (Milestone M3)

## 1. Động lực Giải phẫu & Toán học
Trên phim X-quang nghiêng cột sống cổ, 23 điểm chuẩn giải phẫu từ đốt sống **C2 đến C7** không phải là 23 điểm độc lập nhau trong không gian 2D, mà tuân thủ nghiêm ngặt các ràng buộc sinh cơ học:
1. **Tính cứng nội thân đốt sống (Intra-vertebral rigidity)**: Bốn góc của mỗi thân đốt sống (C3–C7) tạo thành một tứ giác ổn định (2 bờ trên/dưới và 2 thành trước/sau); ba điểm của C2 (`bottom left`, `bottom right`, `centroid`) tạo thành tam giác định hướng trục C2.
2. **Tính liên tục đĩa đệm liên đốt sống (Inter-vertebral continuity)**: Bờ dưới của đốt sống $C_k$ liên kết trực tiếp qua đĩa đệm với bờ trên của đốt sống $C_{k+1}$, tạo nên trục cong mượt của cột sống cổ (ưỡn, thẳng, chữ S, gù).
3. **Khắc phục vùng nhiễu/che khuất (đặc biệt đốt C7)**: Vùng khớp vai thường chồng lấp lên đốt C7 làm suy giảm độ tương phản. Khi kết hợp **độ tin cậy (confidence)** từ YOLO11-Pose vào đặc trưng nút, mạng GCN có thể truyền thông tin hình học từ các đốt rõ nét hơn (C4–C6) sang tinh chỉnh tọa độ các điểm có độ tin cậy thấp tại C7 — cải thiện trực tiếp **góc Cobb C2–C7**.

---

## 2. Định nghĩa 3 Cấu trúc Đồ thị (Phục vụ Nghiên cứu chính & Ablation Study)

Đồ thị vô hướng $G = (V, E)$ gồm $|V| = 23$ đỉnh (index `0..22` cố định theo [project.yaml](../configs/project.yaml)):

| Tên cấu trúc (`topology`) | Mô tả cạnh kết nối $E$ | Vai trò trong đề tài |
|---|---|---|
| `chain` | Nối chuỗi dọc bờ trước (`0-3-5-...-21`), bờ sau (`1-4-6-...-22`), tam giác C2 và bờ dưới C7 | Đồ thị tối giản dùng đối chứng trong **Ablation Study** |
| `intra_vertebral` | Chỉ nối 4 cạnh bao + **2 đường chéo gia cường** bên trong từng thân đốt sống C3–C7 và tam giác C2 (không nối liên đốt) | Cô lập tác dụng của ràng buộc hình dạng từng đốt sống |
| **`full_anatomical` *(Đề xuất chính)*** | Kết hợp toàn bộ cạnh `intra_vertebral` + các cạnh liên đốt sống C2↔C3↔C4↔C5↔C6↔C7 (trước, sau và chéo đĩa đệm) | Mô hình lai chính thức **YOLO11-Pose–GCN** |

---

## 3. Chuẩn hóa Hệ tọa độ, Ma trận kề và Kiến trúc Residual GCN

### 3.1. Chuẩn hóa tọa độ bất biến tịnh tiến & tỷ lệ
Với 23 tọa độ thô $P \in \mathbb{R}^{23 \times 2}$ từ YOLO11-Pose:
$$\mu = \frac{1}{23}\sum_{i=0}^{22} P_i, \qquad s = \sqrt{\frac{1}{23}\sum_{i=0}^{22} \|P_i - \mu\|_2^2}, \qquad \tilde{P}_i = \frac{P_i - \mu}{s}$$
Nhờ đó GCN hoàn toàn bất biến với độ phân giải ảnh X-quang và vị trí cổ trong khung hình; đầu ra $\hat{\tilde{P}}$ được giải chuẩn hóa ngược chính xác về pixel: $\hat{P}_i = s\,\hat{\tilde{P}}_i + \mu$.

### 3.2. Đặc trưng mỗi nút ($F = 28$ chiều mặc định)
$$x_i = \big[\underbrace{\tilde{x}_i, \tilde{y}_i}_{2},\; \underbrace{c_i}_{1},\; \underbrace{\tilde{x}_i - \bar{\tilde{x}}_{\mathcal{N}(i)},\; \tilde{y}_i - \bar{\tilde{y}}_{\mathcal{N}(i)}}_{2},\; \underbrace{\mathbf{e}_i}_{23}\big] \in \mathbb{R}^{28}$$
- $(\tilde{x}_i, \tilde{y}_i)$: tọa độ chuẩn hóa.
- $c_i \in [0, 1]$: điểm tin cậy (confidence) từ YOLO11-Pose.
- $(\tilde{x}_i - \bar{\tilde{x}}_{\mathcal{N}(i)}, \tilde{y}_i - \bar{\tilde{y}}_{\mathcal{N}(i)})$: độ lệch cục bộ so với trung bình các điểm lân cận giải phẫu.
- $\mathbf{e}_i$: mã hóa định danh one-hot cho từng điểm chuẩn giải phẫu.

### 3.3. Quy tắc lan truyền đồ thị & Residual Refinement
Sử dụng ma trận kề chuẩn hóa đối xứng (Kipf & Welling, 2017) kết hợp ma trận trọng số cạnh học được $M^{(l)} \in \mathbb{R}^{23 \times 23}$:
$$\hat{A} = \tilde{D}^{-1/2}(A + I)\tilde{D}^{-1/2}, \qquad H^{(l+1)} = H^{(l)} + \operatorname{Dropout}\!\Big(\operatorname{GELU}\!\big(\operatorname{LN}((\hat{A} \odot M^{(l)}) H^{(l)} W_{\text{nb}}^{(l)} + H^{(l)} W_{\text{self}}^{(l)})\big)\Big)$$
Đầu ra dự đoán độ dịch chuyển tinh chỉnh có giới hạn biên độ ổn định:
$$\Delta \tilde{P} = \alpha_{\max}\tanh\!\big(\operatorname{MLP}(H^{(L)})\big), \qquad \hat{\tilde{P}} = \tilde{P} + \Delta \tilde{P}$$

### 3.4. Hàm mất mát kết hợp (Geometric Refinement Loss)
$$\mathcal{L} = \lambda_{\text{coord}}\,\mathcal{L}_{\text{Wing}}(\hat{\tilde{P}}, \tilde{P}^*) + \lambda_{\text{bone}}\,\mathcal{L}_{\text{bone}}(\hat{\tilde{P}}, \tilde{P}^*) + \lambda_{\text{cobb}}\,\mathcal{L}_{\text{Cobb}}(\hat{\tilde{P}}, \tilde{P}^*)$$
Trong đó $\mathcal{L}_{\text{bone}}$ bảo toàn khoảng cách các cạnh và đường chéo trong từng thân đốt sống, còn $\mathcal{L}_{\text{Cobb}}$ tối ưu trực tiếp sai số góc giữa bờ dưới C2 và bờ dưới C7.
