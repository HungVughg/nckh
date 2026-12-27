# Báo cáo Đối chiếu Công thức với `dataset.xlsx` gốc (CSXA V3.0)

- Số mẫu kiểm tra: **4960**
- Số mẫu có `pixel_equivalent`: **4960**
- Số mẫu có `C2-7 Cobb` trong Excel: **4960**

## 1. Kiểm chứng đơn vị `pixel_equivalent`
- Giá trị trung vị `pixel_equivalent`: `2.7375`
- Chiều cao thân đốt C4 trung vị (px): `44.01 px`
- Nếu chia (`px / y`): `16.08 mm` | Nếu nhân (`px * y`): `120.48 mm`
- **Công thức khuyến nghị**: `mm = px / pixel_equivalent` (`pixel_eq_is_px_per_mm=True`)

## 2. Đối chiếu công thức góc Cobb C2–C7 với Excel gốc
- MAE theo quy ước dấu: `{'lordosis_positive': 0.0001, 'kyphosis_positive': 24.5244, 'unsigned_abs': 3.2423}`
- **Quy ước khớp nhất**: **`lordosis_positive`** (MAE = `0.0001°`)
- Khớp chính xác ($\le 0.5^\circ$): **True**
