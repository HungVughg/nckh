# Hướng dẫn Đẩy dự án lên GitHub & Huấn luyện trên Google Colab GPU

## Phần 1: Đẩy thư mục `YOLO-NCKH` từ máy tính lên GitHub

### 1.1. Cài đặt Git trên Windows (chỉ làm 1 lần)
1. Tải **Git for Windows** tại: https://git-scm.com/downloads/win (chọn bản 64-bit, bấm Next giữ mặc định đến khi xong).
2. Mở **PowerShell** mới, kiểm tra đã cài thành công:
   ```powershell
   git --version
   ```
3. Khai báo tên và email GitHub của bạn:
   ```powershell
   git config --global user.name "TenCuaBan"
   git config --global user.email "email_github_cua_ban@gmail.com"
   ```

### 1.2. Tạo Repository mới trên GitHub và đẩy code lên
1. Truy cập https://github.com/new → Đặt tên repository là `YOLO-NCKH` → Chọn Public hoặc Private → **KHÔNG** tick "Add a README" hay ".gitignore" (vì thư mục đã có sẵn) → Bấm **Create repository**.
2. Mở PowerShell tại thư mục `C:\Users\vulam\OneDrive\Desktop\YOLO-NCKH` và chạy lần lượt:
   ```powershell
   cd "C:\Users\vulam\OneDrive\Desktop\YOLO-NCKH"
   git init
   git branch -M main
   git add .
   git commit -m "Step 1: Initialize YOLO11-Pose-GCN research project structure"
   git remote add origin https://github.com/HungVughg/nckh.git
   git push -u origin main
   ```

> **Lưu ý quan trọng**: Tệp `.gitignore` đã tự động loại trừ `data/raw/`, `data/processed/` và `checkpoints/*.pt` để tránh đẩy hàng GB ảnh X-quang lên GitHub.

---

## Phần 2: Chuẩn bị Dữ liệu CSXA V3.0 & Huấn luyện trên Google Colab

### 2.1. Tải bộ dữ liệu CSXA V3.0
1. Tải bộ ảnh & nhãn JSON từ **Science Data Bank**:
   - Link: https://doi.org/10.57760/sciencedb.15391
   - Giải nén sẽ thu được 2 thư mục: `datasets-PNG/` (4.963 ảnh) và `datasets-JSON/` (4.963 file nhãn LabelMe).
2. Tải tệp `dataset.xlsx` (metadata tuổi, giới tính, `pixel equivalent`, nhóm Modified Toyama) từ GitHub chính thức của nhóm tác giả:
   - Link: https://github.com/yran888/CSXA-dataset

### 2.2. Nên lưu dữ liệu ở đâu để chạy nhanh trên Google Colab?
- Nén thư mục chứa `datasets-PNG`, `datasets-JSON` và `dataset.xlsx` thành **1 tệp duy nhất** `CSXA_V3.zip` rồi tải lên **Google Drive** (ví dụ: `MyDrive/YOLO-NCKH-Data/CSXA_V3.zip`).
- **Mẹo tốc độ**: Khi mở Colab, giải nén `CSXA_V3.zip` sang ổ đĩa cục bộ của máy ảo Colab (`/content/data/raw/`) thay vì đọc từng ảnh trực tiếp từ Google Drive — tốc độ train YOLO11-Pose sẽ nhanh hơn **5–10 lần**!
- Lưu các file trọng số checkpoint tốt nhất (`best.pt`, `gcn_best.pt`) ngược về Google Drive (`MyDrive/YOLO-NCKH-Outputs/`) để không bị mất khi Colab ngắt kết nối.

### 2.3. Quy trình đồng bộ chuẩn giữa Máy cá nhân ↔ GitHub ↔ Google Colab
1. **Trên máy cá nhân**: Chỉnh sửa code, chạy kiểm thử (`pytest`) → `git add . && git commit -m "..." && git push`.
2. **Trên Google Colab (Runtime → Change runtime type → T4 GPU)**:
   ```bash
   !git clone https://github.com/<USERNAME_CUA_BAN>/YOLO-NCKH.git
   %cd YOLO-NCKH
   !pip install -r requirements.txt
   ```
   (Các lần sau chỉ cần chạy `!git pull` để cập nhật code mới nhất).
