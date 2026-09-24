# Siêu phân giải ảnh bằng CNN (MADNet)

Project xây dựng mô hình **super-resolution** bằng mạng nơ-ron tích chập (CNN) để khôi phục ảnh độ phân giải cao từ ảnh đầu vào có độ phân giải thấp. Mô hình MADNet nhận ảnh LR kích thước `128×128` và tạo ảnh SR kích thước `512×512`, tương ứng với hệ số phóng đại `×4`.

Project bao gồm toàn bộ pipeline cơ bản: chuẩn bị dữ liệu HR/LR, định nghĩa kiến trúc mạng, huấn luyện mô hình, lưu checkpoint và chạy thử trên một ảnh đầu vào.

## Tính năng

- Chuẩn hóa ảnh huấn luyện về kích thước `512×512`.
- Tạo ảnh độ phân giải thấp `128×128` bằng phép thu nhỏ Bicubic.
- Huấn luyện mô hình MADNet với PyTorch.
- Hỗ trợ chạy trên GPU CUDA nếu có, tự động chuyển sang CPU khi không có GPU.
- Sử dụng L1 Loss để tối ưu chất lượng ảnh tái tạo.
- Lưu checkpoint mô hình sau quá trình huấn luyện.
- So sánh trực quan ảnh đầu vào LR và ảnh sau khi tăng độ phân giải.

## Công nghệ sử dụng

- **Python**
- **PyTorch** — xây dựng, huấn luyện và suy luận mô hình CNN.
- **Torchvision** — chuyển đổi và chuẩn hóa ảnh.
- **Pillow** — đọc, crop, resize và lưu ảnh.
- **NumPy** — thư viện xử lý mảng số.
- **Matplotlib** — hiển thị kết quả.
- **OpenCV** — được khai báo trong requirements cho các tác vụ xử lý ảnh mở rộng.
- **tqdm** — hỗ trợ hiển thị tiến trình khi cần.

## Cấu trúc project

```text
.
├── madnet.py                  # Định nghĩa ChannelAttention, RMAM và MADNet
├── train.py                   # Dataset, DataLoader và vòng lặp huấn luyện
├── prepare_data.py            # Chuẩn hóa ảnh HR và tạo ảnh LR
├── test.py                    # Nạp checkpoint và chạy suy luận trên một ảnh
├── in.py                      # Kiểm tra nhanh kích thước ảnh trong thư mục
├── requirements.txt           # Danh sách thư viện Python
├── madnet_epoch_100.pth       # Checkpoint mô hình sau epoch 100
└── datasets/
    └── train/
        ├── HR/                # Ảnh mục tiêu độ phân giải cao
        └── LR/                # Ảnh đầu vào độ phân giải thấp
```

> Lưu ý: các file `train.py` và `test.py` hiện import `MADNet` từ `model.madnet`, trong khi file được cung cấp trong repository là `madnet.py` ở thư mục gốc. Nếu thư mục `model/` chưa tồn tại trong môi trường chạy, cần đổi import thành `from madnet import MADNet`, hoặc chuyển `madnet.py` vào `model/madnet.py` và thêm `model/__init__.py`.

## Kiến trúc MADNet

Mô hình được định nghĩa trong `madnet.py` với hệ số phóng đại mặc định `upscale=4`.

### 1. ChannelAttention

`ChannelAttention` học trọng số cho từng channel của feature map:

1. Dùng `AdaptiveAvgPool2d(1)` để gom thông tin không gian.
2. Đưa vector channel qua hai lớp fully connected.
3. Dùng `Sigmoid` tạo trọng số trong khoảng `[0, 1]`.
4. Nhân trọng số với feature map ban đầu.

### 2. RMAM

`RMAM` là residual multi-branch attention module, gồm ba nhánh tích chập:

- Nhánh 1: convolution `3×3`.
- Nhánh 2: convolution `1×1` kết hợp convolution `3×3` dilation `2`.
- Nhánh 3: convolution `1×1` kết hợp convolution `3×3` dilation `3`.

Kết quả của ba nhánh được nối theo chiều channel, đi qua `ChannelAttention`, sau đó giảm số channel bằng convolution `1×1`. Cuối cùng module cộng residual với đầu vào.

### 3. MADNet

Luồng chính của `MADNet`:

1. Convolution đầu vào chuyển 3 channel RGB thành 64 feature channels.
2. Feature đi qua 3 khối `RMAM` liên tiếp.
3. Feature từ đầu vào và sau mỗi `RMAM` được nối lại.
4. Lớp `fusion` dùng convolution `1×1` để hợp nhất các feature.
5. Lớp upsampling gồm:
   - convolution tạo `64 × upscale²` channels;
   - `PixelShuffle(upscale)` để phóng đại không gian lên `×4`;
   - convolution cuối đưa feature map về 3 channel RGB.

```text
Ảnh LR 128×128×3
       │
       ▼
Conv 3×3 + PReLU
       │
       ▼
RMAM 1 → RMAM 2 → RMAM 3
       │
       ▼
Concatenate các feature trung gian
       │
       ▼
Fusion 1×1
       │
       ▼
Conv + PixelShuffle ×4
       │
       ▼
Ảnh SR 512×512×3
```

## Luồng hoạt động của hệ thống

### 1. Chuẩn bị dữ liệu

Script `prepare_data.py` sử dụng ảnh trong `datasets/train/HR` làm dữ liệu gốc:

1. Duyệt toàn bộ ảnh trong thư mục HR.
2. Crop vùng trung tâm về kích thước `512×512`.
3. Resize ảnh HR đã crop về `128×128` bằng `Image.BICUBIC`.
4. Ghi đè ảnh HR đã chuẩn hóa.
5. Lưu ảnh LR tương ứng vào `datasets/train/LR` với cùng tên file.

```text
Ảnh HR gốc
    │
    ▼
Center crop 512×512
    ├──────────────► Lưu lại vào datasets/train/HR
    │
    ▼
Resize Bicubic 128×128
    │
    ▼
Lưu vào datasets/train/LR
```

### 2. Huấn luyện

Script `train.py` triển khai quá trình huấn luyện:

1. `SRDataset` đọc các file cùng tên từ hai thư mục `LR` và `HR`.
2. Ảnh được chuyển sang tensor bằng `ToTensor()`.
3. Ảnh được chuẩn hóa theo:

   ```python
   mean=[0.5, 0.5, 0.5]
   std=[0.5, 0.5, 0.5]
   ```

4. `DataLoader` tạo batch với `batch_size=1`, xáo trộn dữ liệu và dùng `num_workers=2`.
5. Khởi tạo `MADNet` trên CUDA hoặc CPU.
6. Tối ưu bằng Adam với learning rate `1e-3`.
7. Tính sai số bằng `nn.L1Loss()` giữa ảnh SR và ảnh HR.
8. Thực hiện lan truyền ngược và cập nhật trọng số.
9. Huấn luyện trong 100 epoch.
10. Lưu checkpoint `madnet_epoch_100.pth`.

```text
LR + HR pairs
      │
      ▼
SRDataset / DataLoader
      │
      ▼
MADNet(LR)
      │
      ▼
Ảnh SR
      │
      ▼
L1Loss(SR, HR)
      │
      ▼
Backpropagation + Adam
      │
      ▼
madnet_epoch_100.pth
```

### 3. Suy luận và hiển thị kết quả

Script `test.py` thực hiện suy luận trên một ảnh:

1. Khởi tạo `MADNet`.
2. Nạp trọng số từ `madnet_epoch_100.pth` bằng `map_location='cpu'`.
3. Chuyển mô hình sang chế độ đánh giá bằng `model.eval()`.
4. Đọc ảnh và chuyển sang RGB.
5. Áp dụng cùng phép chuẩn hóa như lúc huấn luyện.
6. Thêm batch dimension bằng `unsqueeze(0)`.
7. Chạy mô hình trong `torch.no_grad()`.
8. Giới hạn đầu ra trong khoảng `[-1, 1]`.
9. Chuyển tensor về dạng ảnh và hiển thị ảnh đầu vào cùng ảnh SR cạnh nhau.

## Cài đặt

### Yêu cầu

- Python 3.9 trở lên.
- PyTorch và Torchvision tương thích với hệ điều hành, phiên bản Python và phần cứng sử dụng.
- GPU NVIDIA/CUDA là tùy chọn nhưng được khuyến nghị khi huấn luyện.

Tạo môi trường ảo:

```bash
python -m venv .venv
```

Kích hoạt môi trường ảo:

**Windows PowerShell**

```powershell
.venv\Scripts\Activate.ps1
```

**Windows Command Prompt**

```cmd
.venv\Scripts\activate
```

**macOS/Linux**

```bash
source .venv/bin/activate
```

Cài dependencies:

```bash
pip install -r requirements.txt
```

Nếu cần cài PyTorch theo một phiên bản CUDA cụ thể, nên sử dụng lệnh cài đặt tương ứng trên trang chính thức của PyTorch trước khi chạy `pip install -r requirements.txt`.

## Chuẩn bị dữ liệu

Tạo cấu trúc thư mục:

```text
datasets/
└── train/
    └── HR/
        ├── 0001.png
        ├── 0002.png
        └── ...
```

Đặt các ảnh HR gốc vào `datasets/train/HR`, sau đó chạy:

```bash
python prepare_data.py
```

Script sẽ tạo thư mục `datasets/train/LR` và sinh ảnh LR tương ứng.

> Cảnh báo: `prepare_data.py` ghi đè các ảnh trong thư mục HR sau khi crop về `512×512`. Hãy sao lưu dữ liệu gốc nếu cần giữ lại ảnh ban đầu.

## Huấn luyện mô hình

Sau khi chuẩn bị dữ liệu, chạy:

```bash
python train.py
```

Thông số hiện tại trong code:

| Tham số | Giá trị |
|---|---:|
| Kích thước HR | `512×512` |
| Kích thước LR | `128×128` |
| Hệ số phóng đại | `×4` |
| Batch size | `1` |
| Số epoch | `100` |
| Learning rate | `1e-3` |
| Optimizer | `Adam` |
| Loss | `L1Loss` |
| Số worker | `2` |

Checkpoint được lưu với tên:

```text
madnet_epoch_100.pth
```

## Chạy thử mô hình

Cập nhật đường dẫn ảnh trong dòng cuối của `test.py` nếu cần:

```python
test('datasets/train/LR/0021.png')
```

Sau đó chạy:

```bash
python test.py
```

Cửa sổ Matplotlib sẽ hiển thị:

- **Low Resolution**: ảnh LR đầu vào.
- **Super Resolved**: ảnh được MADNet tái tạo ở độ phân giải cao hơn.

## Kiểm tra kích thước ảnh

File `in.py` là script tiện ích để in kích thước một số ảnh trong thư mục. Tuy nhiên, đường dẫn hiện tại trong file là đường dẫn tuyệt đối trên một máy Windows cụ thể:

```text
D:/Hoc_lap_trinh/MADNet_Project/datasets/train/HR
```

Cần thay đổi biến `lr_dir` thành đường dẫn tương đối của project trước khi sử dụng:

```python
lr_dir = 'datasets/train/HR'
```

Chạy bằng:

```bash
python in.py
```

## Hạn chế hiện tại

- Chưa có script đánh giá định lượng bằng PSNR hoặc SSIM.
- Dataset không được mô tả chi tiết và không có train/validation split riêng.
- `DataLoader` ghép ảnh HR và LR theo tên file nhưng chưa kiểm tra chủ động các file bị thiếu hoặc sai kích thước.
- Chỉ lưu checkpoint ở epoch 100; chưa lưu checkpoint tốt nhất theo validation loss.
- `test.py` đang cố định một đường dẫn ảnh đầu vào.
- Import `from model.madnet import MADNet` cần được đồng bộ với vị trí thực tế của `madnet.py`.
- `prepare_data.py` ghi đè dữ liệu HR, có thể gây mất ảnh gốc.
- Chuẩn hóa ảnh trong dataset chưa chuyển đổi rõ ràng ảnh về RGB trước khi tensor hóa.

## Cải tiến đề xuất

- Tách `madnet.py` vào package `model/` hoặc sửa các import cho thống nhất.
- Thêm tham số dòng lệnh cho đường dẫn dữ liệu, checkpoint, số epoch và learning rate.
- Không ghi đè ảnh HR; lưu dữ liệu đã crop vào thư mục xử lý riêng.
- Thêm validation set và theo dõi validation loss.
- Lưu checkpoint định kỳ và checkpoint tốt nhất.
- Bổ sung PSNR, SSIM và ảnh so sánh Bicubic/MADNet.
- Kiểm tra kích thước, định dạng và cặp tên file LR/HR trước khi huấn luyện.
- Thêm seed để kết quả thí nghiệm có thể tái lập.
- Sử dụng mixed precision và batch size phù hợp khi huấn luyện trên GPU.
- Thêm `.gitignore` cho dataset lớn, cache Python và checkpoint nếu không muốn lưu binary model trực tiếp trên Git.

## Giấy phép

Repository hiện chưa khai báo giấy phép. Nếu dự án được chia sẻ hoặc sử dụng trong dự án khác, nên bổ sung file `LICENSE` phù hợp.
