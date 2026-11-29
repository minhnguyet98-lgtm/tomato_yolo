# Nhận diện bệnh cà chua

Chương trình `test.py` dùng `best.pt` có sẵn để phân loại ảnh, từng khung hình video hoặc webcam và hiển thị tên tiếng Việt có dấu.

## Cài đặt

Cài Python 3.10 trở lên (khuyến nghị 3.11), sau đó mở terminal tại thư mục này:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

Các lệnh bên dưới sử dụng Python trong môi trường vừa tạo. Có thể thay bằng `python` nếu đã kích hoạt môi trường phù hợp. Mô hình được huấn luyện bằng Ultralytics **8.4.213**, kiến trúc **YOLO26s-cls**; cần phiên bản hỗ trợ kiến trúc này.

## Chạy

Mở giao diện chọn ảnh/video/webcam (có thể bấm Run file `test.py` trong IDE):

```powershell
.venv\Scripts\python test.py
```

Giao diện có ba nút **Chọn ảnh**, **Chọn video** và **Webcam**. Chọn nguồn, sau đó bấm **Bắt đầu nhận diện**. Ảnh và kết quả tiếng Việt xuất hiện ngay trong giao diện. Với video/webcam, bấm **Dừng** để kết thúc rồi chọn nguồn khác. Có thể chỉnh ngưỡng tin cậy, số camera và tích **Lưu kết quả vào outputs** trước khi bắt đầu. Mô hình được tải ở luồng nền để cửa sổ vẫn phản hồi.

Giao diện dùng Tkinter có sẵn trong bộ cài Python thông thường. Trong IDE, chọn interpreter `.venv\Scripts\python.exe` của dự án.

Hoặc chỉ định trực tiếp (đường dẫn có dấu hoặc dấu cách cần đặt trong dấu ngoặc kép):

```powershell
# Ảnh: hiển thị và lưu ảnh đã thêm kết quả
.venv\Scripts\python test.py --source "D:\du_lieu\lá cà chua.jpg" --save

# Video: hiển thị và lưu video đã thêm kết quả
.venv\Scripts\python test.py --source "D:\du_lieu\video.mp4" --save

# Webcam mặc định; dùng 1 nếu cần camera thứ hai
.venv\Scripts\python test.py --source 0

# Ghi webcam thành video
.venv\Scripts\python test.py --source 0 --save

# Chạy không mở cửa sổ, chọn CPU và tăng ngưỡng tin cậy
.venv\Scripts\python test.py --source "video.mp4" --save --no-show --device cpu --conf 0.7

# In đúng ID và tên lớp từ mô hình
.venv\Scripts\python test.py --list-classes
```

Kết quả lưu trong `outputs/` với tên có thời gian để tránh ghi đè. Dùng `--output "thu_muc"` để đổi nơi lưu; `--top-k 1` để chỉ hiện dự đoán cao nhất. `--weights` cho phép chọn checkpoint khác. Mặc định giữ kích thước suy luận theo cấu hình huấn luyện; chỉ dùng `--imgsz` khi cần thay đổi.

Nhấn **Q**, **Esc** hoặc đóng cửa sổ để dừng; **Ctrl+C** dùng được trong terminal. Video lưu bằng MP4, không có âm thanh. Webcam ghi theo FPS camera công bố (mặc định 25 nếu không đọc được); khi suy luận chậm, video webcam có thể phát nhanh hơn thời gian thực.

## 13 lớp trong best.pt

| ID | Nhãn huấn luyện | Tiếng Việt |
|---|---|---|
| 0 | bacterial_spot | Bệnh đốm vi khuẩn |
| 1 | early_blight | Bệnh đốm vòng (cháy lá sớm) |
| 2 | late_blight | Bệnh mốc sương (cháy lá muộn) |
| 3 | leaf_miner | Sâu vẽ bùa (sâu đục lá) |
| 4 | leaf_mold | Bệnh mốc lá |
| 5 | powdery_mildew | Bệnh phấn trắng |
| 6 | septoria_leaf_spot | Bệnh đốm lá Septoria |
| 7 | spider_mites_two_spotted_spider_mite | Nhện đỏ hai chấm |
| 8 | target_spot | Bệnh đốm bia |
| 9 | tomato_healthy | Cây cà chua khỏe mạnh |
| 10 | tomato_mosaic_virus | Bệnh khảm lá do virus |
| 11 | tomato_spotted_wilt_virus | Bệnh héo đốm do virus |
| 12 | tomato_yellow_leaf_curl_virus | Bệnh xoăn vàng lá do virus |

Code dịch theo **tên lớp đọc từ mô hình**, không gán cứng theo ID. Không cần tải lại `roboflow_10.zip` hay chia lại thư mục `extra/` để chạy suy luận.

Đây là mô hình **phân loại toàn ảnh**, nên không khoanh vùng lá hoặc chẩn đoán riêng từng lá trong cùng khung hình. Đưa một lá rõ nét, chiếm phần lớn ảnh vào camera. Tổng cộng có 13 lớp, gồm 12 lớp bệnh/sâu hại và 1 lớp khỏe mạnh. Mô hình luôn chọn trong các lớp đã học, kể cả với ảnh không phải cà chua; độ tin cậy không bảo đảm chẩn đoán đúng. Dưới ngưỡng `--conf`, chương trình ghi “Chưa đủ tin cậy” và vẫn hiển thị các dự đoán tham khảo.

Font Arial trên Windows được tự tìm để vẽ tiếng Việt bằng Pillow. Nếu máy thiếu font, dùng `--font "duong_dan_font.ttf"` với Arial, DejaVu Sans hoặc Noto Sans hỗ trợ tiếng Việt.

API suy luận tham khảo: [Ultralytics Predict](https://docs.ultralytics.com/modes/predict/).
