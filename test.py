from __future__ import annotations

from collections import Counter
import os
from pathlib import Path
import tempfile
import time
from typing import Callable

# Thư mục gốc chứa file test.py hiện tại
ROOT = Path(__file__).resolve().parent

# Lưu file cấu hình Ultralytics vào trong thư mục dự án TRƯỚC khi import ultralytics
# để tránh lỗi quyền truy cập AppData trên Windows
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".ultralytics"))

import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO


# ==============================================================================
# CẤU HÌNH ĐƯỜNG DẪN FILE MODEL (WEIGHTS)
# ------------------------------------------------------------------------------
# HƯỚNG DẪN SỬA ĐƯỜNG DẪN MODEL:
# 1. Mặc định chương trình tìm file "best.pt" nằm CÙNG THƯ MỤC với file test.py:
#       DEFAULT_MODEL_PATH = ROOT / "best.pt"
# 2. Nếu bạn có file model Object Detection mới (ví dụ: yolov8_tomato_detect.pt)
#    nằm ở thư mục khác trên máy, hãy sửa dòng DEFAULT_MODEL_PATH bên dưới thành
#    đường dẫn tuyệt đối trên Windows (giữ tiền tố r"..." để không lỗi dấu \), ví dụ:
#       DEFAULT_MODEL_PATH = Path(r"D:\models\tomato_detect\weights\best.pt")
# 3. Ngoài ra, khi chạy web app Streamlit, bạn cũng có thể nhập trực tiếp
#    đường dẫn file .pt mới vào ô cấu hình ở thanh bên (Sidebar).
# ==============================================================================
DEFAULT_MODEL_PATH = ROOT / "best.pt"

# ==============================================================================
# DANH SÁCH LOẠI BỎ NHÃN KHỎE MẠNH & DANH SÁCH NHÃN BỆNH HỖ TRỢ (0..6)
# ==============================================================================
# Từ khóa nhận biết nhãn "cà chua khỏe mạnh" để TUYỆT ĐỐI BỎ QUA (không vẽ box)
HEALTHY_KEYWORDS = (
    "healthy",
    "tomato_healthy",
    "healthy_tomato",
    "khoe_manh",
    "khoe manh",
    "khỏe mạnh",
    "ca chua khoe manh",
    "cà chua khỏe mạnh",
)

# Danh sách chuẩn 7 lớp của model (0..6)
MODEL_CLASSES = [
    "late_blight",       # 0: Bệnh sương mai (mốc sương)
    "early_blight",      # 1: Bệnh đốm vòng (bạc lá sớm)
    "bacterial_wilt",    # 2: Bệnh héo xanh
    "leaf_curl_mosaic",  # 3: Bệnh xoăn lá / khảm lá
    "powdery_mildew",    # 4: Bệnh phấn trắng
    "leaf_miner",        # 5: Sâu vẽ bùa (thay cho mốc đen lá)
    "other_disease",     # 6: Bệnh khác (gộp các nhãn bệnh còn lại)
]

# Tên hiển thị tiếng Việt và màu khung BGR dễ nhìn cho từng nhãn
ALLOWED_CLASSES_VI: dict[str, tuple[int, int, int]] = {
    "Bệnh sương mai (mốc sương)": (69, 53, 220),   # 0: Đỏ tươi
    "Bệnh đốm vòng (bạc lá sớm)": (0, 140, 255),   # 1: Cam đậm
    "Bệnh héo xanh": (204, 50, 153),               # 2: Tím
    "Bệnh xoăn lá / khảm lá": (255, 123, 0),       # 3: Xanh dương
    "Bệnh phấn trắng": (180, 130, 0),              # 4: Xanh ngọc đậm
    "Sâu vẽ bùa": (69, 167, 40),                   # 5: Xanh lá đậm
    "Bệnh khác": (95, 95, 95),                     # 6: Xám đậm
}

# Ánh xạ tên lớp gốc của model (tiếng Anh / tiếng Việt / biến thể tên lớp)
# về đúng nhãn chuẩn trong ALLOWED_CLASSES_VI.
# Nhãn "cà chua khỏe mạnh" sẽ bị chặn ở bước is_healthy_label() trước khi tra bảng này.
RAW_LABEL_TO_VI: dict[str, str] = {
    # 0: Bệnh sương mai (mốc sương) — late_blight
    "late_blight": "Bệnh sương mai (mốc sương)",
    "tomato_late_blight": "Bệnh sương mai (mốc sương)",
    "late blight": "Bệnh sương mai (mốc sương)",
    "suong_mai": "Bệnh sương mai (mốc sương)",
    "moc_suong": "Bệnh sương mai (mốc sương)",
    "benh_suong_mai": "Bệnh sương mai (mốc sương)",
    "benh_moc_suong": "Bệnh sương mai (mốc sương)",
    "bệnh sương mai (mốc sương)": "Bệnh sương mai (mốc sương)",
    "bệnh mốc sương": "Bệnh sương mai (mốc sương)",
    "bệnh mốc sương (cháy lá muộn)": "Bệnh sương mai (mốc sương)",
    # 1: Bệnh đốm vòng (bạc lá sớm) — early_blight
    "early_blight": "Bệnh đốm vòng (bạc lá sớm)",
    "tomato_early_blight": "Bệnh đốm vòng (bạc lá sớm)",
    "early blight": "Bệnh đốm vòng (bạc lá sớm)",
    "dom_vong": "Bệnh đốm vòng (bạc lá sớm)",
    "dom_la_vong": "Bệnh đốm vòng (bạc lá sớm)",
    "bac_la_som": "Bệnh đốm vòng (bạc lá sớm)",
    "benh_dom_vong": "Bệnh đốm vòng (bạc lá sớm)",
    "benh_dom_la_vong": "Bệnh đốm vòng (bạc lá sớm)",
    "bệnh đốm vòng (bạc lá sớm)": "Bệnh đốm vòng (bạc lá sớm)",
    "bệnh đốm lá vòng": "Bệnh đốm vòng (bạc lá sớm)",
    "bệnh đốm vòng (cháy lá sớm)": "Bệnh đốm vòng (bạc lá sớm)",
    # 2: Bệnh héo xanh — bacterial_wilt
    "bacterial_wilt": "Bệnh héo xanh",
    "tomato_bacterial_wilt": "Bệnh héo xanh",
    "bacterial wilt": "Bệnh héo xanh",
    "tomato_spotted_wilt_virus": "Bệnh héo xanh",
    "spotted_wilt_virus": "Bệnh héo xanh",
    "wilt": "Bệnh héo xanh",
    "heo_xanh": "Bệnh héo xanh",
    "benh_heo_xanh": "Bệnh héo xanh",
    "bệnh héo xanh": "Bệnh héo xanh",
    # 3: Bệnh xoăn lá / khảm lá — leaf_curl_mosaic
    "leaf_curl_mosaic": "Bệnh xoăn lá / khảm lá",
    "leaf curl mosaic": "Bệnh xoăn lá / khảm lá",
    "tomato_mosaic_virus": "Bệnh xoăn lá / khảm lá",
    "mosaic_virus": "Bệnh xoăn lá / khảm lá",
    "mosaic": "Bệnh xoăn lá / khảm lá",
    "tomato_yellow_leaf_curl_virus": "Bệnh xoăn lá / khảm lá",
    "yellow_leaf_curl_virus": "Bệnh xoăn lá / khảm lá",
    "tylcv": "Bệnh xoăn lá / khảm lá",
    "leaf_curl": "Bệnh xoăn lá / khảm lá",
    "xoan_la_kham_la": "Bệnh xoăn lá / khảm lá",
    "xoan_vang_la": "Bệnh xoăn lá / khảm lá",
    "kham_la": "Bệnh xoăn lá / khảm lá",
    "bệnh xoăn lá / khảm lá": "Bệnh xoăn lá / khảm lá",
    "bệnh khảm lá virus": "Bệnh xoăn lá / khảm lá",
    "bệnh xoăn vàng lá virus": "Bệnh xoăn lá / khảm lá",
    # 4: Bệnh phấn trắng — powdery_mildew
    "powdery_mildew": "Bệnh phấn trắng",
    "tomato_powdery_mildew": "Bệnh phấn trắng",
    "powdery mildew": "Bệnh phấn trắng",
    "phan_trang": "Bệnh phấn trắng",
    "benh_phan_trang": "Bệnh phấn trắng",
    "bệnh phấn trắng": "Bệnh phấn trắng",
    # 5: Sâu vẽ bùa (thay cho mốc đen lá) — leaf_miner
    "leaf_miner": "Sâu vẽ bùa",
    "leafminer": "Sâu vẽ bùa",
    "leaf miner": "Sâu vẽ bùa",
    "tomato_leaf_miner": "Sâu vẽ bùa",
    "sau_ve_bua": "Sâu vẽ bùa",
    "sâu vẽ bùa": "Sâu vẽ bùa",
    "sâu vẽ bùa (sâu đục lá)": "Sâu vẽ bùa",
    # 6: Bệnh khác (gộp các nhãn bệnh còn lại) — other_disease
    "other_disease": "Bệnh khác",
    "other disease": "Bệnh khác",
    "other": "Bệnh khác",
    "benh_khac": "Bệnh khác",
    "bệnh khác": "Bệnh khác",
    "leaf_mold": "Bệnh khác",
    "tomato_leaf_mold": "Bệnh khác",
    "leaf mold": "Bệnh khác",
    "moc_den_la": "Bệnh khác",
    "moc_la": "Bệnh khác",
    "benh_moc_den_la": "Bệnh khác",
    "bệnh mốc đen lá": "Bệnh khác",
    "bệnh mốc lá": "Bệnh khác",
    "bacterial_spot": "Bệnh khác",
    "bacterial spot": "Bệnh khác",
    "septoria_leaf_spot": "Bệnh khác",
    "septoria leaf spot": "Bệnh khác",
    "target_spot": "Bệnh khác",
    "target spot": "Bệnh khác",
    "spider_mites_two_spotted_spider_mite": "Bệnh khác",
    "spider mites two spotted spider mite": "Bệnh khác",
}


def _clean_label_key(raw_label: str) -> str:
    """Chuẩn hóa chuỗi nhãn gốc về chữ thường, thống nhất dấu gạch dưới."""
    normalized = " ".join(str(raw_label).strip().lower().replace("-", "_").split())
    while "__" in normalized:
        normalized = normalized.replace("__", "_")
    return normalized


def is_healthy_label(raw_label: str) -> bool:
    """
    Kiểm tra nhãn dự đoán có phải 'cà chua khỏe mạnh' hay không.
    Trả về True nếu cần bỏ qua tuyệt đối nhãn này.
    """
    cleaned = _clean_label_key(raw_label)
    cleaned_spaces = cleaned.replace("_", " ")
    return any(keyword in cleaned or keyword in cleaned_spaces for keyword in HEALTHY_KEYWORDS)


def normalize_and_filter_label(raw_label: str) -> str | None:
    """
    Lọc và ánh xạ tên nhãn từ model sang 6 nhãn bệnh phổ biến tại Việt Nam.
    Trả về None nếu nhãn thuộc nhóm khỏe mạnh hoặc không nằm trong 6 bệnh cho phép.
    """
    if is_healthy_label(raw_label):
        return None

    cleaned = _clean_label_key(raw_label)
    cleaned_spaces = cleaned.replace("_", " ")
    candidates = [cleaned, cleaned_spaces]

    if cleaned.startswith("tomato_"):
        without_prefix = cleaned[len("tomato_"):]
        candidates.extend([without_prefix, without_prefix.replace("_", " ")])

    for key in candidates:
        mapped = RAW_LABEL_TO_VI.get(key)
        if mapped in ALLOWED_CLASSES_VI:
            return mapped

    for allowed_vi in ALLOWED_CLASSES_VI:
        if cleaned == allowed_vi.lower() or cleaned_spaces == allowed_vi.lower():
            return allowed_vi

    return None


@st.cache_resource(show_spinner="Đang tải mô hình nhận diện...")
def load_yolo_model(model_path_str: str) -> YOLO:
    """Tải mô hình YOLO từ đường dẫn chỉ định và cache lại để tăng tốc độ suy luận."""
    model_path = Path(model_path_str).expanduser()
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Không tìm thấy file model tại: {model_path}. "
            "Vui lòng kiểm tra lại DEFAULT_MODEL_PATH trong test.py hoặc đường dẫn ở Sidebar."
        )
    return YOLO(str(model_path))


def load_vietnamese_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Tìm font TrueType hỗ trợ tiếng Việt có dấu trên Windows/Linux/macOS."""
    candidates = [
        ROOT / "fonts" / "DejaVuSans.ttf",
        Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "arial.ttf",
        Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "segoeui.ttf",
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf"),
        Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
    ]
    for path in candidates:
        if path.is_file():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


def find_leaf_bbox_opencv(image_bgr: np.ndarray) -> tuple[int, int, int, int]:
    """
    Hàm dự phòng định vị vùng lá chính bằng OpenCV contour khi file .pt hiện tại
    thuộc loại phân loại (classify) chưa có tọa độ bounding box trực tiếp.
    """
    height, width = image_bgr.shape[:2]
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)

    # Tạo mask tách vùng lá (màu xanh/vàng/nâu bệnh) khỏi nền sáng hoặc đồng nhất
    leaf_mask = cv2.inRange(hsv, (10, 25, 20), (95, 255, 255))
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, otsu_inv = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    combined = cv2.bitwise_or(leaf_mask, otsu_inv)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    cleaned = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel, iterations=2)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel, iterations=1)

    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = 0.03 * height * width
    valid_contours = [c for c in contours if cv2.contourArea(c) >= min_area]

    if valid_contours:
        largest = max(valid_contours, key=cv2.contourArea)
        x, y, bw, bh = cv2.boundingRect(largest)
        # Bỏ qua nếu khung bao gần như bằng toàn ảnh (> 96% diện tích)
        if bw * bh < 0.96 * height * width:
            pad_x = max(4, round(bw * 0.03))
            pad_y = max(4, round(bh * 0.03))
            x1 = max(0, x - pad_x)
            y1 = max(0, y - pad_y)
            x2 = min(width - 1, x + bw + pad_x)
            y2 = min(height - 1, y + bh + pad_y)
            if x2 > x1 and y2 > y1:
                return x1, y1, x2, y2

    # Nếu lá phủ toàn khung hình, vẽ khung thu gọn 5% mỗi cạnh để dễ quan sát
    return (
        max(0, round(width * 0.05)),
        max(0, round(height * 0.05)),
        min(width - 1, round(width * 0.95)),
        min(height - 1, round(height * 0.95)),
    )


def draw_bounding_boxes(image_bgr: np.ndarray, detections: list[dict]) -> np.ndarray:
    """
    Vẽ khung chữ nhật (bounding box) bằng OpenCV và ghi tên nhãn tiếng Việt + độ chính xác
    bằng PIL lên trên ảnh kết quả với màu sắc tương phản dễ nhìn.
    """
    if not detections:
        return image_bgr.copy()

    height, width = image_bgr.shape[:2]
    annotated_bgr = image_bgr.copy()
    thickness = max(2, round(min(height, width) / 200))
    font_size = max(15, round(min(height, width) / 26))
    font = load_vietnamese_font(font_size)

    # Bước 1: Dùng OpenCV vẽ khung chữ nhật bounding box cho từng vùng bệnh hợp lệ
    clamped_boxes: list[tuple[tuple[int, int, int, int], dict]] = []
    for det in detections:
        x1, y1, x2, y2 = det["box"]
        x1 = max(0, min(width - 1, int(x1)))
        y1 = max(0, min(height - 1, int(y1)))
        x2 = max(0, min(width - 1, int(x2)))
        y2 = max(0, min(height - 1, int(y2)))
        if x2 <= x1 or y2 <= y1:
            continue

        color_bgr = ALLOWED_CLASSES_VI.get(det["label_vi"], (0, 180, 0))
        cv2.rectangle(annotated_bgr, (x1, y1), (x2, y2), color_bgr, thickness)
        clamped_boxes.append(((x1, y1, x2, y2), det))

    # Bước 2: Dùng PIL vẽ hộp nền màu và chữ tiếng Việt có dấu + confidence score ngay trên box
    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(annotated_rgb)
    draw = ImageDraw.Draw(pil_img)

    for (x1, y1, _x2, _y2), det in clamped_boxes:
        color_bgr = ALLOWED_CLASSES_VI.get(det["label_vi"], (0, 180, 0))
        color_rgb = (color_bgr[2], color_bgr[1], color_bgr[0])
        label_text = f"{det['label_vi']} | {det['conf']:.1%}"

        text_bbox = draw.textbbox((0, 0), label_text, font=font)
        text_w = text_bbox[2] - text_bbox[0]
        text_h = text_bbox[3] - text_bbox[1]
        pad_x = 8
        pad_y = 5
        box_w = text_w + pad_x * 2
        box_h = text_h + pad_y * 2

        # Đặt nhãn ngay phía trên cạnh trên bounding box; nếu sát viền trên thì đặt bên trong góc trên
        label_x1 = max(0, min(x1, max(0, width - box_w)))
        label_y1 = y1 - box_h if y1 - box_h >= 0 else y1
        label_x2 = min(width, label_x1 + box_w)
        label_y2 = min(height, label_y1 + box_h)

        draw.rectangle([label_x1, label_y1, label_x2, label_y2], fill=color_rgb)

        # Tự động chọn màu chữ trắng hoặc đen theo độ sáng nền để luôn dễ đọc
        luminance = 0.299 * color_rgb[0] + 0.587 * color_rgb[1] + 0.114 * color_rgb[2]
        text_color = (15, 15, 15) if luminance > 170 else (255, 255, 255)
        draw.text(
            (label_x1 + pad_x - text_bbox[0], label_y1 + pad_y - text_bbox[1]),
            label_text,
            font=font,
            fill=text_color,
        )

    return cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)


def run_detection(
    model: YOLO,
    image_bgr: np.ndarray,
    conf_threshold: float,
) -> tuple[list[dict], np.ndarray, str]:
    """
    Thực hiện Object Detection với YOLO, lọc bỏ nhãn 'cà chua khỏe mạnh',
    chỉ giữ lại 6 nhãn bệnh phổ biến tại Việt Nam và vẽ bounding box lên ảnh.
    """
    results = model.predict(source=image_bgr, conf=conf_threshold, verbose=False)
    result = results[0]
    detections: list[dict] = []

    if result.boxes is not None:
        model_mode = "detect"
        for box in result.boxes:
            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            raw_label = str(result.names.get(cls_id, cls_id))

            # BẮT BUỘC: Bỏ qua hoàn toàn nhãn 'cà chua khỏe mạnh'
            if is_healthy_label(raw_label):
                continue

            # Chỉ giữ lại nếu thuộc 6 loại bệnh phổ biến tại Việt Nam
            label_vi = normalize_and_filter_label(raw_label)
            if label_vi is None or conf < conf_threshold:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            detections.append(
                {
                    "box": (x1, y1, x2, y2),
                    "label_vi": label_vi,
                    "raw_label": raw_label,
                    "conf": conf,
                }
            )
    elif result.probs is not None:
        # Nhánh tương thích dự phòng nếu model .pt hiện tại là model classify
        model_mode = "classify_fallback"
        probabilities = result.probs.data.detach().cpu().tolist()
        sorted_indices = sorted(range(len(probabilities)), key=probabilities.__getitem__, reverse=True)

        top_idx = sorted_indices[0]
        top_raw = str(result.names.get(top_idx, top_idx))
        top_conf = float(probabilities[top_idx])

        # Nếu dự đoán cao nhất là 'cà chua khỏe mạnh', bỏ qua hoàn toàn (không vẽ box)
        if not is_healthy_label(top_raw):
            label_vi = normalize_and_filter_label(top_raw)
            if label_vi is not None and top_conf >= conf_threshold:
                bbox = find_leaf_bbox_opencv(image_bgr)
                detections.append(
                    {
                        "box": bbox,
                        "label_vi": label_vi,
                        "raw_label": top_raw,
                        "conf": top_conf,
                    }
                )
    else:
        model_mode = "detect"

    annotated_bgr = draw_bounding_boxes(image_bgr, detections)
    return detections, annotated_bgr, model_mode


def create_video_writer(
    output_path: Path,
    fps: float,
    frame_size: tuple[int, int],
) -> tuple[cv2.VideoWriter, str]:
    """Tạo VideoWriter xuất MP4, ưu tiên codec tương thích trình duyệt (avc1/H264) rồi fallback mp4v."""
    for codec in ("avc1", "H264", "mp4v"):
        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*codec),
            fps,
            frame_size,
        )
        if writer.isOpened():
            return writer, codec
        writer.release()
    raise OSError("Không tạo được file video MP4 kết quả bằng OpenCV VideoWriter.")


def process_video_file(
    video_path: Path,
    model: YOLO,
    conf_threshold: float,
    frame_stride: int = 1,
    on_frame: Callable[[int, int, np.ndarray, np.ndarray, list[dict]], None] | None = None,
) -> dict:
    """
    Đọc từng khung hình video, chạy nhận diện Object Detection (bỏ qua 'cà chua khỏe mạnh'),
    vẽ bounding box lên từng frame và xuất ra bytes MP4.
    """
    stride = max(1, int(frame_stride))
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise OSError(f"Không mở được file video: {video_path.name}")

    fps = capture.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps <= 0:
        fps = 25.0
    total_frames = max(0, int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0))

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp_out:
        out_path = Path(tmp_out.name)

    writer: cv2.VideoWriter | None = None
    codec_used = "mp4v"
    frame_idx = 0
    processed_frames = 0
    disease_counts: Counter[str] = Counter()
    last_detections: list[dict] = []
    model_mode = "detect"
    sample_annotated_rgb: np.ndarray | None = None

    try:
        while True:
            ok, frame_bgr = capture.read()
            if not ok:
                if frame_idx == 0:
                    raise OSError("Video không có khung hình hợp lệ để xử lý.")
                break

            if writer is None:
                height, width = frame_bgr.shape[:2]
                writer, codec_used = create_video_writer(out_path, fps, (width, height))

            if frame_idx % stride == 0:
                detections, annotated_bgr, model_mode = run_detection(
                    model=model,
                    image_bgr=frame_bgr,
                    conf_threshold=conf_threshold,
                )
                last_detections = detections
                processed_frames += 1
                for det in detections:
                    disease_counts[det["label_vi"]] += 1
            else:
                detections = last_detections
                annotated_bgr = draw_bounding_boxes(frame_bgr, detections)

            writer.write(annotated_bgr)
            annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
            if sample_annotated_rgb is None or (detections and sample_annotated_rgb is not None):
                if detections or sample_annotated_rgb is None:
                    sample_annotated_rgb = annotated_rgb

            frame_idx += 1
            if on_frame is not None:
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                on_frame(frame_idx, total_frames, frame_rgb, annotated_rgb, detections)
    finally:
        capture.release()
        if writer is not None:
            writer.release()

    try:
        output_bytes = out_path.read_bytes()
    finally:
        out_path.unlink(missing_ok=True)

    return {
        "output_bytes": output_bytes,
        "total_frames": frame_idx,
        "processed_frames": processed_frames,
        "fps": fps,
        "disease_counts": dict(disease_counts),
        "sample_annotated_rgb": sample_annotated_rgb,
        "model_mode": model_mode,
        "codec_used": codec_used,
    }


def open_camera_capture(camera_index: int) -> cv2.VideoCapture:
    """Mở thiết bị camera/webcam theo chỉ số; ưu tiên DirectShow trên Windows."""
    if os.name == "nt":
        capture = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        if capture.isOpened():
            return capture
        capture.release()
    return cv2.VideoCapture(camera_index)


def _display_detection_details(detections: list[dict], model_mode: str) -> None:
    """Hiển thị tóm tắt danh sách vùng bệnh phát hiện được và cảnh báo chế độ model."""
    if detections:
        st.success(f"Phát hiện **{len(detections)}** vùng bệnh thuộc danh sách cho phép:")
        for index, det in enumerate(detections, 1):
            x1, y1, x2, y2 = det["box"]
            st.write(
                f"**{index}. {det['label_vi']}** — Độ chính xác: `{det['conf']:.1%}` "
                f"*(tọa độ box: [{x1}, {y1}, {x2}, {y2}])*"
            )
    else:
        st.info(
            "Không phát hiện dấu hiệu bệnh nào thuộc 6 loại bệnh phổ biến tại Việt Nam "
            "(nhãn 'cà chua khỏe mạnh' và các nhãn khác đã được bỏ qua)."
        )

    if model_mode == "classify_fallback":
        st.caption(
            "ℹ️ Lưu ý: File `.pt` hiện tại là mô hình phân loại (classify), "
            "hệ thống đã tự động khoanh vùng lá bằng OpenCV để vẽ bounding box. "
            "Để phát hiện nhiều vùng bệnh độc lập chính xác hơn, hãy thay bằng file weights Object Detection."
        )


def render_image_mode(model_path_input: str, conf_threshold: float) -> None:
    """Giao diện đầu vào 1: Nhận diện từ file ảnh tải lên (2 cột Gốc | Kết quả)."""
    uploaded_file = st.file_uploader(
        "Chọn ảnh cà chua cần kiểm tra",
        type=["jpg", "jpeg", "png", "bmp", "webp", "tif", "tiff"],
        key="uploader_image",
    )
    detect_clicked = st.button("🔍 Nhận diện", type="primary", key="btn_detect_image")

    if uploaded_file is None:
        st.session_state.pop("last_image_result", None)
        if detect_clicked:
            st.warning("Vui lòng tải ảnh lên trước khi bấm nút **Nhận diện**.")
        else:
            st.info("Hãy tải một bức ảnh lên để hiển thị song song **Ảnh gốc** và **Ảnh kết quả**.")
        return

    pil_original = Image.open(uploaded_file).convert("RGB")
    original_rgb = np.asarray(pil_original)
    original_bgr = cv2.cvtColor(original_rgb, cv2.COLOR_RGB2BGR)
    file_signature = (uploaded_file.name, uploaded_file.size)

    last_result = st.session_state.get("last_image_result")
    if last_result is not None and last_result.get("file_signature") != file_signature:
        st.session_state.pop("last_image_result", None)
        last_result = None

    if detect_clicked:
        try:
            model = load_yolo_model(model_path_input)
            with st.spinner("Đang nhận diện và vẽ bounding box..."):
                detections, annotated_bgr, model_mode = run_detection(
                    model=model,
                    image_bgr=original_bgr,
                    conf_threshold=conf_threshold,
                )
            annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
            st.session_state["last_image_result"] = {
                "file_signature": file_signature,
                "annotated_rgb": annotated_rgb,
                "detections": detections,
                "model_mode": model_mode,
            }
            last_result = st.session_state["last_image_result"]
        except Exception as error:
            st.error(f"Không thể chạy nhận diện ảnh: {error}")

    col_original, col_result = st.columns(2)
    with col_original:
        st.subheader("🖼️ Ảnh gốc")
        st.image(original_rgb, use_container_width=True)

    with col_result:
        st.subheader("🎯 Ảnh kết quả (Bounding Box)")
        if last_result is None:
            st.info("Nhấn nút **🔍 Nhận diện** ở phía trên để xử lý ảnh.")
        else:
            st.image(last_result["annotated_rgb"], use_container_width=True)
            _display_detection_details(last_result["detections"], last_result.get("model_mode", "detect"))


def render_video_mode(model_path_input: str, conf_threshold: float) -> None:
    """Giao diện đầu vào 2: Nhận diện từ file video tải lên (2 cột Video gốc | Kết quả)."""
    uploaded_video = st.file_uploader(
        "Chọn video cây/lá cà chua cần kiểm tra",
        type=["mp4", "avi", "mov", "mkv", "wmv", "webm", "m4v"],
        key="uploader_video",
    )

    ctrl_col1, ctrl_col2 = st.columns([2, 1])
    with ctrl_col1:
        frame_stride = st.slider(
            "Bước nhảy khung hình (tăng lên nếu chạy CPU để xử lý nhanh hơn)",
            min_value=1,
            max_value=10,
            value=2,
            step=1,
            key="video_stride",
        )
    with ctrl_col2:
        st.write("")
        detect_clicked = st.button("🔍 Nhận diện", type="primary", key="btn_detect_video")

    if uploaded_video is None:
        st.session_state.pop("last_video_result", None)
        if detect_clicked:
            st.warning("Vui lòng tải video lên trước khi bấm nút **Nhận diện**.")
        else:
            st.info("Hãy tải một file video lên để nhận diện từng khung hình và xuất video có Bounding Box.")
        return

    video_bytes = uploaded_video.getvalue()
    file_signature = (uploaded_video.name, uploaded_video.size)
    last_result = st.session_state.get("last_video_result")
    if last_result is not None and last_result.get("file_signature") != file_signature:
        st.session_state.pop("last_video_result", None)
        last_result = None

    col_original, col_result = st.columns(2)
    with col_original:
        st.subheader("🎬 Video gốc")
        st.video(video_bytes)

    with col_result:
        st.subheader("🎯 Video kết quả (Bounding Box)")
        if detect_clicked:
            progress_bar = st.progress(0.0, text="Đang chuẩn bị xử lý video...")
            preview_placeholder = st.empty()
            status_placeholder = st.empty()
            suffix = Path(uploaded_video.name).suffix or ".mp4"
            tmp_in_path: Path | None = None

            try:
                model = load_yolo_model(model_path_input)
                with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp_in:
                    tmp_in.write(video_bytes)
                    tmp_in_path = Path(tmp_in.name)

                def on_frame(
                    idx: int,
                    total: int,
                    _orig_rgb: np.ndarray,
                    ann_rgb: np.ndarray,
                    dets: list[dict],
                ) -> None:
                    if total > 0:
                        progress_bar.progress(
                            min(1.0, idx / total),
                            text=f"Đang xử lý khung hình {idx}/{total}...",
                        )
                    else:
                        progress_bar.progress(0.5, text=f"Đang xử lý khung hình {idx}...")
                    if idx == 1 or idx % 5 == 0:
                        preview_placeholder.image(ann_rgb, use_container_width=True)
                        if dets:
                            labels_summary = ", ".join(f"{d['label_vi']} ({d['conf']:.0%})" for d in dets)
                            status_placeholder.caption(f"Khung {idx}: {labels_summary}")
                        else:
                            status_placeholder.caption(f"Khung {idx}: Không có bệnh thuộc 6 lớp VN")

                video_result = process_video_file(
                    video_path=tmp_in_path,
                    model=model,
                    conf_threshold=conf_threshold,
                    frame_stride=frame_stride,
                    on_frame=on_frame,
                )
                progress_bar.empty()
                preview_placeholder.empty()
                status_placeholder.empty()

                st.session_state["last_video_result"] = {
                    "file_signature": file_signature,
                    "source_name": Path(uploaded_video.name).stem,
                    **video_result,
                }
                last_result = st.session_state["last_video_result"]
            except Exception as error:
                progress_bar.empty()
                st.error(f"Không thể xử lý video: {error}")
            finally:
                if tmp_in_path is not None:
                    tmp_in_path.unlink(missing_ok=True)

        if last_result is None:
            if not detect_clicked:
                st.info("Nhấn nút **🔍 Nhận diện** ở phía trên để phân tích video.")
        else:
            st.video(last_result["output_bytes"])
            if last_result.get("codec_used") == "mp4v" and last_result.get("sample_annotated_rgb") is not None:
                st.caption("ℹ️ Nếu trình duyệt không tự phát codec `mp4v`, bạn có thể xem khung hình mẫu bên dưới hoặc bấm tải video về máy:")
                st.image(last_result["sample_annotated_rgb"], caption="Khung hình kết quả mẫu", use_container_width=True)

            st.download_button(
                label="⬇️ Tải video kết quả (.mp4)",
                data=last_result["output_bytes"],
                file_name=f"{last_result['source_name']}_detected.mp4",
                mime="video/mp4",
            )

            disease_counts: dict[str, int] = last_result["disease_counts"]
            st.write(
                f"Đã xử lý **{last_result['total_frames']}** khung hình "
                f"(suy luận **{last_result['processed_frames']}** khung ở tốc độ `{last_result['fps']:.1f} FPS`)."
            )
            if disease_counts:
                st.success("Thống kê bệnh phát hiện trong video:")
                for disease_name, count in sorted(disease_counts.items(), key=lambda x: x[1], reverse=True):
                    st.write(f"- **{disease_name}**: `{count}` lượt phát hiện")
            else:
                st.info(
                    "Không phát hiện dấu hiệu bệnh nào thuộc 6 loại bệnh phổ biến tại Việt Nam "
                    "(nhãn 'cà chua khỏe mạnh' và các nhãn khác đã được bỏ qua)."
                )

            if last_result.get("model_mode") == "classify_fallback":
                st.caption(
                    "ℹ️ Lưu ý: File `.pt` hiện tại là mô hình phân loại (classify), "
                    "hệ thống đã tự động khoanh vùng lá bằng OpenCV để vẽ bounding box."
                )


def render_camera_mode(model_path_input: str, conf_threshold: float) -> None:
    """Giao diện đầu vào 3: Nhận diện từ Camera (Webcam trực tiếp Real-time hoặc Chụp ảnh)."""
    cam_submode = st.radio(
        "Chế độ Camera",
        options=["🎥 Webcam trực tiếp (Real-time)", "📸 Chụp ảnh từ Camera trình duyệt"],
        horizontal=True,
        key="cam_submode",
    )

    if cam_submode == "📸 Chụp ảnh từ Camera trình duyệt":
        st.session_state["cam_running"] = False
        camera_photo = st.camera_input("Đưa lá cà chua vào khung hình và bấm chụp", key="browser_cam")
        detect_clicked = st.button("🔍 Nhận diện", type="primary", key="btn_detect_cam_photo")

        if camera_photo is None:
            st.session_state.pop("last_cam_photo_result", None)
            if detect_clicked:
                st.warning("Vui lòng chụp ảnh từ camera trước khi bấm **Nhận diện**.")
            return

        pil_original = Image.open(camera_photo).convert("RGB")
        original_rgb = np.asarray(pil_original)
        original_bgr = cv2.cvtColor(original_rgb, cv2.COLOR_RGB2BGR)
        file_signature = (camera_photo.name, camera_photo.size)

        last_result = st.session_state.get("last_cam_photo_result")
        if last_result is not None and last_result.get("file_signature") != file_signature:
            st.session_state.pop("last_cam_photo_result", None)
            last_result = None

        if detect_clicked:
            try:
                model = load_yolo_model(model_path_input)
                with st.spinner("Đang nhận diện ảnh từ camera..."):
                    detections, annotated_bgr, model_mode = run_detection(
                        model=model,
                        image_bgr=original_bgr,
                        conf_threshold=conf_threshold,
                    )
                annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
                st.session_state["last_cam_photo_result"] = {
                    "file_signature": file_signature,
                    "annotated_rgb": annotated_rgb,
                    "detections": detections,
                    "model_mode": model_mode,
                }
                last_result = st.session_state["last_cam_photo_result"]
            except Exception as error:
                st.error(f"Không thể nhận diện ảnh camera: {error}")

        col_original, col_result = st.columns(2)
        with col_original:
            st.subheader("📷 Ảnh chụp gốc")
            st.image(original_rgb, use_container_width=True)
        with col_result:
            st.subheader("🎯 Ảnh kết quả (Bounding Box)")
            if last_result is None:
                st.info("Nhấn nút **🔍 Nhận diện** ở phía trên để xử lý ảnh vừa chụp.")
            else:
                st.image(last_result["annotated_rgb"], use_container_width=True)
                _display_detection_details(last_result["detections"], last_result.get("model_mode", "detect"))
        return

    # Chế độ Webcam trực tiếp (OpenCV VideoCapture)
    ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([1, 1, 1])
    with ctrl_col1:
        camera_index = st.number_input("Chỉ số Camera (0 = mặc định)", min_value=0, max_value=10, value=0, step=1)
    with ctrl_col2:
        st.write("")
        if st.button("▶️ Bắt đầu nhận diện", type="primary", key="btn_cam_start"):
            st.session_state["cam_running"] = True
    with ctrl_col3:
        st.write("")
        if st.button("⏹️ Dừng camera", key="btn_cam_stop"):
            st.session_state["cam_running"] = False

    col_original, col_result = st.columns(2)
    with col_original:
        st.subheader("📷 Camera gốc")
        orig_placeholder = st.empty()
    with col_result:
        st.subheader("🎯 Kết quả nhận diện (Bounding Box)")
        result_placeholder = st.empty()
        info_placeholder = st.empty()

    if not st.session_state.get("cam_running", False):
        orig_placeholder.info("Bấm **▶️ Bắt đầu nhận diện** để mở webcam.")
        result_placeholder.info("Kết quả kèm Bounding Box sẽ hiển thị trực tiếp tại đây.")
        return

    capture: cv2.VideoCapture | None = None
    try:
        model = load_yolo_model(model_path_input)
        capture = open_camera_capture(int(camera_index))
        if not capture.isOpened():
            st.session_state["cam_running"] = False
            st.error(
                f"Không mở được webcam (camera {int(camera_index)}). "
                "Kiểm tra kết nối camera, quyền truy cập hoặc chuyển sang chế độ 'Chụp ảnh từ Camera trình duyệt'."
            )
            return

        failed_reads = 0
        while st.session_state.get("cam_running", False):
            started = time.perf_counter()
            ok, frame_bgr = capture.read()
            if not ok or frame_bgr is None:
                failed_reads += 1
                if failed_reads >= 15:
                    st.session_state["cam_running"] = False
                    st.error("Webcam ngừng cung cấp khung hình.")
                    break
                time.sleep(0.03)
                continue

            failed_reads = 0
            detections, annotated_bgr, model_mode = run_detection(
                model=model,
                image_bgr=frame_bgr,
                conf_threshold=conf_threshold,
            )
            fps = 1.0 / max(time.perf_counter() - started, 1e-6)

            orig_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            ann_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
            orig_placeholder.image(orig_rgb, use_container_width=True)
            result_placeholder.image(ann_rgb, use_container_width=True)

            if detections:
                summary = " | ".join(f"**{d['label_vi']}** (`{d['conf']:.1%}`)" for d in detections)
                info_placeholder.success(f"FPS: `{fps:.1f}` — {summary}")
            else:
                info_placeholder.info(
                    f"FPS: `{fps:.1f}` — Không phát hiện bệnh thuộc 6 lớp VN (đã bỏ qua 'cà chua khỏe mạnh')."
                )
            if model_mode == "classify_fallback":
                st.session_state.setdefault("cam_warned_cls", False)
            time.sleep(0.01)
    except Exception as error:
        st.session_state["cam_running"] = False
        st.error(f"Lỗi khi chạy camera: {error}")
    finally:
        if capture is not None:
            capture.release()


def main() -> None:
    """Hàm khởi chạy giao diện web Streamlit hỗ trợ 3 đầu vào (Ảnh, Video, Camera)."""
    st.set_page_config(
        page_title="Nhận diện bệnh cây cà chua",
        page_icon="🍅",
        layout="wide",
    )

    st.title("🍅 Nhận diện Bệnh cây Cà chua (Object Detection)")
    st.markdown(
        "Chọn nguồn đầu vào (**Ảnh**, **Video**, hoặc **Camera**) để khoanh vùng (bounding box) "
        "các dấu hiệu bệnh phổ biến tại Việt Nam."
    )

    # Thanh cấu hình bên trái (Sidebar)
    with st.sidebar:
        st.header("⚙️ Cấu hình mô hình")
        model_path_input = st.text_input(
            "Đường dẫn file model (.pt)",
            value=str(DEFAULT_MODEL_PATH),
            help="Sửa giá trị mặc định DEFAULT_MODEL_PATH trong test.py hoặc nhập trực tiếp đường dẫn tại đây.",
        )
        conf_threshold = st.slider(
            "Ngưỡng độ tin cậy (Confidence)",
            min_value=0.10,
            max_value=0.95,
            value=0.25,
            step=0.05,
        )

        st.divider()
        st.subheader("📋 Danh sách nhãn bệnh hỗ trợ")
        for idx, disease_name in enumerate(ALLOWED_CLASSES_VI, 1):
            st.markdown(f"{idx}. **{disease_name}**")
        st.caption(
            "Nhãn *'cà chua khỏe mạnh'* và các bệnh ngoài danh sách trên sẽ tự động được bỏ qua."
        )

    # Bộ chọn 3 nguồn đầu vào chính
    input_mode = st.radio(
        "Chọn nguồn đầu vào",
        options=["🖼️ Ảnh", "🎬 Video", "📷 Camera"],
        horizontal=True,
        key="input_mode_selector",
    )

    if input_mode != "📷 Camera":
        st.session_state["cam_running"] = False

    if input_mode == "🖼️ Ảnh":
        render_image_mode(model_path_input, conf_threshold)
    elif input_mode == "🎬 Video":
        render_video_mode(model_path_input, conf_threshold)
    else:
        render_camera_mode(model_path_input, conf_threshold)


if __name__ == "__main__":
    main()
