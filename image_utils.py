"""影像讀寫工具。

Windows 上的 cv2.imread / cv2.imwrite 無法處理含中文的路徑，
因此改用 numpy 讀寫位元組，再交給 OpenCV 編解碼。
"""
import cv2
import numpy as np

from config import IMAGE_SIZE


def decode(data):
    """把圖片位元組解碼成 BGR 影像；無法解碼時回傳 None。"""
    buffer = np.frombuffer(data, np.uint8)
    return cv2.imdecode(buffer, cv2.IMREAD_COLOR) if buffer.size else None


def read_image(path):
    with open(path, "rb") as f:
        image = decode(f.read())
    if image is None:
        raise ValueError(f"無法讀取圖片：{path}")
    return image


def write_image(path, image):
    ok, buffer = cv2.imencode(path.suffix, image)
    if not ok:
        raise ValueError(f"無法寫入圖片：{path}")
    path.write_bytes(buffer.tobytes())


def resize(image):
    return cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)


def to_input(image):
    """BGR 影像 -> 模型輸入：200x200、RGB、數值範圍 0~1 的 float32。"""
    rgb = cv2.cvtColor(resize(image), cv2.COLOR_BGR2RGB)
    return rgb.astype(np.float32) / 255.0


def dhash(image):
    """64 位元差異雜湊，用來找出內容幾乎相同的圖片。"""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return sum(1 << i for i, bit in enumerate(bits) if bit)
