"""步驟四：用訓練好的模型辨識單張圖片，或以攝影機即時辨識。

    python predict.py --image 圖片路徑
    python predict.py --video
"""
import argparse
from pathlib import Path

import cv2
import keras
import numpy as np

from config import CLASS_NAMES, CLASS_NAMES_ZH, MODEL_PATH
from image_utils import read_image, to_input, write_image

THRESHOLD = 0.5  # 最高機率低於此值時視為無法辨識
COLORS = [(0, 0, 255), (0, 255, 255), (0, 255, 0), (255, 0, 255)]  # BGR


def classify(model, image):
    """回傳 (類別索引, 機率)；信心不足時類別索引為 None。"""
    probabilities = model(to_input(image)[np.newaxis], training=False).numpy()[0]
    label = int(probabilities.argmax())
    probability = float(probabilities[label])
    return (label if probability >= THRESHOLD else None), probability


def annotate(image, label, probability):
    """把辨識結果寫在圖片上方的黑色橫條。"""
    name, color = ("Unknown", (200, 200, 200)) if label is None else (CLASS_NAMES[label], COLORS[label])
    scale = image.shape[1] / 640
    canvas = cv2.copyMakeBorder(image, int(60 * scale), 0, 0, 0, cv2.BORDER_CONSTANT)
    cv2.putText(canvas, f"{name}: {probability:.4f}", (int(12 * scale), int(42 * scale)),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2 * scale, color, max(1, round(2 * scale)), cv2.LINE_AA)
    return canvas


def predict_image(model, path, output):
    image = read_image(path)
    label, probability = classify(model, image)
    name = "無法辨識" if label is None else f"{CLASS_NAMES_ZH[label]}（{CLASS_NAMES[label]}）"
    print(f"{path}: {name}，機率 {probability:.4f}")
    if output:
        write_image(output, annotate(image, label, probability))
        print(f"已輸出 {output}")


def predict_video(model, camera):
    capture = cv2.VideoCapture(camera)
    if not capture.isOpened():
        raise SystemExit(f"無法開啟攝影機 {camera}")
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            cv2.imshow("recognized", annotate(frame, *classify(model, frame)))
            if cv2.waitKey(1) == 27:  # Esc
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="垃圾圖像辨識")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--image", type=Path, help="要辨識的圖片")
    mode.add_argument("--video", action="store_true", help="使用攝影機即時辨識，按 Esc 離開")
    parser.add_argument("--output", type=Path, help="輸出標註後的圖片（僅 --image）")
    parser.add_argument("--camera", type=int, default=0, help="攝影機編號")
    args = parser.parse_args()

    model = keras.models.load_model(MODEL_PATH)
    if args.video:
        predict_video(model, args.camera)
    else:
        predict_image(model, args.image, args.output)


if __name__ == "__main__":
    main()
