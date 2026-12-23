"""從 train.csv 載入指定分割的圖片與 one-hot 標籤。"""
import numpy as np
import pandas as pd

from config import CLASS_NAMES, CSV_PATH, ROOT
from image_utils import read_image, to_input


def load_split(split):
    if not CSV_PATH.exists():
        raise SystemExit("找不到 data/train.csv，請先執行 download_dataset.py 與 preprocess.py")
    table = pd.read_csv(CSV_PATH)
    table = table[table["split"] == split]
    x = np.stack([to_input(read_image(ROOT / path)) for path in table["path"]])
    y = table[[f"label_{i}" for i in range(len(CLASS_NAMES))]].to_numpy(np.float32)
    return x, y, table["path"].tolist()
