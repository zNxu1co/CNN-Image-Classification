"""專案共用設定：路徑、類別與影像大小。"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"              # 下載的原始圖片，每類一個資料夾
PICTURE_DIR = ROOT / "data" / "picture"      # 預處理後的 200x200 圖片
CSV_PATH = ROOT / "data" / "train.csv"
MODEL_PATH = ROOT / "models" / "garbage_cnn.keras"
RESULTS_DIR = ROOT / "results"

IMAGE_SIZE = 200
SEED = 42

# 索引即為標籤；順序同原文資料集的資料夾順序
CLASS_NAMES = ["Kitchen Waste", "Other rubbish", "Recyclable waste", "Toxic waste"]
CLASS_NAMES_ZH = ["廚餘垃圾", "其他垃圾", "可回收垃圾", "有害垃圾"]

# 四大類對應到來源資料集的哪些細類
SOURCE_CLASSES = {
    "Kitchen Waste": ["biological"],
    "Other rubbish": ["trash"],
    "Recyclable waste": ["cardboard", "glass", "metal", "paper", "plastic"],
    "Toxic waste": ["battery"],
}
