"""步驟二：預處理。重新命名為「類別-序號.jpg」、縮放為 200x200，並產生 train.csv。"""
import shutil

import pandas as pd
from sklearn.model_selection import train_test_split

from config import CLASS_NAMES, CSV_PATH, PICTURE_DIR, RAW_DIR, ROOT, SEED
from image_utils import read_image, resize, write_image


def resize_and_rename(raw_dir, picture_dir):
    """縮放並重新命名；原始圖片保留不動，讀不到的檔案略過。"""
    if picture_dir.exists():
        shutil.rmtree(picture_dir)
    picture_dir.mkdir(parents=True)
    for label, name in enumerate(CLASS_NAMES):
        for index, source in enumerate(sorted((raw_dir / name).iterdir())):
            try:
                image = read_image(source)
            except ValueError as error:
                print(error)
                continue
            write_image(picture_dir / f"{label}-{index}.jpg", resize(image))


def build_table(picture_dir):
    """建立 path、label、one-hot 欄位，並分層切成 train / val / test（70 / 15 / 15）。"""
    files = sorted(picture_dir.glob("*.jpg"))
    frame = pd.DataFrame({
        "path": [f.relative_to(ROOT).as_posix() if f.is_relative_to(ROOT) else f.as_posix()
                 for f in files],
        "label": [int(f.name.split("-")[0]) for f in files],
    })
    one_hot = pd.get_dummies(frame["label"], prefix="label", dtype=int)
    frame = pd.concat([frame, one_hot], axis=1)

    train, rest = train_test_split(
        frame.index, test_size=0.3, stratify=frame["label"], random_state=SEED)
    val, test = train_test_split(
        rest, test_size=0.5, stratify=frame.loc[rest, "label"], random_state=SEED)
    frame["split"] = "train"
    frame.loc[val, "split"] = "val"
    frame.loc[test, "split"] = "test"
    return frame


def main():
    resize_and_rename(RAW_DIR, PICTURE_DIR)
    table = build_table(PICTURE_DIR)
    table.to_csv(CSV_PATH, index=False)
    print(table.groupby(["split", "label"]).size().unstack())


if __name__ == "__main__":
    main()
