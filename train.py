"""步驟三：訓練模型，保留驗證損失最低的權重。"""
import argparse

import keras
import pandas as pd

from config import MODEL_PATH, RESULTS_DIR, SEED
from dataset import load_split
from model import build_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=100, help="訓練輪數上限")
    parser.add_argument("--patience", type=int, default=15, help="驗證損失連續幾輪未改善就停止")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--tensorboard", metavar="DIR",
                        help="TensorBoard 紀錄目錄；Windows 上路徑不可含中文")
    args = parser.parse_args()

    keras.utils.set_random_seed(SEED)
    x_train, y_train, _ = load_split("train")
    x_val, y_val, _ = load_split("val")
    print(f"訓練 {len(x_train)} 張，驗證 {len(x_val)} 張")

    model = build_model()
    model.compile(
        optimizer=keras.optimizers.Adam(args.learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    MODEL_PATH.parent.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    history = model.fit(
        x_train, y_train,
        validation_data=(x_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        verbose=2,
        callbacks=[
            keras.callbacks.ModelCheckpoint(MODEL_PATH, monitor="val_loss", save_best_only=True),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=8),
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=args.patience),
        ] + ([keras.callbacks.TensorBoard(args.tensorboard)] if args.tensorboard else []),
    )
    table = pd.DataFrame(history.history)
    table.insert(0, "epoch", range(1, len(table) + 1))
    table.to_csv(RESULTS_DIR / "history.csv", index=False)
    best = table.loc[table["val_loss"].idxmin()]
    print(f"最佳 epoch {int(best['epoch'])}：val_loss {best['val_loss']:.4f}，"
          f"val_accuracy {best['val_accuracy']:.4f}")


if __name__ == "__main__":
    main()
