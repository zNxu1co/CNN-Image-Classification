"""步驟四：在測試集上評估模型，輸出指標、訓練曲線、混淆矩陣與預測範例。"""
import keras
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import classification_report, confusion_matrix

from config import CLASS_NAMES, MODEL_PATH, RESULTS_DIR
from dataset import load_split

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE = "#257de0", "#f47230"
SEQUENTIAL = LinearSegmentedColormap.from_list("blue", ["#ffffff", BLUE, "#0d3f7a"])

plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID,
})


def plot_history(path):
    history = pd.read_csv(RESULTS_DIR / "history.csv")
    best = history.loc[history["val_loss"].idxmin()]
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for axis, metric, title in zip(axes, ["loss", "accuracy"], ["Loss", "Accuracy"]):
        axis.plot(history["epoch"], history[metric], color=BLUE, lw=2, label="Train")
        axis.plot(history["epoch"], history[f"val_{metric}"], color=ORANGE, lw=2, label="Validation")
        axis.axvline(best["epoch"], color=MUTED, lw=1, ls=":",
                     label=f"Saved model (epoch {int(best['epoch'])})")
        axis.set_title(title, loc="left", fontweight="bold")
        axis.set_xlabel("Epoch")
        axis.set_ylim(bottom=0)
        axis.grid(axis="y", color=GRID, lw=0.8)
        axis.spines[["top", "right", "left"]].set_visible(False)
    axes[1].set_ylim(0, 1)
    axes[0].legend(facecolor="white", edgecolor="none", framealpha=1)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_confusion(matrix, path):
    figure, axis = plt.subplots(figsize=(6, 5), layout="constrained")
    axis.imshow(matrix, cmap=SEQUENTIAL, vmin=0, vmax=matrix.sum(axis=1).max())
    for (row, column), count in np.ndenumerate(matrix):
        dark = count > matrix.sum(axis=1).max() * 0.4
        axis.text(column, row, count, ha="center", va="center", fontsize=13,
                  color="white" if dark else INK)
    ticks = range(len(CLASS_NAMES))
    axis.set_xticks(ticks, [name.replace(" ", "\n") for name in CLASS_NAMES])
    axis.set_yticks(ticks, [name.replace(" ", "\n") for name in CLASS_NAMES])
    axis.set(xlabel="Predicted", ylabel="Actual")
    axis.set_title("Confusion matrix (test set)", loc="left", fontweight="bold")
    axis.tick_params(length=0)
    axis.spines[:].set_visible(False)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_samples(images, actual, probabilities, path, per_class=4):
    """每類取測試集前幾張，不挑選結果，答錯的也照樣列出。"""
    predicted = probabilities.argmax(axis=1)
    figure, axes = plt.subplots(len(CLASS_NAMES), per_class, figsize=(10, 11.5), layout="constrained")
    for label, row in enumerate(axes):
        for axis, index in zip(row, np.flatnonzero(actual == label)[:per_class]):
            correct = predicted[index] == label
            axis.imshow(images[index])
            axis.set_title(
                f"{'✓' if correct else '✗'} {CLASS_NAMES[predicted[index]]}\n"
                f"{probabilities[index].max():.1%}",
                fontsize=10, fontweight="normal" if correct else "bold")
            axis.set_xticks([])
            axis.set_yticks([])
        row[0].set_ylabel(f"Actual: {CLASS_NAMES[label]}", color=INK)
    figure.savefig(path, dpi=110)
    plt.close(figure)


def main():
    images, one_hot, _ = load_split("test")
    actual = one_hot.argmax(axis=1)
    model = keras.models.load_model(MODEL_PATH)
    probabilities = model.predict(images, verbose=0)
    predicted = probabilities.argmax(axis=1)

    report = classification_report(actual, predicted, target_names=CLASS_NAMES, digits=4)
    (RESULTS_DIR / "report.txt").write_text(report, encoding="utf-8")
    print(report)

    plot_history(RESULTS_DIR / "training_curves.png")
    plot_confusion(confusion_matrix(actual, predicted), RESULTS_DIR / "confusion_matrix.png")
    plot_samples(images, actual, probabilities, RESULTS_DIR / "predictions.png")


if __name__ == "__main__":
    main()
