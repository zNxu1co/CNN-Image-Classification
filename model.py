"""步驟三：CNN 模型。四層卷積 + 五層全連接，層數與寬度同原文。"""
import keras
from keras import layers

from config import CLASS_NAMES, IMAGE_SIZE


def build_model(augment=True, conv_dropout=0.25, fc_dropout=0.5):
    inputs = keras.Input((IMAGE_SIZE, IMAGE_SIZE, 3), name="input")
    x = inputs
    if augment:  # 只在訓練時作用，預測時自動略過
        x = layers.RandomFlip("horizontal")(x)
        x = layers.RandomRotation(0.08)(x)
        x = layers.RandomZoom(0.15)(x)

    for i, (filters, dropout) in enumerate(
            [(64, conv_dropout), (64, conv_dropout), (64, 0), (32, 0)], start=1):
        x = layers.Conv2D(filters, 3, activation="relu", name=f"conv{i}")(x)
        x = layers.MaxPooling2D(2, name=f"max{i}")(x)
        x = layers.BatchNormalization(name=f"bn{i}")(x)
        if dropout:
            x = layers.Dropout(dropout, name=f"conv_dropout{i}")(x)
    x = layers.Flatten(name="flatten")(x)

    x = layers.Dense(256, activation="relu", name="fc1")(x)
    x = layers.BatchNormalization(name="fc_bn1")(x)
    x = layers.Dropout(fc_dropout, name="fc_dropout1")(x)
    x = layers.Dense(128, activation="relu", name="fc2")(x)
    x = layers.Dropout(fc_dropout, name="fc_dropout2")(x)
    x = layers.Dense(64, name="fc3")(x)
    x = layers.Dropout(fc_dropout, name="fc_dropout3")(x)
    x = layers.Dense(32, name="fc4")(x)
    outputs = layers.Dense(len(CLASS_NAMES), activation="softmax", name="fc5")(x)
    return keras.Model(inputs, outputs, name="garbage_cnn")


if __name__ == "__main__":
    build_model().summary()
