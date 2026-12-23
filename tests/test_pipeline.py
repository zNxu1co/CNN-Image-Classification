import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import predict
from config import CLASS_NAMES
from download_dataset import is_duplicate
from image_utils import dhash, read_image, to_input, write_image
from model import build_model
from preprocess import build_table, resize_and_rename


def random_image(seed, size=(120, 90)):
    return np.random.default_rng(seed).integers(0, 256, (*size, 3), np.uint8)


def test_image_round_trip_with_chinese_path(tmp_path):
    path = tmp_path / "圖片.png"
    image = random_image(0)
    write_image(path, image)
    assert (read_image(path) == image).all()


def test_read_image_rejects_broken_file(tmp_path):
    path = tmp_path / "broken.jpg"
    path.write_bytes(b"not an image")
    with pytest.raises(ValueError):
        read_image(path)


def test_to_input_is_rgb_and_normalized():
    blue_bgr = np.zeros((50, 80, 3), np.uint8)
    blue_bgr[..., 0] = 255
    x = to_input(blue_bgr)
    assert x.shape == (200, 200, 3) and x.dtype == np.float32
    assert x[0, 0].tolist() == [0.0, 0.0, 1.0]


def test_duplicate_detection():
    assert is_duplicate(dhash(random_image(1)), [dhash(random_image(1))])
    assert not is_duplicate(dhash(random_image(1)), [dhash(random_image(2))])


def test_preprocess_builds_stratified_table(tmp_path):
    raw, pictures = tmp_path / "raw", tmp_path / "picture"
    for label, name in enumerate(CLASS_NAMES):
        (raw / name).mkdir(parents=True)
        for i in range(20):
            write_image(raw / name / f"{i}.jpg", random_image(label * 100 + i))
    (raw / CLASS_NAMES[0] / "broken.jpg").write_bytes(b"x")

    resize_and_rename(raw, pictures)
    table = build_table(pictures)

    assert len(table) == 80
    assert read_image(pictures / "3-0.jpg").shape == (200, 200, 3)
    one_hot = table[[f"label_{i}" for i in range(4)]].to_numpy()
    assert (one_hot.argmax(1) == table["label"]).all() and (one_hot.sum(1) == 1).all()
    counts = table.groupby(["split", "label"]).size().unstack().loc[["train", "val", "test"]]
    assert counts.to_numpy().tolist() == [[14] * 4, [3] * 4, [3] * 4]


def test_model_outputs_probabilities():
    model = build_model()
    assert model.get_layer("flatten").output.shape == (None, 3200)
    output = model(np.zeros((2, 200, 200, 3), np.float32)).numpy()
    assert output.shape == (2, 4)
    np.testing.assert_allclose(output.sum(1), 1, rtol=1e-5)


@pytest.mark.parametrize("probabilities, expected", [
    ([0.1, 0.1, 0.7, 0.1], 2),
    ([0.3, 0.3, 0.2, 0.2], None),
])
def test_classify_applies_threshold(probabilities, expected):
    class FakeModel:
        def __call__(self, x, training):
            return self

        def numpy(self):
            return np.array([probabilities])

    label, probability = predict.classify(FakeModel(), random_image(3))
    assert label == expected and probability == max(probabilities)
