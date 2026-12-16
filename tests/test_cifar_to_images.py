import csv
import pickle
import shutil
import uuid
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from tools.cifar_to_images import export_cifar10_images, main

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def workspace_tmp():
    base = REPO_ROOT / ".tmp_pytest"
    base.mkdir(exist_ok=True)
    path = base / f"cifar_tool_{uuid.uuid4().hex}"
    path.mkdir()
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)
        try:
            base.rmdir()
        except OSError:
            pass


def _write_fake_cifar(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)

    train_images = rng.integers(0, 256, size=(3, 3, 32, 32), dtype=np.uint8)
    train_images[0, :, 0, 0] = [10, 20, 30]
    train_payload = {
        b"data": train_images.reshape(3, -1),
        b"labels": np.array([0, 1, 9], dtype=np.int64),
        b"filenames": [b"a.png", b"b.png", b"c.png"],
    }
    with open(root / "data_batch_1", "wb") as handle:
        pickle.dump(train_payload, handle)

    test_images = rng.integers(0, 256, size=(2, 3, 32, 32), dtype=np.uint8)
    test_payload = {
        b"data": test_images.reshape(2, -1),
        b"labels": np.array([3, 4], dtype=np.int64),
        b"filenames": [b"d.png", b"e.png"],
    }
    with open(root / "test_batch", "wb") as handle:
        pickle.dump(test_payload, handle)


def test_export_cifar10_images_and_labels_csv(workspace_tmp):
    root = workspace_tmp / "cifar-10"
    out = workspace_tmp / "images"
    _write_fake_cifar(root)

    counts = export_cifar10_images(
        root, out, splits=("train", "test"), image_format="png", scale=2
    )
    assert counts == {"train": 3, "test": 2}

    expected_paths = [
        out / "train" / "00_airplane" / "00000.png",
        out / "train" / "01_automobile" / "00001.png",
        out / "train" / "09_truck" / "00002.png",
        out / "test" / "03_cat" / "00000.png",
        out / "test" / "04_deer" / "00001.png",
    ]
    for path in expected_paths:
        assert path.is_file(), path

    with Image.open(expected_paths[0]) as image:
        assert image.size == (64, 64)
        assert image.mode == "RGB"
        assert image.getpixel((0, 0)) == (10, 20, 30)

    with open(out / "labels.csv", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 5
    assert rows[0]["split"] == "train"
    assert rows[0]["index"] == "0"
    assert rows[0]["label"] == "0"
    assert rows[0]["class_name"] == "airplane"
    assert rows[0]["path"] == "train/00_airplane/00000.png"
    assert rows[0]["original_filename"] == "a.png"
    assert rows[-1]["split"] == "test"


def test_cli_limit_and_jpeg_output(workspace_tmp):
    root = workspace_tmp / "cifar-10"
    out = workspace_tmp / "jpeg_images"
    _write_fake_cifar(root)

    code = main(
        [
            "--root",
            str(root),
            "--out",
            str(out),
            "--splits",
            "train",
            "--limit",
            "1",
            "--format",
            "jpg",
            "--jpeg-quality",
            "90",
            "--scale",
            "1",
        ]
    )
    assert code == 0
    assert (out / "train" / "00_airplane" / "00000.jpg").is_file()
    assert not (out / "train" / "01_automobile").exists()
    with Image.open(out / "train" / "00_airplane" / "00000.jpg") as image:
        assert image.size == (32, 32)
        assert image.format == "JPEG"

    with open(out / "labels.csv", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1


def test_export_rejects_missing_cifar_root(workspace_tmp):
    with pytest.raises(FileNotFoundError, match="CIFAR-10 batches not found"):
        export_cifar10_images(
            workspace_tmp / "does_not_exist", workspace_tmp / "out"
        )
