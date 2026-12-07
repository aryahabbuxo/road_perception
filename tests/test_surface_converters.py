"""Tests for the StreetSurfaceVis and RTK converters, on tiny fake raw downloads laid out
like the real ones."""
import csv
import json
import os

import cv2
import numpy as np
import pytest

from datasets.contract import IMG_H, IMG_W
from datasets.converters import rtk, streetsurface


def img(path, w=320, h=240):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, np.full((h, w, 3), 128, np.uint8))


def test_streetsurface(tmp_path):
    raw = tmp_path / "s_1024" / "s_1024"                    # unzipped with a nested folder
    rows = []
    kinds = ["asphalt", "concrete", "paving_stones", "sett", "unpaved"]
    for i in range(50):
        sid = str(1000 + i)
        img(str(raw / f"{sid}.jpg"))
        rows.append({"mapillary_image_id": sid, "surface_type": kinds[i % 5],
                     "train": "False" if i >= 40 else "True"})
    rows.append({"mapillary_image_id": "9999", "surface_type": "asphalt", "train": "True"})  # no image file
    with open(tmp_path / "meta.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["mapillary_image_id", "surface_type", "train"])
        w.writeheader()
        w.writerows(rows)

    out = tmp_path / "out"
    streetsurface.convert_dataset(str(tmp_path / "s_1024"), str(tmp_path / "meta.csv"), str(out))
    splits = json.load(open(out / "splits.json"))
    labels = json.load(open(out / "surface.json"))
    assert len(labels) == 50
    assert len(splits["test"]) == 10 and len(splits["val"]) == 6 and len(splits["train"]) == 34
    assert labels["1000"] == 0 and labels["1001"] == 1 and labels["1002"] == 2 and labels["1003"] == 2
    assert labels["1004"] == 3
    im = cv2.imread(str(out / "images" / "test" / "1040.jpg"))
    assert im.shape == (IMG_H, IMG_W, 3)


def test_streetsurface_missing_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        streetsurface.convert_dataset(str(tmp_path / "nope"), str(tmp_path / "nope.csv"), str(tmp_path / "o"))


def test_rtk_classes_and_block_split(tmp_path):
    raw = tmp_path / "RTK"
    for name, n in [("asphalt", 4000), ("paved", 2000), ("unpaved", 2000)]:
        for i in range(0, n, 10):                         # only write the frames the converter keeps
            img(str(raw / name / f"frame_{i:05d}.png"), 64, 48)
        for i in range(n):
            if i % 10:
                open(raw / name / f"frame_{i:05d}.png", "wb").close()   # empty placeholders, skipped

    out = tmp_path / "out"
    rtk.convert_rtk(str(raw), str(out))
    splits = json.load(open(out / "splits.json"))
    labels = json.load(open(out / "surface.json"))
    assert rtk.parse_rtk_class("/x/RTK/unpaved") == 3 and rtk.parse_rtk_class("/x/RTK/paved") == 2
    # every class appears in train, val and test (not one class per split)
    for split in ("train", "val", "test"):
        assert {labels[s] for s in splits[split]} == {0, 2, 3}, split
    assert len(labels) == 800
    # a block of consecutive frames never crosses splits
    block_split = {}
    for split, stems in splits.items():
        for s in stems:
            key = "_".join(s.split("_")[:2])
            assert block_split.setdefault(key, split) == split


def test_rtk_missing_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        rtk.convert_rtk(str(tmp_path / "nope"), str(tmp_path / "o"))
