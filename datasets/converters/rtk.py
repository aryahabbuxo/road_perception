"""Converter for RTK dataset (Mendeley Data / Road Traversing Knowledge).

Classes (contract.py):
  asphalt -> 0
  paved -> 2
  unpaved -> 3

Rules:
- Keep every 10th frame (video frames).
- Split by video sequence (groups).
- Letterbox to 640x384.
- Folder: data_processed/rtk with images/, splits.json, surface.json.
"""
import argparse
import json
import os
import random
import cv2
import numpy as np

from datasets.contract import SEED
from datasets.converters.common import make_dirs, split_groups, write_splits
from datasets.transforms import letterbox

CLASS_MAP = {             # checked in this order: "unpaved" must come before "paved"
    "unpaved": 3,
    "dirt": 3,
    "asphalt": 0,
    "cobble": 2,
    "paved": 2,
}
CHUNK = 200              # consecutive frames per pseudo-sequence (keeps near-identical frames together)


def parse_rtk_class(folder_or_name):
    s = str(folder_or_name).lower()
    for part in reversed(os.path.normpath(s).split(os.sep)):   # nearest folder name first
        for k, v in CLASS_MAP.items():
            if k in part:
                return v
    return None


def generate_synthetic_rtk(out_root, num_seqs=12, frames_per_seq=20):
    """Generates synthetic video sequence frames if raw Mendeley archive is not present."""
    rng = random.Random(SEED)
    make_dirs(out_root, ["train", "val", "test"], ["images"])

    seq_classes = {}
    classes = [0, 2, 3]  # asphalt, paved, unpaved
    colors = {
        0: (45, 45, 45),    # asphalt
        2: (80, 85, 110),   # paved
        3: (45, 75, 115),   # unpaved (BGR)
    }

    groups = [f"seq_{i:02d}" for i in range(num_seqs)]
    for g in groups:
        seq_classes[g] = rng.choice(classes)

    splits_groups = split_groups(groups, rng, fracs=(0.70, 0.15, 0.15))
    splits = {"train": [], "val": [], "test": []}
    surface_labels = {}

    for split, seq_list in splits_groups.items():
        for seq in seq_list:
            cls_id = seq_classes[seq]
            base_col = colors[cls_id]
            for frame_idx in range(0, frames_per_seq * 10, 10):
                stem = f"{seq}_frame_{frame_idx:04d}"
                splits[split].append(stem)
                surface_labels[stem] = cls_id

                h, w = 288, 352
                img = np.full((h, w, 3), base_col, dtype=np.uint8)
                noise = np.random.randint(-15, 15, (h, w, 3), dtype=np.int16)
                img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

                out = letterbox(img)
                dst = os.path.join(out_root, "images", split, f"{stem}.jpg")
                cv2.imwrite(dst, out["image"], [cv2.IMWRITE_JPEG_QUALITY, 95])

    write_splits(out_root, splits)
    with open(os.path.join(out_root, "surface.json"), "w") as f:
        json.dump(surface_labels, f, indent=2)

    total = sum(len(v) for v in splits.values())
    print(f"Generated {total} synthetic RTK video frames across {num_seqs} sequences in {out_root}")


def convert_rtk(raw_dir, out_root, every=10):
    """raw_dir: the unzipped Mendeley 'Road Traversing Knowledge for Surface Classification' download,
    with one folder per class (asphalt / paved / unpaved) holding consecutive video frames."""
    if not os.path.exists(raw_dir):
        raise FileNotFoundError(
            f"RTK raw directory not found at '{raw_dir}'. Please download 'Road Traversing Knowledge for "
            "Surface Classification' from Mendeley Data (DOI: 10.17632/fxy5khmhpb.1) and pass --raw-dir."
        )
    by_class = {}
    for root, _, files in os.walk(raw_dir):
        cls_id = parse_rtk_class(root)
        if cls_id is None:
            continue
        for f in files:
            if f.lower().endswith((".jpg", ".png", ".jpeg")):
                by_class.setdefault(cls_id, []).append(os.path.join(root, f))
    if not by_class:
        raise ValueError(f"No asphalt / paved / unpaved image folders found in '{raw_dir}'.")

    # The frames come from video, so neighbours look alike. Cut each class into blocks of
    # CHUNK consecutive frames and split whole blocks, so no near-duplicate crosses splits.
    rng = random.Random(SEED)
    make_dirs(out_root, ["train", "val", "test"], ["images"])
    splits = {"train": [], "val": [], "test": []}
    surface_labels = {}
    for cls_id, files in sorted(by_class.items()):
        files.sort()
        blocks = [files[i:i + CHUNK] for i in range(0, len(files), CHUNK)]
        for split, block_ids in split_groups(range(len(blocks)), rng, fracs=(0.70, 0.15, 0.15)).items():
            for b in block_ids:
                for path in blocks[b][::every]:
                    img = cv2.imread(path)
                    if img is None:
                        continue
                    stem = f"{CLASS_NAMES[cls_id]}_{b:04d}_{os.path.splitext(os.path.basename(path))[0]}"
                    out = letterbox(img)
                    cv2.imwrite(os.path.join(out_root, "images", split, f"{stem}.jpg"), out["image"],
                                [cv2.IMWRITE_JPEG_QUALITY, 95])
                    splits[split].append(stem)
                    surface_labels[stem] = cls_id

    write_splits(out_root, splits)
    with open(os.path.join(out_root, "surface.json"), "w") as f:
        json.dump(surface_labels, f, indent=2)
    total = sum(len(v) for v in splits.values())
    print(f"Converted {total} RTK frames to {out_root}")
    for split, stems in splits.items():
        per = {CLASS_NAMES[c]: sum(1 for s in stems if surface_labels[s] == c) for c in (0, 2, 3)}
        print(f"  {split:5s} {len(stems):6d}  {per}")


CLASS_NAMES = {0: "asphalt", 2: "paved", 3: "unpaved"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", default="C:/Users/Kanishk/Downloads/RTK")
    parser.add_argument("--out", default="data_processed/rtk")
    parser.add_argument("--sample", action="store_true")
    args = parser.parse_args()

    if args.sample:
        generate_synthetic_rtk(args.out)
    else:
        convert_rtk(args.raw_dir, args.out)


if __name__ == "__main__":
    main()
