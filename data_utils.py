"""Load the GTSRB PPM releases and split training images by physical sign.

Dataset: https://github.com/houbensebastian/GermanTrafficSignBenchmarks
Archive names: https://github.com/pytorch/vision/blob/main/torchvision/datasets/gtsrb.py
"""

import argparse
import csv
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from utils import IMAGE_SIZE, preprocess

NUM_CLASSES = 43
SEED = 42
VALIDATION_FRACTION = 0.20
SPLIT_NAMES = ("train", "val", "test")
TRAIN_FILENAME = re.compile(r"(\d+)_\d+\.ppm", re.IGNORECASE)

Record = tuple[Path, int]


def load_class_names() -> dict[int, str]:
    path = Path(__file__).with_name("class_names.json")
    with path.open(encoding="utf-8") as file:
        names = {int(key): name for key, name in json.load(file).items()}
    if set(names) != set(range(NUM_CLASSES)):
        raise ValueError(f"{path} must contain all class IDs from 0 to 42.")
    return names


def _find_path(
    paths: tuple[Path, ...], description: str, *, directory: bool = False
) -> Path:
    matches = [
        path for path in paths if (path.is_dir() if directory else path.is_file())
    ]
    if len(matches) != 1:
        candidates = ", ".join(str(path) for path in paths)
        raise ValueError(
            f"Expected one {description}; found {len(matches)} among {candidates}"
        )
    return matches[0]


def _read_labels(csv_path: Path, image_dir: Path) -> list[Record]:
    records = []
    seen = set()

    with csv_path.open(encoding="utf-8-sig", newline="") as file:
        rows = csv.DictReader(file, delimiter=";")
        if not {"Filename", "ClassId"}.issubset(rows.fieldnames or []):
            raise ValueError(f"{csv_path} must have Filename and ClassId columns.")

        for row in rows:
            filename = row["Filename"].strip()
            class_id = int(row["ClassId"])
            if not filename or Path(filename).name != filename:
                raise ValueError(f"{csv_path}: invalid image filename {filename!r}")
            if not 0 <= class_id < NUM_CLASSES or filename in seen:
                raise ValueError(f"{csv_path}: invalid class ID or duplicate for {filename}")

            path = image_dir / filename
            if not path.is_file():
                raise FileNotFoundError(path)
            seen.add(filename)
            records.append((path, class_id))

    return sorted(records)


def load_splits(data_dir: str | Path) -> dict[str, list[Record]]:
    """Return train/val/test lists of (image path, integer class ID)."""
    root = Path(data_dir)
    base = root / "GTSRB" if (root / "GTSRB").is_dir() else root
    train_dir = _find_path(
        (base / "Training", base / "Final_Training" / "Images"),
        "training image directory",
        directory=True,
    )
    test_dir = base / "Final_Test" / "Images"
    test_csv_candidates = tuple(
        dict.fromkeys(
            folder / "GT-final_test.csv"
            for folder in (root, base, test_dir.parent, test_dir)
        )
    )
    test_csv = _find_path(test_csv_candidates, "test annotation CSV")

    rng = random.Random(SEED)
    splits: dict[str, list[Record]] = {name: [] for name in SPLIT_NAMES}

    for class_id in range(NUM_CLASSES):
        class_folder = train_dir / f"{class_id:05d}"
        csv_path = class_folder / f"GT-{class_id:05d}.csv"
        tracks = defaultdict(list)

        for path, label in _read_labels(csv_path, class_folder):
            match = TRAIN_FILENAME.fullmatch(path.name)
            if match is None or label != class_id:
                raise ValueError(
                    f"{csv_path}: unexpected track filename or label for {path.name}"
                )
                # Keep photos of one sign in the same split to avoid overlap.
            tracks[match.group(1)].append((path, label))

        track_ids = sorted(tracks)
        if len(track_ids) < 2:
            raise ValueError(f"Class {class_id} needs at least two tracks for train and val.")
        rng.shuffle(track_ids)
        cutoff = max(1, round(len(track_ids) * VALIDATION_FRACTION))

        for split, ids in (("val", track_ids[:cutoff]), ("train", track_ids[cutoff:])):
            for track_id in ids:
                splits[split].extend(tracks[track_id])

    splits["test"] = _read_labels(test_csv, test_dir)
    if {label for _, label in splits["test"]} != set(range(NUM_CLASSES)):
        raise ValueError("The official test set must cover all 43 class IDs.")
    return splits


def load_arrays(records: list[Record]) -> tuple[np.ndarray, np.ndarray]:
    """Convert a split to model input and sparse integer labels."""
    width, height = IMAGE_SIZE
    images = np.empty((len(records), height, width, 3), dtype=np.float32)
    labels = np.empty(len(records), dtype=np.int64)

    for index, (path, label) in enumerate(records):
        images[index] = preprocess(path)
        labels[index] = label

    return images, labels
"""Save one CSV per split under data_dir/splits.

    Image paths start at data_dir so the CSVs work on another computer.
"""
def export_split_csvs(splits: dict[str, list[Record]], data_dir: str | Path) -> Path:
    """Write one CSV per split with image paths and class IDs."""
    root = Path(data_dir)
    output = root / "splits"
    output.mkdir(parents=True, exist_ok=True)

    for split in SPLIT_NAMES:
        with (output / f"{split}.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(("image_path", "class_id"))
            writer.writerows(
                (path.relative_to(root).as_posix(), class_id)
                for path, class_id in splits[split]
            )

    return output


def export_samples(records: list[Record], output_dir: str | Path) -> int:
    """Export one original and one model-input PNG per available class."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    examples = {}

    for path, class_id in records:
        examples.setdefault(class_id, path)

    for class_id, path in sorted(examples.items()):
        with Image.open(path) as image:
            original = ImageOps.exif_transpose(image).convert("RGB")
        original.save(output / f"{class_id:02d}_original.png")

        model_input = preprocess(original)
        pixels = np.rint(model_input * 255).astype(np.uint8)
        Image.fromarray(pixels).save(output / f"{class_id:02d}_preprocessed.png")

    return len(examples)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare GTSRB splits and export samples.")
    parser.add_argument("data_dir", type=Path, help="Directory containing extracted GTSRB")
    parser.add_argument("--samples", type=Path, default=Path(__file__).with_name("samples"))
    args = parser.parse_args()

    names = load_class_names()
    splits = load_splits(args.data_dir)
    """Return train, validation, and test lists of (image path, class ID) pairs.

    The full training archive uses Final_Training/Images. The smaller
    GTSRB-Training_fixed.zip archive uses Training. Choose one archive per
    data directory so everyone runs the split on the same source images.

    Within each class, assign about 20% of the tracks to validation using
    seed 42. Read the official test set separately from GT-final_test.csv.
    """
    for split, records in splits.items():
        print(f"{split}: {len(records):,} images")

    split_dir = export_split_csvs(splits, args.data_dir)
    print(f"Split manifests written to {split_dir}")
    count = export_samples(splits["train"], args.samples)
    print(f"{count} of {len(names)} classes exported to {args.samples}")


if __name__ == "__main__":
    main()
