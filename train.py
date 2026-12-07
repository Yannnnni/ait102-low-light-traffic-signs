"""Part B only - build and train the base CNN for GTSRB.

Team member B is responsible for the model architecture and the training
process, nothing else. This file therefore stops after training: it saves
the best model and the training curves, and it does NOT touch the test set.
The test set belongs to team member D, who loads this saved model with:

    import tensorflow as tf
    model = tf.keras.models.load_model("models/base_cnn.keras")

Data comes from part A (data_utils.load_splits / load_arrays), so the split
is exactly the same one part A wrote.

Run it from the project folder:
    python train_b_only.py
    python train_b_only.py --epochs 25
    python train_b_only.py --limit 2000 --epochs 1     (fast check only)
"""

import argparse
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless backend, we only save PNG files
import matplotlib.pyplot as plt
import numpy as np
from tensorflow.keras import callbacks as keras_callbacks

# data_utils.py and utils.py live in the parent folder when this file is
# placed inside partB/. Allowing both layouts means the file runs either way.
PROJECT_DIR = Path(__file__).resolve().parent
if not (PROJECT_DIR / "data_utils.py").is_file():
    sys.path.insert(0, str(PROJECT_DIR.parent))

from data_utils import NUM_CLASSES, load_arrays, load_class_names, load_splits
from model import build_base_cnn
from utils import IMAGE_SIZE

MODEL_DIR = PROJECT_DIR / "models"
CURVE_DIR = PROJECT_DIR / "curves"
MODEL_PATH = MODEL_DIR / "base_cnn.keras"

# Source: https://www.tensorflow.org/api_docs/python/tf/keras/callbacks/EarlyStopping
EARLY_STOP_PATIENCE = 6
REDUCE_LR_PATIENCE = 3


def parse_args() -> argparse.Namespace:
    """Read the command line options."""
    parser = argparse.ArgumentParser(
        description="Train the base CNN on GTSRB (part B only, no test set)."
    )
    parser.add_argument(
        "--data-dir",
        default="data_full",
        help="folder that holds GTSRB (default: data_full next to this file)",
    )
    parser.add_argument("--epochs", type=int, default=20, help="maximum number of epochs")
    parser.add_argument("--batch-size", type=int, default=64, help="images per batch")
    parser.add_argument(
        "--learning-rate", type=float, default=1e-3, help="starting learning rate"
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="use only the first N training images (0 = all, quick check only)",
    )
    parser.add_argument(
        "--no-augment",
        action="store_true",
        help="switch the random image augmentation off",
    )
    parser.add_argument(
        "--no-class-weight",
        action="store_true",
        help="do not balance the classes during training",
    )
    return parser.parse_args()


def load_split(records: list, name: str, chunk_size: int = 4000) -> tuple:
    """Turn (path, label) records into arrays, a few thousand images at a time.

    Loading in chunks keeps the peak memory low and prints the progress, so a
    slow hard disk does not look like a frozen program.
    """
    width, height = IMAGE_SIZE
    images = np.empty((len(records), height, width, 3), dtype=np.float32)
    labels = np.empty(len(records), dtype=np.int64)

    for start in range(0, len(records), chunk_size):
        stop = min(start + chunk_size, len(records))
        chunk_x, chunk_y = load_arrays(records[start:stop])
        images[start:stop] = chunk_x
        labels[start:stop] = chunk_y
        print(f"  {name}: {stop:,} / {len(records):,} images loaded")

    return images, labels


def class_weights(labels: np.ndarray) -> dict:
    """Give rare sign classes a bigger weight, the dataset is quite unbalanced."""
    counts = np.bincount(labels, minlength=NUM_CLASSES).astype(np.float64)
    counts[counts == 0] = 1.0
    weights = len(labels) / (NUM_CLASSES * counts)
    return {index: float(weight) for index, weight in enumerate(weights)}


def make_callbacks() -> list:
    """Save the best model and stop when the validation score stops growing."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    CURVE_DIR.mkdir(parents=True, exist_ok=True)
    return [
        keras_callbacks.ModelCheckpoint(
            filepath=str(MODEL_PATH),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        keras_callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=EARLY_STOP_PATIENCE,
            restore_best_weights=True,
            verbose=1,
        ),
        keras_callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=REDUCE_LR_PATIENCE,
            min_lr=1e-5,
            verbose=1,
        ),
        keras_callbacks.CSVLogger(str(CURVE_DIR / "training_log.csv")),
    ]


def plot_history(history, output_path: Path) -> None:
    """Draw the accuracy and the loss curves of train and validation."""
    epochs = range(1, len(history.history["loss"]) + 1)

    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(epochs, history.history["accuracy"], "o-", label="train")
    axes[0].plot(epochs, history.history["val_accuracy"], "s-", label="validation")
    axes[0].set_title("Accuracy per epoch")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("accuracy")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, history.history["loss"], "o-", label="train")
    axes[1].plot(epochs, history.history["val_loss"], "s-", label="validation")
    axes[1].set_title("Loss per epoch")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("loss")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def main() -> None:
    """Load the data and train the model. The test set is left to member D."""
    args = parse_args()
    data_dir = Path(args.data_dir)
    if not data_dir.is_absolute():
        data_dir = PROJECT_DIR / data_dir
    if not data_dir.is_dir():
        raise SystemExit(f"Data folder not found: {data_dir}")

    for folder in (MODEL_DIR, CURVE_DIR):
        folder.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Part B - base CNN training for GTSRB")
    print("=" * 60)

    load_class_names()  # checks that class_names.json is complete
    splits = load_splits(data_dir)
    train_records = splits["train"]
    if args.limit:
        train_records = train_records[: args.limit]

    print(f"\n[1/3] Loading the images from {data_dir}")
    print(f"  train: {len(train_records):,} | val: {len(splits['val']):,}")
    x_train, y_train = load_split(train_records, "train")
    x_val, y_val = load_split(splits["val"], "val")
    print(f"  train array {x_train.shape}, val array {x_val.shape}")

    print("\n[2/3] Building the model")
    model = build_base_cnn(
        num_classes=NUM_CLASSES,
        augmentation=not args.no_augment,
        learning_rate=args.learning_rate,
    )
    model.summary()

    weights = None
    if not args.no_class_weight:
        weights = class_weights(y_train)
        print(f"  class weights active (heaviest {max(weights.values()):.2f})")

    print(f"\n[3/3] Training for up to {args.epochs} epochs")
    started = time.perf_counter()
    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        class_weight=weights,
        callbacks=make_callbacks(),
        verbose=2,
    )
    minutes = (time.perf_counter() - started) / 60

    plot_history(history, CURVE_DIR / "base_training_curves.png")

    best_val = max(history.history["val_accuracy"])
    print("\n" + "=" * 60)
    print(f"training finished in {minutes:.1f} minutes")
    print(f"best validation accuracy : {best_val * 100:.2f}%")
    print(f"model saved to           : {MODEL_PATH}")
    print(f"curves saved to          : {CURVE_DIR / 'base_training_curves.png'}")
    print("the test set is not used here, part D evaluates the saved model")
    print("=" * 60)


if __name__ == "__main__":
    main()