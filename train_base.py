"""Train the base CNN, save the model, the curves and the test report.

Part B of the group project (team member B):
    * build the base CNN in model.py
    * train it on the train split and watch the val split
    * draw the accuracy / loss curves
    * test the saved model on the official test split

Run it from the project folder:
    python train_base.py
    python train_base.py --epochs 25 --batch-size 64
    python train_base.py --limit 2000            # fast check, not the real result

The data comes from data_utils.load_splits(), the same module that part A
wrote, so both parts share one definition of train / val / test.
"""

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless backend, we only save PNG files
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from tensorflow.keras import callbacks as keras_callbacks

from data_utils import NUM_CLASSES, load_arrays, load_class_names, load_splits
from model import build_base_cnn
from utils import IMAGE_SIZE

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_DIR = PROJECT_DIR / "models"
CURVE_DIR = PROJECT_DIR / "curves"
REPORT_DIR = PROJECT_DIR / "reports"
MODEL_PATH = MODEL_DIR / "base_cnn.keras"

# Source: https://www.tensorflow.org/api_docs/python/tf/keras/callbacks/EarlyStopping
EARLY_STOP_PATIENCE = 6
REDUCE_LR_PATIENCE = 3


def parse_args() -> argparse.Namespace:
    """Read the command line options."""
    parser = argparse.ArgumentParser(
        description="Train the base CNN on GTSRB and report the test accuracy."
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


def predict_in_chunks(model, records: list, chunk_size: int = 4000) -> tuple:
    """Predict the test records chunk by chunk and keep the probabilities."""
    truth = []
    probabilities = []

    for start in range(0, len(records), chunk_size):
        stop = min(start + chunk_size, len(records))
        images, labels = load_arrays(records[start:stop])
        probabilities.append(model.predict(images, verbose=0))
        truth.append(labels)
        print(f"  test: {stop:,} / {len(records):,} images predicted")

    return np.concatenate(truth), np.concatenate(probabilities)


def save_confusion_matrix(matrix: np.ndarray, output_path: Path) -> None:
    """Draw the 43 x 43 confusion matrix, row normalised."""
    counts = matrix.sum(axis=1, keepdims=True).astype(np.float64)
    counts[counts == 0] = 1.0
    normalised = matrix / counts

    figure, axis = plt.subplots(figsize=(12, 10))
    image = axis.imshow(normalised, cmap="Blues", vmin=0, vmax=1)
    axis.set_title("Confusion matrix on the test split (row = true class)")
    axis.set_xlabel("predicted class ID")
    axis.set_ylabel("true class ID")
    axis.set_xticks(range(NUM_CLASSES))
    axis.set_yticks(range(NUM_CLASSES))
    axis.tick_params(labelsize=6)
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def worst_pairs(matrix: np.ndarray, class_names: dict, top: int = 8) -> list:
    """List the class pairs the model mixes up most often."""
    pairs = []
    for true_id in range(NUM_CLASSES):
        for predicted_id in range(NUM_CLASSES):
            if true_id == predicted_id:
                continue
            count = int(matrix[true_id, predicted_id])
            if count:
                pairs.append((count, true_id, predicted_id))

    pairs.sort(reverse=True)
    return [
        (
            count,
            f"{true_id:02d} {class_names[true_id]}",
            f"{predicted_id:02d} {class_names[predicted_id]}",
        )
        for count, true_id, predicted_id in pairs[:top]
    ]


def analyse_test(model, records: list, class_names: dict, output_dir: Path) -> dict:
    """Score the model on the test split and write the report files."""
    output_dir.mkdir(parents=True, exist_ok=True)

    labels, probabilities = predict_in_chunks(model, records)
    predictions = probabilities.argmax(axis=1)

    accuracy = float((predictions == labels).mean())
    top3_hits = [
        label in row
        for label, row in zip(labels, np.argsort(probabilities, axis=1)[:, -3:])
    ]
    top3 = float(np.mean(top3_hits))
    macro_f1 = float(f1_score(labels, predictions, average="macro"))

    report = classification_report(
        labels,
        predictions,
        labels=list(range(NUM_CLASSES)),
        target_names=[
            f"{index:02d} {name}" for index, name in sorted(class_names.items())
        ],
        digits=3,
        zero_division=0,
    )

    matrix = confusion_matrix(labels, predictions, labels=list(range(NUM_CLASSES)))
    save_confusion_matrix(matrix, output_dir / "confusion_matrix.png")

    pairs = worst_pairs(matrix, class_names)
    pair_lines = [
        f"{count:4d} times | true {true_name}  ->  predicted {predicted_name}"
        for count, true_name, predicted_name in pairs
    ]

    (output_dir / "test_report.txt").write_text(
        "\n".join(
            [
                "Base CNN - test split report",
                "=" * 60,
                f"test images      : {len(labels):,}",
                f"accuracy         : {accuracy:.4f}",
                f"top-3 accuracy   : {top3:.4f}",
                f"macro F1 score   : {macro_f1:.4f}",
                "",
                "Most confused class pairs",
                "-" * 60,
                *pair_lines,
                "",
                "Per class report",
                "-" * 60,
                report,
            ]
        ),
        encoding="utf-8",
    )

    metrics = {
        "test_images": int(len(labels)),
        "accuracy": round(accuracy, 4),
        "top3_accuracy": round(top3, 4),
        "macro_f1": round(macro_f1, 4),
    }
    (output_dir / "test_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    return metrics


def main() -> None:
    """Load the data, train the model, then test it."""
    args = parse_args()
    data_dir = Path(args.data_dir)
    if not data_dir.is_absolute():
        data_dir = PROJECT_DIR / data_dir
    if not data_dir.is_dir():
        raise SystemExit(f"Data folder not found: {data_dir}")

    for folder in (MODEL_DIR, CURVE_DIR, REPORT_DIR):
        folder.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Part B - base CNN for GTSRB")
    print("=" * 60)

    class_names = load_class_names()
    splits = load_splits(data_dir)
    train_records = splits["train"]
    if args.limit:
        train_records = train_records[: args.limit]

    print(f"\n[1/4] Loading the images from {data_dir}")
    print(
        f"  train: {len(train_records):,} | "
        f"val: {len(splits['val']):,} | test: {len(splits['test']):,}"
    )
    x_train, y_train = load_split(train_records, "train")
    x_val, y_val = load_split(splits["val"], "val")
    print(f"  train array {x_train.shape}, val array {x_val.shape}")

    print("\n[2/4] Building the model")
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

    print(f"\n[3/4] Training for up to {args.epochs} epochs")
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
    print(f"  training finished in {minutes:.1f} minutes")

    plot_history(history, CURVE_DIR / "base_training_curves.png")

    print("\n[4/4] Testing the best saved model")
    best_model = tf.keras.models.load_model(MODEL_PATH)
    metrics = analyse_test(best_model, splits["test"], class_names, REPORT_DIR)

    print("\n" + "=" * 60)
    print(f"test accuracy  : {metrics['accuracy'] * 100:.2f}%")
    print(f"test top-3     : {metrics['top3_accuracy'] * 100:.2f}%")
    print(f"test macro F1  : {metrics['macro_f1']:.4f}")
    print(f"model saved to : {MODEL_PATH}")
    print(f"curves in      : {CURVE_DIR}")
    print(f"report in      : {REPORT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()