"""Compare B's saved GTSRB model with a model trained on darker images."""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


BRIGHTNESS_LEVELS = (1.0, 0.7, 0.5)
DARKEN_PROBABILITY = 0.5
DARKEN_MIN = 0.5
DARKEN_MAX = 0.9


def read_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=Path, required=True,
                        help="Folder with A's data utilities and B's training code")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True,
                        help="The latest B best .keras checkpoint from models(1).zip")
    parser.add_argument("--output", type=Path, required=True,
                        help="A new directory for this experiment run")
    parser.add_argument("--b-validation", type=Path,
                        help="Optional val.csv from B's run, with data-root-relative paths")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--no-augment", action="store_true",
                        help="Use only if B disabled its built-in augmentation")
    parser.add_argument("--no-class-weight", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1 or args.learning_rate <= 0:
        parser.error("epochs, batch size, and learning rate must be positive")
    if not args.baseline.is_file():
        parser.error(f"B's saved model was not found: {args.baseline}")
    return args


def darkened_training_batches(images, labels, batch_size, seed):
    """Shuffle once per epoch and draw a fresh multiplier for each image."""
    import tensorflow as tf

    images = tf.convert_to_tensor(images)
    labels = tf.convert_to_tensor(labels)
    rng = tf.random.Generator.from_seed(seed)

    def load_and_darken(indices):
        batch = tf.gather(images, indices)
        shape = [tf.shape(indices)[0], 1, 1, 1]
        darken = rng.uniform(shape) < DARKEN_PROBABILITY
        factors = rng.uniform(shape, minval=DARKEN_MIN, maxval=DARKEN_MAX)
        return batch * tf.where(darken, factors, 1.0), tf.gather(labels, indices)

    return (tf.data.Dataset.range(len(labels))
            .shuffle(len(labels), seed=seed, reshuffle_each_iteration=True)
            .batch(batch_size)
            .map(load_and_darken)
            .prefetch(1))


def evaluate_brightness(model, images, labels, batch_size):
    scores = []
    for factor in BRIGHTNESS_LEVELS:
        inputs = images if factor == 1.0 else images * np.float32(factor)
        probabilities = model.predict(inputs, batch_size=batch_size, verbose=0)
        correct = int(np.count_nonzero(np.argmax(probabilities, axis=1) == labels))
        scores.append({"brightness_pct": round(factor * 100), "correct": correct,
                       "total": len(labels), "accuracy_pct": 100 * correct / len(labels)})
    return scores


def save_comparison_plot(rows, path):
    import matplotlib.pyplot as plt

    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(8.5, 4.6), layout="constrained")
    for offset, key, label, color in [
        (-0.18, "baseline_pct", "B baseline", "#356b9a"),
        (0.18, "enhanced_pct", "C brightness augmentation", "#15816e"),
    ]:
        values = [row[key] for row in rows]
        bars = ax.bar(x + offset, values, width=0.34, label=label, color=color)
        ax.bar_label(bars, labels=[f"{v:.2f}%" for v in values], padding=3)
    ax.set_xticks(x, [f"{row['brightness_pct']}%" for row in rows])
    ax.set(xlabel="Input brightness", ylabel="Accuracy (%)", ylim=(0, 110),
           title=f"GTSRB validation accuracy · {rows[0]['images']:,} images per brightness")
    ax.set_yticks(range(0, 101, 20))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def save_brightness_examples(images, labels, path):
    import matplotlib.pyplot as plt

    _, first_indices = np.unique(labels, return_index=True)
    positions = np.linspace(0, len(first_indices) - 1, min(5, len(first_indices)), dtype=int)
    example_indices = first_indices[positions]
    fig, axes = plt.subplots(len(example_indices), 3, squeeze=False,
                             figsize=(5, 1.5 * len(example_indices)), layout="constrained")
    for row, sample_index in enumerate(example_indices):
        for column, factor in enumerate(BRIGHTNESS_LEVELS):
            ax = axes[row, column]
            ax.imshow(images[sample_index] * np.float32(factor), interpolation="nearest")
            ax.set(xticks=[], yticks=[])
            if row == 0:
                ax.set_title(f"{factor:.0%}")
            if column == 0:
                ax.set_ylabel(f"Class {labels[sample_index]}")
    fig.suptitle("GTSRB validation images at three brightness levels")
    fig.savefig(path, dpi=170)
    plt.close(fig)


def train_enhanced(part_b, args, records, x_val, y_val, output):
    import tensorflow as tf

    tf.keras.utils.set_random_seed(args.seed)
    x_train, y_train = part_b.load_split(records, "train")
    model = part_b.build_base_cnn(num_classes=part_b.NUM_CLASSES,
                                  augmentation=not args.no_augment,
                                  learning_rate=args.learning_rate)
    weights = None if args.no_class_weight else part_b.class_weights(y_train)
    train_batches = darkened_training_batches(x_train, y_train, args.batch_size, args.seed)
    del x_train, y_train
    part_b.MODEL_DIR = output / "models"
    part_b.CURVE_DIR = output / "logs"
    part_b.MODEL_PATH = part_b.MODEL_DIR / "enhanced_cnn.keras"
    history = model.fit(train_batches, validation_data=(x_val, y_val),
                        validation_batch_size=args.batch_size, epochs=args.epochs,
                        shuffle=False, class_weight=weights,
                        callbacks=part_b.make_callbacks(), verbose=2)
    part_b.plot_history(history, output / "images" / "enhanced_training_curves.png")
    return int(np.argmax(history.history["val_accuracy"])) + 1


def main():
    args = read_args()
    import tensorflow as tf

    sys.path.insert(0, str(args.project_dir.resolve()))
    import train as part_b
    from data_utils import load_class_names, load_splits

    data_dir = args.data_dir.resolve()
    load_class_names()
    splits = load_splits(data_dir)
    validation_records = splits["val"]
    manifest = [{"image_path": path.relative_to(data_dir).as_posix(), "class_id": str(label)}
                for path, label in validation_records]
    if args.b_validation is not None:
        with args.b_validation.open(encoding="utf-8-sig", newline="") as file:
            original = list(csv.DictReader(file))
        if sorted((row["image_path"], row["class_id"]) for row in original) != sorted(
            (row["image_path"], row["class_id"]) for row in manifest
        ):
            raise SystemExit("These validation images and labels differ from B's manifest.")

    output = args.output.resolve()
    output.mkdir(parents=True)
    images_dir = output / "images"
    images_dir.mkdir()
    with (output / "validation_manifest.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=("image_path", "class_id"))
        writer.writeheader()
        writer.writerows(manifest)

    with args.baseline.open("rb") as file:
        baseline_sha256 = hashlib.file_digest(file, "sha256").hexdigest()
    settings = {
        "baseline_sha256": baseline_sha256,
        "training_images": len(splits["train"]),
        "validation_images": len(validation_records),
        "matched_b_validation_manifest": args.b_validation is not None,
        "brightness_levels": BRIGHTNESS_LEVELS,
        "darkening_probability": DARKEN_PROBABILITY,
        "darkening_range": [DARKEN_MIN, DARKEN_MAX],
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "b_augmentation_enabled": not args.no_augment,
        "class_weights_enabled": not args.no_class_weight,
        "seed": args.seed,
        "tensorflow_version": tf.__version__,
    }
    (output / "settings.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")

    x_val, y_val = part_b.load_split(validation_records, "validation")

    print("[1/3] Evaluate the supplied B checkpoint")
    baseline_model = tf.keras.models.load_model(args.baseline, compile=False)
    expected_shape = (None, part_b.NUM_CLASSES)
    if baseline_model.input_shape[1:] != x_val.shape[1:] or baseline_model.output_shape != expected_shape:
        raise SystemExit("The baseline checkpoint must take GTSRB RGB inputs and return 43 scores.")
    baseline_results = evaluate_brightness(baseline_model, x_val, y_val, args.batch_size)
    (output / "baseline_accuracy.json").write_text(
        json.dumps(baseline_results, indent=2) + "\n", encoding="utf-8"
    )
    print(baseline_results)
    del baseline_model
    save_brightness_examples(x_val, y_val, images_dir / "validation_brightness.png")

    print("[2/3] Train C with random darkening")
    best_epoch = train_enhanced(part_b, args, splits["train"], x_val, y_val, output)
    settings["enhanced_best_epoch"] = best_epoch
    (output / "settings.json").write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    print(f"Best epoch by original-brightness validation accuracy: {best_epoch}")

    print("[3/3] Evaluate C's best checkpoint on the same images")
    enhanced_model = tf.keras.models.load_model(output / "models" / "enhanced_cnn.keras", compile=False)
    enhanced_results = evaluate_brightness(enhanced_model, x_val, y_val, args.batch_size)
    rows = []
    for base, enhanced in zip(baseline_results, enhanced_results, strict=True):
        rows.append({"brightness_pct": base["brightness_pct"], "images": base["total"],
                     "baseline_correct": base["correct"], "enhanced_correct": enhanced["correct"],
                     "baseline_pct": base["accuracy_pct"], "enhanced_pct": enhanced["accuracy_pct"],
                     "difference_pp": enhanced["accuracy_pct"] - base["accuracy_pct"]})
    with (output / "accuracy_comparison.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save_comparison_plot(rows, images_dir / "accuracy_comparison.png")


if __name__ == "__main__":
    main()
