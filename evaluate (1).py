"""Evaluate the two AIT102 checkpoints on paired GTSRB images."""

import argparse
import csv
import importlib.util
import json
from collections import Counter
from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from textwrap import fill

import numpy as np


BRIGHTNESS_LEVELS = (100, 70, 50)
MODELS = ("Baseline CNN", "Brightness-Augmented CNN")
OUTCOMES = ("Both Correct", "Corrected Error", "New Error", "Both Wrong")
OUTCOME_COLUMNS = ("both_correct", "corrected_errors", "new_errors", "both_wrong")
SPLIT_TITLES = {"test": "Final Test Evaluation", "val": "Validation Evaluation"}
OFFICIAL_TRAIN_COUNT = 39_209
PREDICTION_FIELDS = (
    "split", "brightness_pct", "image_path", "true_class_id", "true_class_name",
    "baseline_class_id", "baseline_class_name", "baseline_correct",
    "augmented_class_id", "augmented_class_name", "augmented_correct", "outcome",
)
ACCURACY_FIELDS = (
    "split", "brightness_pct", "model", "correct", "total", "accuracy_pct", "difference_pp",
)
ERROR_FIELDS = (
    "split", "brightness_pct", "total", *OUTCOME_COLUMNS,
    "baseline_correct", "augmented_correct", "net_corrected",
)


@dataclass(frozen=True)
class ImageRecord:
    """Keep stable dataset-relative identifiers alongside filesystem paths."""

    image_path: str
    path: Path
    class_id: int


def find_input(root, filename, explicit=None, parent=None):
    """Resolve an explicit input or find a unique match in the project tree."""
    if explicit is not None:
        if not explicit.is_file():
            raise FileNotFoundError(f"Required file not found: {explicit}")
        return explicit.resolve()
    matches = sorted({
        path.resolve() for path in root.rglob(filename)
        if path.is_file() and (parent is None or path.parent.name == parent)
    })
    if not matches:
        raise FileNotFoundError(f"Could not find {filename} under {root}")
    if len(matches) > 1:
        raise ValueError(f"Multiple matches for {filename}; specify its path: {matches}")
    return matches[0]


def read_manifest(path, class_names):
    """Read and validate A's image_path,class_id manifest."""
    labels = {}
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = csv.DictReader(file)
        if not {"image_path", "class_id"}.issubset(rows.fieldnames or []):
            raise ValueError(f"{path}: expected image_path and class_id columns")
        for line, row in enumerate(rows, start=2):
            raw_path = (row["image_path"] or "").strip()
            image_path = PurePosixPath(raw_path)
            if (not image_path.parts or image_path.is_absolute() or ".." in image_path.parts
                    or "\\" in raw_path or ":" in raw_path):
                raise ValueError(f"{path}:{line}: invalid relative image_path {raw_path!r}")
            key = image_path.as_posix()
            label = int(row["class_id"] or "-1")
            if label not in class_names or key in labels:
                raise ValueError(f"{path}:{line}: unknown class ID or repeated path for {key}")
            labels[key] = label
    if not labels:
        raise ValueError(f"Empty image manifest: {path}")
    return labels


def find_data_root(project_root, manifest, explicit=None):
    """Locate a dataset root using the directory of the first manifest image."""
    if explicit is not None:
        return explicit.resolve()
    first = PurePosixPath(next(iter(manifest)))
    anchors = project_root.rglob(first.name)
    candidates = sorted({
        path.parents[len(first.parts) - 1].resolve() for path in anchors
        if path.is_file() and path.parts[-len(first.parts):] == first.parts
    })
    if not candidates:
        raise FileNotFoundError(
            f"No GTSRB images found under {project_root} (expected {first}). "
            "Extract the official archive or pass --data-root. No split was substituted."
        )
    if len(candidates) > 1:
        raise ValueError(f"Multiple GTSRB roots; pass --data-root: {candidates}")
    return candidates[0]


def resolve_records(manifest, data_root):
    """Require every listed image before starting inference."""
    records = []
    resolved_paths = set()
    for image_path, label in manifest.items():
        path = (data_root / image_path).resolve()
        if not path.is_relative_to(data_root):
            raise ValueError(f"Image resolves outside the data root: {image_path}")
        if not path.is_file():
            raise FileNotFoundError(f"Manifest image not found: {path}")
        if path in resolved_paths:
            raise ValueError(f"Multiple manifest entries resolve to {path}")
        resolved_paths.add(path)
        records.append(ImageRecord(image_path, path, label))
    return records


def verify_test_manifest(manifests, class_names, data_root):
    """Check holdout IDs and compare against official annotations when available."""
    test = manifests["test"]
    if set(test.values()) != set(class_names):
        raise ValueError("The Part A test manifest must cover all class IDs.")
    # *** Keep test image paths separate from training and validation. ***
    for split in ("train", "val"):
        overlap = set(test).intersection(manifests[split])
        if overlap:
            raise ValueError(f"Test and {split} overlap: {min(overlap)}")
    # *** Look for the official labels where Part A's data loader looks for them. ***
    sample_path = data_root / next(iter(test))
    folders = (data_root, data_root / "GTSRB", sample_path.parent, sample_path.parent.parent)
    annotation_files = {folder / "GT-final_test.csv" for folder in folders}
    for official in sorted(path for path in annotation_files if path.is_file()):
        with official.open(encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file, delimiter=";")
            labels = {row["Filename"].strip(): int(row["ClassId"]) for row in reader}
        observed = {PurePosixPath(path).name: label for path, label in test.items()}
        if len(observed) != len(test) or observed != labels:
            raise ValueError(f"Part A test paths or class IDs disagree with {official}")
        print(f"Official test filenames and labels verified against {official}", flush=True)


def exclude_training_duplicates(records, data_root):
    """Exclude exact test copies found anywhere in the official training release."""
    base = data_root / "GTSRB" if (data_root / "GTSRB").is_dir() else data_root
    candidates = (base / "Final_Training" / "Images", base / "Training")
    training_images = [sorted(folder.glob("*/*.ppm")) for folder in candidates]
    full_releases = [paths for paths in training_images if len(paths) == OFFICIAL_TRAIN_COUNT]
    if not full_releases:
        raise FileNotFoundError(
            f"Independence check needs the full official training release "
            f"({OFFICIAL_TRAIN_COUNT:,} PPM images) "
            f"in {candidates[0]} or {candidates[1]}. No split was substituted."
        )

    def sha256(path):
        with path.open("rb") as file:
            return file_digest(file, "sha256").digest()

    # *** Use the full release because Part A takes both training and validation images from it. ***
    # *** Compare file contents so renamed copies do not slip into the test set. ***
    training_hashes = {sha256(path) for paths in full_releases for path in paths}
    confirmed = []
    for record in records:
        if sha256(record.path) in training_hashes:
            print(f"Excluded exact training-release copy: {record.image_path}", flush=True)
        else:
            confirmed.append(record)
    print(f"Exact-file audit retained {len(confirmed):,}/{len(records):,} test images.", flush=True)
    if {record.class_id for record in confirmed} != {record.class_id for record in records}:
        raise ValueError("Exact-file exclusions removed all examples of a test class.")
    return confirmed


def load_preprocess(part_a):
    """Load A's original image preprocessor without changing ABC files."""
    path = part_a / "utils.py"
    if not path.is_file():
        raise FileNotFoundError(f"Part A preprocessor not found: {path}")
    # *** Reuse Part A's resizing and pixel scaling to match the models' expected inputs. ***
    spec = importlib.util.spec_from_file_location("ait102_part_a_utils", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.preprocess, module.IMAGE_SIZE


def apply_brightness(images, brightness_pct):
    """Scale A's normalized RGB data as in C's evaluate_brightness()."""
    if brightness_pct not in BRIGHTNESS_LEVELS:
        raise ValueError(f"Brightness must be one of {BRIGHTNESS_LEVELS}")
    # *** Keep the original pixels at 100% and scale them down for lower brightness. ***
    return images if brightness_pct == 100 else images * np.float32(brightness_pct / 100)


def classify_outcome(baseline_correct, augmented_correct):
    """Classify a pair of predictions by their agreement with ground truth."""
    # *** Augmentation fixes an error when only the augmented model gets the image right. ***
    if baseline_correct:
        return "Both Correct" if augmented_correct else "New Error"
    return "Corrected Error" if augmented_correct else "Both Wrong"


def accuracy_pct(correct, total):
    """Calculate accuracy on the percentage scale."""
    if not 0 <= correct <= total or total == 0:
        raise ValueError("Accuracy requires 0 <= correct <= total and a positive total.")
    return 100 * correct / total


def predict_ids(model, inputs, num_classes):
    """Take the top-1 class from one inference batch."""
    # *** Turn off training behavior while getting one score per class. ***
    scores = np.asarray(model(inputs, training=False))
    if scores.shape != (len(inputs), num_classes) or not np.isfinite(scores).all():
        raise ValueError("Model returned an invalid batch of class scores.")
    return scores.argmax(axis=1)


def evaluate_pairs(records, preprocess, models, class_names, split, batch_size=64):
    """Decode each image once and feed identical RGB batches to both checkpoints."""
    if batch_size < 1:
        raise ValueError("Batch size must be positive.")
    predictions = {level: [] for level in BRIGHTNESS_LEVELS}
    for start in range(0, len(records), batch_size):
        batch = records[start:start + batch_size]
        images = []
        for record in batch:
            try:
                images.append(preprocess(record.path))
            except OSError as exc:
                raise ValueError(f"Cannot decode {record.image_path}: {exc}") from exc
        images = np.stack(images)
        for level in BRIGHTNESS_LEVELS:
            # *** Give both models the same batch and start each level from the original brightness. ***
            inputs = apply_brightness(images, level)
            baseline, augmented = (predict_ids(model, inputs, len(class_names)) for model in models)
            for record, base_id, aug_id in zip(batch, baseline, augmented, strict=True):
                true_id = record.class_id
                base_ok, aug_ok = int(base_id == true_id), int(aug_id == true_id)
                predictions[level].append(dict(
                    split=split, brightness_pct=level, image_path=record.image_path,
                    true_class_id=true_id, true_class_name=class_names[true_id],
                    baseline_class_id=int(base_id), baseline_class_name=class_names[base_id],
                    baseline_correct=base_ok, augmented_class_id=int(aug_id),
                    augmented_class_name=class_names[aug_id], augmented_correct=aug_ok,
                    outcome=classify_outcome(base_ok, aug_ok),
                ))
        done = start + len(batch)
        if done == len(records) or start // batch_size % 32 == 31:
            print(f"Evaluated {done:,}/{len(records):,} images at all brightness levels", flush=True)
    return [row for level in BRIGHTNESS_LEVELS for row in predictions[level]]


def summarize(predictions, records, split):
    """Check pairing, then derive six accuracy rows and three error rows."""
    expected = {record.image_path: record.class_id for record in records}
    groups = {level: {} for level in BRIGHTNESS_LEVELS}
    for row in predictions:
        level, path = row["brightness_pct"], row["image_path"]
        if level not in groups or path in groups[level]:
            raise ValueError(f"Unexpected or repeated prediction for {path} at {level}%")
        if (path not in expected or row["true_class_id"] != expected[path]
                or row["split"] != split):
            raise ValueError(f"Prediction does not match the evaluation manifest: {path}")
        groups[level][path] = row

    accuracy_rows, error_rows = [], []
    for level, group in groups.items():
        if group.keys() != expected.keys():
            raise ValueError(f"Missing predictions at {level}% brightness")
        counts = Counter(row["outcome"] for row in group.values())
        baseline = sum(row["baseline_correct"] for row in group.values())
        augmented = sum(row["augmented_correct"] for row in group.values())
        both, corrected, new, wrong = (counts[name] for name in OUTCOMES)
        total = len(expected)
        net = corrected - new
        # *** Check that the paired error counts agree with both models' correct totals. ***
        if (both + corrected + new + wrong != total or baseline != both + new
                or augmented != both + corrected or net != augmented - baseline):
            raise ValueError(f"Error counts and accuracy disagree at {level}% brightness")
        # *** Divide each model's correct count by the same image total for a fair comparison. ***
        for model, correct in zip(MODELS, (baseline, augmented), strict=True):
            accuracy_rows.append(dict(
                split=split, brightness_pct=level, model=model, correct=correct, total=total,
                accuracy_pct=round(accuracy_pct(correct, total), 8),
                difference_pp=round(100 * net / total, 8),
            ))
        error_rows.append(dict(
            split=split, brightness_pct=level, total=total, both_correct=both,
            corrected_errors=corrected, new_errors=new, both_wrong=wrong,
            baseline_correct=baseline, augmented_correct=augmented, net_corrected=net,
        ))
    return accuracy_rows, error_rows


def write_csv(path, fields, rows):
    """Write a stable UTF-8 CSV schema for Part E."""
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def save_charts(output, accuracy_rows, error_rows, split):
    """Render the requested accuracy comparison, trend, and error counts."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator, PercentFormatter, StrMethodFormatter

    levels = sorted(BRIGHTNESS_LEVELS)
    labels = [f"{level}%" for level in levels]
    positions = np.arange(len(labels))
    model_colors = ("#2563EB", "#F97316")
    text_color = "#172033"
    neutral_color = "#64748b"
    suffix = " (Validation)" if split == "val" else ""
    accuracy_by_model = {(row["model"], row["brightness_pct"]): row["accuracy_pct"]
                         for row in accuracy_rows}
    series = [[accuracy_by_model[model, level] for level in levels] for model in MODELS]
    error_by_level = {row["brightness_pct"]: row for row in error_rows}

    # *** Keep axis labels and grid lines consistent across all three figures. ***
    def style_axis(ax, ylabel):
        ax.set(xlabel="Input brightness", ylabel=ylabel)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e4e9f0", linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#a9b4c5")
        ax.tick_params(axis="both", colors=text_color, length=3)

    for filename, title in (
        ("accuracy_comparison", "Model Accuracy Comparison"),
        ("brightness_accuracy", "Accuracy Under Different Brightness Levels"),
    ):
        comparison = filename == "accuracy_comparison"
        fig, ax = plt.subplots(figsize=(8.4, 4.5), layout="constrained")
        for position, (model, values, color) in enumerate(zip(MODELS, series, model_colors)):
            if comparison:
                bars = ax.bar(positions + (position - 0.5) * 0.36, values, width=0.36,
                              label=model, color=color)
                ax.bar_label(bars, fmt="%.4f%%", padding=4, color=text_color)
            else:
                ax.plot(levels, values, marker=("o", "D")[position], markersize=(7, 5)[position],
                        linewidth=2, label=model, color=color)
                for index, (level, value) in enumerate(zip(levels, values)):
                    other_value = series[1 - position][index]
                    above = value > other_value or (value == other_value and position == 0)
                    ax.annotate(f"{value:.4f}%", (level, value),
                                xytext=(0, 15 if above else -8),
                                textcoords="offset points", ha="center",
                                va="bottom" if above else "top", color=text_color)
        if comparison:
            ax.set_ylim(0, 109)
            ax.set_yticks(range(0, 101, 20))
            ax.set_xticks(positions, labels)
        else:
            lowest, highest = min(map(min, series)), max(map(max, series))
            # *** Leave room for labels and keep small differences in perspective. ***
            padding = max(0.5, (highest - lowest) * 0.35)
            lower, upper = max(0, lowest - padding), min(100, highest + padding)
            ax.set_ylim(lower, upper)
            ax.set_xlim(levels[0] - 5, levels[-1] + 5)
            ax.set_xticks(levels, labels)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
            if lower > 0:
                ax.text(0.99, 0.035, "Zoomed Y-axis", transform=ax.transAxes,
                        ha="right", va="bottom", color=neutral_color, fontsize=9)
        style_axis(ax, "Accuracy (%)")
        if comparison:
            ax.get_ygridlines()[-1].set_visible(False)
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False)
        fig.suptitle(title + suffix, fontsize=16, fontweight="semibold", color=text_color)
        fig.savefig(output / f"{filename}.png", dpi=240)
        plt.close(fig)

    fig, (correct_ax, error_ax) = plt.subplots(1, 2, figsize=(10, 4.6), layout="constrained",
                                              width_ratios=(1, 1.45))
    bars = correct_ax.bar(positions, [error_by_level[level]["both_correct"] for level in levels],
                          width=0.56, color=neutral_color)
    correct_ax.bar_label(bars, fmt=StrMethodFormatter("{x:,.0f}"), padding=4, color=text_color)
    correct_ax.set_title("Both Correct", color=text_color)
    # *** When only one model gets the image right, use that model's color. ***
    error_labels = ("Corrected Error\nAugmented correct", "New Error\nBaseline correct", "Both Wrong")
    for index, (column, outcome, color) in enumerate(zip(
        OUTCOME_COLUMNS[1:], error_labels, (model_colors[1], model_colors[0], neutral_color),
    )):
        bars = error_ax.bar(positions + (index - 1) * 0.24,
                            [error_by_level[level][column] for level in levels],
                            width=0.21, color=color, label=outcome)
        error_ax.bar_label(bars, fmt=StrMethodFormatter("{x:,.0f}"), padding=4,
                           fontsize=9, color=text_color)
    error_ax.set_title("At Least One Prediction Wrong", color=text_color)
    error_ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3,
                    frameon=False, fontsize=9)
    for ax in (correct_ax, error_ax):
        style_axis(ax, "Images")
        ax.set_xticks(positions, labels)
        ax.margins(y=0.14)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    fig.suptitle("Error Distribution by Brightness Level" + suffix, fontsize=16,
                 fontweight="semibold", color=text_color)
    fig.savefig(output / "error_distribution.png", dpi=240)
    plt.close(fig)


def save_examples(output, predictions, records, preprocess, split):
    """Save the first real example of each observed error type per brightness."""
    import matplotlib.pyplot as plt

    output.mkdir()
    paths = {record.image_path: record.path for record in records}
    selected = {}
    for row in predictions:
        if row["outcome"] != "Both Correct":
            key = row["brightness_pct"], row["outcome"]
            selected.setdefault(key, row)

    for (level, outcome), row in selected.items():
        fig, ax = plt.subplots(figsize=(6.4, 4.8))
        fig.subplots_adjust(left=0.08, right=0.92, top=0.77, bottom=0.30)
        image = apply_brightness(preprocess(paths[row["image_path"]]), level)
        ax.imshow(image, interpolation="nearest")
        ax.axis("off")
        fig.suptitle(f"{SPLIT_TITLES[split]}\n{outcome} · {level}% brightness", y=0.95)
        for index, (label, key) in enumerate((
            ("Ground truth", "true"), ("Baseline", "baseline"), ("Augmented", "augmented"),
        )):
            text = f"{label} [{row[key + '_class_id']}]  {row[key + '_class_name']}"
            fig.text(0.07, 0.25 - 0.065 * index, fill(text, 82), fontsize=10, va="top")
        fig.text(0.07, 0.035, row["image_path"], fontsize=8)
        filename = f"{level}_{outcome.lower().replace(' ', '_')}.png"
        fig.savefig(output / filename, dpi=150)
        plt.close(fig)


def export_results(output, predictions, records, preprocess, split):
    """Stage CSVs and figures before publishing them to the results folder."""
    accuracy_rows, error_rows = summarize(predictions, records, split)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".part_d_", dir=output) as temporary:
        stage = Path(temporary)
        # *** Save individual predictions so readers can check the summary counts. ***
        write_csv(stage / "predictions.csv", PREDICTION_FIELDS, predictions)
        write_csv(stage / "accuracy_summary.csv", ACCURACY_FIELDS, accuracy_rows)
        write_csv(stage / "error_analysis.csv", ERROR_FIELDS, error_rows)
        save_charts(stage, accuracy_rows, error_rows, split)
        examples = stage / "error_examples"
        save_examples(examples, predictions, records, preprocess, split)
        for path in stage.iterdir():
            if path.is_file():
                path.replace(output / path.name)
        destination = output / examples.name
        destination.mkdir(exist_ok=True)
        for level in BRIGHTNESS_LEVELS:
            for outcome in OUTCOMES[1:]:
                filename = f"{level}_{outcome.lower().replace(' ', '_')}.png"
                example = examples / filename
                if example.exists():
                    example.replace(destination / filename)
                else:
                    (destination / filename).unlink(missing_ok=True)
    return accuracy_rows, error_rows


def run_evaluation(args):
    """Resolve inputs, load the original checkpoints, and export Part D artifacts."""
    root = args.project_root.resolve()
    class_file = find_input(root, "class_names.json",
                            args.part_a / "class_names.json" if args.part_a else None)
    part_a = class_file.parent
    with class_file.open(encoding="utf-8") as file:
        class_names = {int(key): name for key, name in json.load(file).items()}
    if set(class_names) != set(range(43)) or not all(
        isinstance(name, str) and name.strip() for name in class_names.values()
    ):
        raise ValueError(f"{class_file} must name all 43 GTSRB classes.")
    split_dir = args.manifest_dir or part_a / "splits"
    # *** The test run also reads the other lists to check for shared paths. ***
    needed = ("train", "val", "test") if args.split == "test" else ("val",)
    manifests = {split: read_manifest(split_dir / f"{split}.csv", class_names) for split in needed}
    manifest = manifests[args.split]
    data_root = find_data_root(root, manifest, args.data_root)
    records = resolve_records(manifest, data_root)
    if args.split == "test":
        verify_test_manifest(manifests, class_names, data_root)
        records = exclude_training_duplicates(records, data_root)
    baseline = find_input(root, "base_cnn.keras", args.baseline, parent="models")
    augmented = find_input(root, "enhanced_cnn.keras", args.augmented, parent="models")
    preprocess, (width, height) = load_preprocess(part_a)

    import tensorflow as tf

    if baseline == augmented:
        raise ValueError("Provide two distinct model checkpoints.")
    # *** Load the saved CNNs for prediction without setting up training. ***
    models = [tf.keras.models.load_model(path, compile=False) for path in (baseline, augmented)]
    for model, path in zip(models, (baseline, augmented), strict=True):
        if model.input_shape[1:] != (height, width, 3) or model.output_shape[1:] != (43,):
            raise ValueError(f"Incompatible model input or output shape: {path}")
    print(f"{SPLIT_TITLES[args.split]} | {len(records):,} images | {split_dir / (args.split + '.csv')}")
    if args.split == "val":
        print(f"Validation evaluation requested because: {args.validation_reason}")
    print(f"Baseline checkpoint: {baseline}\nAugmented checkpoint: {augmented}", flush=True)
    predictions = evaluate_pairs(records, preprocess, models, class_names, args.split, args.batch_size)
    accuracy_rows, _ = export_results(args.output, predictions, records, preprocess, args.split)
    for row in accuracy_rows:
        print(f"{row['brightness_pct']:>3}% | {row['model']} | {row['accuracy_pct']:.4f}% "
              f"({row['correct']:,}/{row['total']:,})")
    print(f"Results saved to {args.output.resolve()}")


def main(argv=None):
    """Parse CLI options and report actionable input errors."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd(),
                        help="Search root for extracted ABC files, models, and GTSRB")
    parser.add_argument("--part-a", type=Path, help="Directory with A's class_names.json and utils.py")
    parser.add_argument("--manifest-dir", type=Path, help="Directory with A's split CSV files")
    parser.add_argument("--data-root", type=Path, help="Directory relative to manifest image paths")
    parser.add_argument("--baseline", type=Path, help="Override the discovered baseline checkpoint")
    parser.add_argument("--augmented", type=Path, help="Override the discovered augmented checkpoint")
    parser.add_argument("--split", choices=SPLIT_TITLES, default="test")
    parser.add_argument("--validation-reason", help="Reason the independent test is unavailable")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--output", type=Path, help="Output directory (test default: D/results)")
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")
    if args.split == "val" and (not args.validation_reason or args.output is None):
        parser.error("Validation Evaluation requires --validation-reason and a separate --output.")
    if args.output is None:
        args.output = Path(__file__).resolve().parent / "results"
    elif args.split == "val" and args.output.resolve() == Path(__file__).resolve().parent / "results":
        parser.error("Choose a separate --output for Validation Evaluation.")
    try:
        run_evaluation(args)
    except (OSError, ValueError, ImportError) as exc:
        parser.exit(1, f"Part D evaluation failed: {exc}\n")


if __name__ == "__main__":
    main()
