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


def refresh_reports(output):
    """Rebuild derived reports from the three saved CSVs without running either CNN."""
    output = Path(output)

    def read_rows(filename):
        with (output / filename).open(encoding="utf-8", newline="") as source:
            return list(csv.DictReader(source))

    accuracy = read_rows("accuracy_summary.csv")
    errors = read_rows("error_analysis.csv")
    predictions = read_rows("predictions.csv")
    splits = {row["split"] for table in (accuracy, errors, predictions) for row in table}
    if len(splits) != 1:
        raise ValueError("Use CSV files from one evaluation split.")
    split = splits.pop()

    # *** Count each model's correct predictions within the same true class. ***
    groups = {}
    for row in predictions:
        key = (int(row["brightness_pct"]), int(row["true_class_id"]))
        group = groups.setdefault(key, dict(brightness=key[0], class_id=key[1],
                                            class_name=row["true_class_name"], baseline_total=0,
                                            baseline_correct=0, augmented_total=0, augmented_correct=0))
        for model in ("baseline", "augmented"):
            group[f"{model}_total"] += 1
            group[f"{model}_correct"] += int(row[f"{model}_correct"])
    classes = [groups[key] for key in sorted(groups)]
    for row in classes:
        for model in ("baseline", "augmented"):
            row[f"{model}_accuracy"] = accuracy_pct(row[f"{model}_correct"], row[f"{model}_total"])
    fields = ("brightness", "class_id", "class_name", "baseline_total", "baseline_correct",
              "baseline_accuracy", "augmented_total", "augmented_correct", "augmented_accuracy")
    with TemporaryDirectory(dir=output) as temporary:
        stage = Path(temporary)
        write_csv(stage / "per_class_accuracy.csv", fields, classes)
        save_charts(stage, accuracy, errors, classes, split)
        for path in stage.iterdir():
            path.replace(output / path.name)
    (output / "accuracy_comparison.png").unlink(missing_ok=True)


def save_charts(output, accuracy_rows, error_rows, classes, split):
    """Draw the three reports using saved percentages and paired prediction counts."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    levels = sorted(BRIGHTNESS_LEVELS)
    labels = [f"{level}%" for level in levels]
    colors = ("#628FD0", "#E9A15B")
    model_labels = ("Baseline CNN", "Augmented CNN")
    suffix = " (Validation)" if split == "val" else ""

    def finish(fig, ax, title, filename):
        ax.set_title(title + suffix, fontsize=15, weight="semibold", pad=14, color="#253449")
        ax.spines[["top", "right"]].set_visible(False)
        fig.savefig(output / filename, dpi=240)
        plt.close(fig)

    values = {(row["model"], int(row["brightness_pct"])): float(row["accuracy_pct"])
              for row in accuracy_rows}
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for index, model in enumerate(MODELS):
        series = [values[model, level] for level in levels]
        ax.plot(levels, series, marker=("o", "D")[index], markersize=(8, 5)[index],
                linewidth=2.3, label=model_labels[index], color=colors[index])
        for level, value in zip(levels, series):
            other = values[MODELS[1 - index], level]
            above = value > other or (value == other and index == 0)
            ax.annotate(f"{value:.4f}%", (level, value), ha="center",
                        va="bottom" if above else "top", xytext=(0, 8 if above else -8),
                        textcoords="offset points", fontsize=9)
    low, high = min(values.values()), max(values.values())
    pad = max(0.5, (high - low) * 0.35)
    ax.set(ylim=(max(0, low - pad), min(100, high + pad)), xlim=(44, 106),
           xlabel="Input brightness", ylabel="Accuracy (%)")
    ax.set_xticks(levels, labels)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.grid(axis="y", color="#E3E7EB")
    ax.text(0.99, 0.03, "Detail scale", transform=ax.transAxes, ha="right", color="#526175")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False)
    finish(fig, ax, "Accuracy Under Different Brightness Levels", "brightness_accuracy.png")

    save_error_heatmap(output, error_rows, split)

    hardest = sorted((row for row in classes if row["brightness"] == 50),
                     key=lambda row: (row["baseline_accuracy"], row["class_id"]))[:10]
    fig, ax = plt.subplots(figsize=(9.5, 6.3), layout="constrained")
    positions = np.arange(len(hardest))
    for i, model in enumerate(("baseline", "augmented")):
        bars = ax.barh(positions + (i - 0.5) * 0.36,
                       [row[f"{model}_accuracy"] for row in hardest], height=0.34,
                       label=model_labels[i], color=colors[i])
        ax.bar_label(bars, fmt="%.1f%%", label_type="center", fontsize=8)
    ax.set_yticks(positions, [fill(row["class_name"], 32) for row in hardest])
    ax.invert_yaxis()
    ax.set(xlim=(0, 100), xlabel="Accuracy (%)")
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#E3E7EB")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=2, frameon=False)
    finish(fig, ax, "Per-Class Accuracy at 50% Brightness", "per_class_accuracy.png")


def save_error_heatmap(output, error_rows, split):
    """Plot paired outcome counts and their share of each brightness group."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgb

    levels = sorted(BRIGHTNESS_LEVELS)
    labels = [f"{level}%" for level in levels]
    by_level = {int(row["brightness_pct"]): row for row in error_rows}
    row_colors = ("#79BE98", "#E9A15B", "#628FD0", "#DF8580")
    totals = [int(by_level[level]["total"]) for level in levels]
    dataset = "validation" if split == "val" else "test"
    if len(set(totals)) == 1:
        subtitle = f"{totals[0]:,} {dataset} images per brightness level"
    else:
        subtitle = f"{dataset.capitalize()} images: " + ", ".join(
            f"{level}% ({total:,})" for level, total in zip(levels, totals)
        )
    fig, ax = plt.subplots(figsize=(9.2, 6.3))
    fig.subplots_adjust(left=0.13, right=0.87, top=0.83, bottom=0.26)
    fig.suptitle("Error Pattern Heatmap" + (" (Validation)" if split == "val" else ""),
                 y=0.96, fontsize=15, weight="semibold", color="#253449")
    ax.set_title(subtitle, fontsize=11, pad=10, color="#37465A")
    cells = np.ones((len(OUTCOMES), len(levels), 3))
    for i, (column, color) in enumerate(zip(OUTCOME_COLUMNS, row_colors)):
        counts = [int(by_level[level][column]) for level in levels]
        for j, count in enumerate(counts):
            # *** Scale shading within each row so rare errors remain visible. ***
            strength = 0.2 + 0.8 * count / max(1, max(counts))
            cells[i, j] -= strength * (1 - np.array(to_rgb(color)))
            percentage = 100 * count / totals[j]
            ax.text(j, i, f"{count:,}\n({percentage:.2f}%)", ha="center", va="center", fontsize=13, color="#192430")
    ax.imshow(cells, aspect="auto", interpolation="nearest")
    ax.set_xticks(range(len(levels)), labels)
    ax.set_yticks(range(len(OUTCOMES)), OUTCOMES)
    ax.set_xticks(np.arange(-0.5, len(levels)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(OUTCOMES)), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="both", length=0)
    ax.spines[:].set_visible(False)
    ax.set_xlabel("Input brightness", labelpad=5)
    fig.text(0.30, 0.145, "Both Correct: Both models predict correctly.\n"
             "Corrected Error: Baseline wrong, Augmented correct.", fontsize=9.5, linespacing=1.5, va="top", ha="center")
    fig.text(0.70, 0.145, "New Error: Baseline correct, Augmented wrong.\n"
             "Both Wrong: Both models predict incorrectly.", fontsize=9.5, linespacing=1.5, va="top", ha="center")
    fig.text(0.5, 0.043, "Cells show image counts and percentages. "
             "Color intensity is relative within each row, not across categories.",
             fontsize=9, color="#37465A", ha="center")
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
        refresh_reports(stage)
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
    (output / "accuracy_comparison.png").unlink(missing_ok=True)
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
