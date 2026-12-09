# AIT102 Part D · Model Evaluation and Error Analysis

Part D compares the Baseline CNN and Brightness-Augmented CNN on the same GTSRB images. At each brightness level (100%, 70%, and 50%), both models receive the same input batches and ground-truth labels.

## Inputs and dependencies

Extract Parts A, B, and C and `models(2).zip` under a common search directory. You can keep their original subdirectories. The baseline checkpoint in `curves(2).zip` is byte-for-byte identical to the one in `models(2).zip`. The curves archive also contains B's training records. If both copies are present, use `--baseline` to select either one.

| Source | Required files |
| --- | --- |
| Part A | `utils.py`, `class_names.json`, `splits/train.csv`, `splits/val.csv`, and `splits/test.csv` |
| Part B | `models/base_cnn.keras` |
| Part C | `C_results_latest_B/models/enhanced_cnn.keras` |
| GTSRB | Official test images and labels, plus the full official training image release for checking exact duplicates |

Extract the three official GTSRB archives into a single data directory, such as `data_full`, and preserve their relative paths. The paths in `splits/test.csv` refer to `GTSRB/Final_Test/Images/*.ppm` under that directory. The training image directory must contain 39,209 PPM images at `GTSRB/Final_Training/Images` or `GTSRB/Training`. The archives are also listed in Part A's README. [Training archive](https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/GTSRB_Final_Training_Images.zip) · [Test images](https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/GTSRB_Final_Test_Images.zip) · [Test labels](https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/GTSRB_Final_Test_GT.zip)

Use Python 3.11 or newer and a TensorFlow package that supports your platform and Python version. The reported run used Linux CPU and Python 3.12.14 with the following package versions.

```bash
python -m pip install tensorflow-cpu==2.21.0 keras==3.16.0 numpy==2.3.5 Pillow==13.0.0 matplotlib==3.10.8
```

On other platforms, use the equivalent `tensorflow` package version where available and keep the model and data inputs the same.

## Run the evaluation

Run the command from the directory containing `D/`. Replace `./extracted_abc` with the common parent of the extracted ABC files and dataset.

```bash
python D/evaluate.py --project-root ./extracted_abc
```

When files live in different directories or when multiple files have the same name, specify their locations with `--part-a`, `--manifest-dir`, `--data-root`, `--baseline`, or `--augmented`. Run `python D/evaluate.py --help` to see all options. Results go to `D/results` by default. Use `--output` to choose a different directory.

The default test run raises an error for missing files, invalid labels, duplicate paths, or paths shared between the test manifest and the training or validation manifests. If the independent test images are unavailable and real validation images are available, state the reason and write the validation results to a separate directory.

```bash
python D/evaluate.py --project-root ./extracted_abc --data-root ./data_full --split val --validation-reason "Official test images unavailable" --output ./validation_results
```

Validation plot titles include **(Validation)**. The three core CSVs use `split=val`. To use the 7,830 validation images from Part C, pass the corresponding full Part A validation manifest with `--manifest-dir`. Part A's bundled earlier manifest lists 5,280 validation images and may use a different training directory name.

## Test set and reproducibility

The official GTSRB test set contains **12,630 images** across 43 classes. All filenames and labels match Part A's `splits/test.csv`. A SHA-256 check found eight stop-sign test images that were byte-for-byte identical to training images. Part D filters those eight images during evaluation and uses **12,622 images per run**. The original manifests are preserved. The excluded filenames are `00666.ppm`, `02291.ppm`, `03546.ppm`, `03594.ppm`, `04548.ppm`, `09384.ppm`, `09575.ppm`, and `11906.ppm`. The hash check detects exact file copies. Visually similar images and different frames of the same sign may still exist.

Rebuilding the splits with the full official archives and Part A's fixed seed produced 31,379 training, 7,830 validation, and 12,630 test entries. The rebuilt training and validation manifests share no paths with the test manifest. Part B's `train.py` and Part C's `C_experiment/code/run_experiment.py` use training and validation images for fitting and checkpoint selection. Both monitor `val_accuracy` at original brightness. Part A's loader also checks test labels and image paths when loading the splits. The historical checks rely on the submitted code, checkpoints, and experiment records because the archives contain no per-image training logs.

Part D calls Part A's `utils.py::preprocess` directly. It applies EXIF orientation, converts to RGB, resizes to 32 × 32 with bilinear interpolation, and divides by 255 to produce `float32` inputs. Part D's `apply_brightness` follows Part C's `run_experiment.py::evaluate_brightness` and multiplies the preprocessed pixels by `float32` factors of 1.0, 0.7, or 0.5. The original checkpoints are loaded with `compile=False`. Inference uses `training=False` and takes the class with the highest score as the top-1 prediction.

| Model file | SHA-256 |
| --- | --- |
| `base_cnn.keras` | `6ab2060b00f8063f6fcd5ea2bf785d3eb4f503dd324c6caf814e4bb29dd733fe` |
| `enhanced_cnn.keras` | `400c376d1edc84abc2efe3dd94ebe1c71281c9cc22643554c415e8d1eb2b312c` |

## Final test results

| Brightness | Baseline CNN | Brightness-Augmented CNN | Augmented minus baseline (pp) | Corrected errors | New errors |
| --- | ---: | ---: | ---: | ---: | ---: |
| 100% | 97.7341% | 96.3397% | −1.3944 | 84 | 260 |
| 70% | 97.3380% | 96.4190% | −0.9190 | 112 | 228 |
| 50% | 96.1179% | 96.0783% | −0.0396 | 217 | 222 |

`brightness_accuracy.png` uses a labeled, data-dependent accuracy axis and labels each plotted value. The baseline has higher accuracy at all three levels. From 100% to 50% brightness, baseline accuracy falls by 1.6162 percentage points and augmented accuracy falls by 0.2614 percentage points. At 50%, the models are closest. The augmented model gets five fewer images correct.

Part C observed gains at 70% and 50% brightness on its 7,830 validation images. Part D uses a separate official test set and the same preprocessing, brightness factors, and accuracy calculation. Differences in images and class composition, as well as the use of validation data for checkpoint selection, can affect how results compare across these splits.

## Outputs and Part E integration

| File | Contents |
| --- | --- |
| `results/accuracy_summary.csv` | Six rows keyed by `(split, brightness_pct, model)`. `correct` and `total` are image counts, and `accuracy_pct` is on the 0–100 scale. `difference_pp` contains augmented accuracy minus baseline accuracy in percentage points and is repeated for both rows at the same brightness. |
| `results/predictions.csv` | One row per `(split, brightness_pct, image_path)`, with the true class, both predicted classes, two binary correctness fields, and the paired outcome. Image paths are relative to the GTSRB data root. |
| `results/error_analysis.csv` | Three rows keyed by `(split, brightness_pct)`. The paired outcome counts are `both_correct`, `corrected_errors`, `new_errors`, and `both_wrong`. `net_corrected` equals corrected errors minus new errors and augmented correct predictions minus baseline correct predictions. |
| `results/brightness_accuracy.png` | Overall accuracy at 50%, 70%, and 100% brightness. The vertical scale is zoomed and points are labeled to four decimal places. |
| `results/error_distribution.png` | Error Pattern Heatmap. Each cell gives the exact image count. Darker shading indicates a higher count within the same outcome row. |
| `results/per_class_accuracy.csv` | Per-class totals, correct counts, and accuracy (%) for each model at each brightness. Join `brightness` to `brightness_pct`. The class name comes from the true label in predictions, originally read from Part A’s `class_names.json`. The split is inherited from the source results directory. |
| `results/per_class_accuracy.png` | The ten classes with the lowest baseline accuracy at 50% brightness, ordered by baseline accuracy and then class ID. Paired bars share a 0–100% axis. |
| `results/error_examples/` | The first observed example in manifest order for each error category and brightness level. Each figure displays a real model input with its ground-truth class, both predicted classes, brightness, and relative image path. |

To refresh just the three figures and the derived class CSV from the saved core CSVs, run this command from the directory containing `D/`. It requires NumPy and Matplotlib only.

```bash
python -c "from D.evaluate import refresh_reports; refresh_reports('D/results')"
```

For Part E, filter the three core CSVs to `split=test` to present the final results. Use `brightness_pct` to align the plots and tables, and label `difference_pp` in percentage points. Display the PNG files directly and use the per-image CSV to look up predictions or error examples. To rerun Part D from Python, import `main` from `D.evaluate` and pass the same argument list you would pass to the CLI. For image previews, call Part A's `preprocess` first, then call `D.evaluate.apply_brightness(image, 70)` for 70% brightness. The supported values are `100`, `70`, and `50`.

## Tests

```bash
cd D
python -m unittest discover -s tests -v
```

The tests use temporary files and fixed-output model doubles to check accuracy, brightness scaling, paired inputs, all four outcomes, CSV fields, missing-file errors, and exact duplicate removal. Test artifacts are written separately from the GTSRB results.

Part D reuses Part A's preprocessing and Part C's brightness evaluation method. The dataset comes from the [German Traffic Sign Benchmarks](https://benchmark.ini.rub.de/gtsrb_news.html).
