# Low-light traffic sign recognition

Can a CNN recognise darker traffic signs more accurately if we change only the training images? We trained two TensorFlow classifiers on the same 31,379 German Traffic Sign Recognition Benchmark (GTSRB) images. The desktop app lets you change the brightness of a sign and compare both models' top three predictions across 43 classes.

**At half brightness, the augmented CNN classified 58 more validation images correctly, but five fewer on the independent test set.** The validation gain did not carry over to the test set.

## Run the desktop demo

Use Python 3.11 or 3.12 with Tkinter. From the repository root, run the following commands in a virtual environment. Both trained models and 43 sample images are included.

```sh
python -m pip install -r requirements.txt
python main.py
```

Choose **Random sample** or **Choose image**, then drag **Brightness** between 50% and 100%. The confidence on each card describes one prediction. **Evaluation results** shows the saved test results for the full evaluation set.

For a quick check without opening a window, run `python main.py --self-test`. See the [user guide](README.txt) for shortcuts, troubleshooting and sources.

## Experiment and results

We kept the CNN architecture and training settings fixed. In each epoch, each training image had a 50% chance of receiving a random brightness multiplier between 0.5 and 0.9. We selected each model using validation accuracy at original brightness. The augmented model reached its best score of 98.66% at epoch 12.

We compared both models on the same images within each split. The table reports top-1 accuracy. Each gap is the augmented score minus the baseline score in percentage points.

| Brightness | Validation baseline | Validation augmented | Gap | Test baseline | Test augmented | Gap |
|---|---:|---:|---:|---:|---:|---:|
| 100% | 98.81% | 98.66% | −0.15 | 97.73% | 96.34% | −1.39 |
| 70% | 98.42% | 98.53% | +0.11 | 97.34% | 96.42% | −0.92 |
| 50% | 97.37% | 98.11% | +0.74 | 96.12% | 96.08% | −0.04 |

The [validation comparison](enhanced_model/accuracy_comparison.csv) covers 7,830 images per level. The [test evaluation](results/accuracy_summary.csv) covers 12,622 after excluding eight exact copies of training images. At half brightness, the augmented model [corrected 217 errors and introduced 222](results/error_analysis.csv). Uniform dimming does not simulate all effects of night driving, such as glare and sensor noise.

![Test accuracy at three brightness levels](results/brightness_accuracy.png)

## Explore the implementation

- [Data preparation](data_utils.py) and [split manifests](splits/) keep training and validation tracks separate.
- [CNN architecture](model.py), [baseline training](train.py) and [training curves](base_model/base_training_curves.png).
- [Brightness experiment](enhanced_model/run_experiment.py), [brightness examples](enhanced_model/images/validation_brightness.png), [training curves](enhanced_model/images/enhanced_training_curves.png), [epoch log](enhanced_model/logs/training_log.csv) and [validation chart](enhanced_model/images/accuracy_comparison.png).
- [Evaluation code](evaluate.py), [per-image predictions](results/predictions.csv) and [error examples](results/error_examples/).
- [Interactive demo](main.py) and [saved models](models/).

## Reproduce the experiment

Install Matplotlib for the training scripts, chart generation and evaluation tests. The six unit tests use small fixtures and run without the dataset.

```sh
python -m pip install matplotlib
python -m unittest discover -s tests
```

To repeat the brightness experiment with the included baseline, extract [GTSRB](https://benchmark.ini.rub.de/gtsrb_news.html) under `data_full/` so the paths in [val.csv](splits/val.csv) resolve relative to that folder. Use a new output directory for each run.

```sh
python enhanced_model/run_experiment.py --project-dir . --data-dir data_full --baseline models/base_cnn.keras --b-validation splits/val.csv --output runs/brightness-01
```

Training and full evaluation require the original dataset. Run them in a separate copy if you want to preserve all published checkpoints and reports. See [team responsibilities](README.txt) for the division of work.
