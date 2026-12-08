# ait102-low-light-traffic-signs
TensorFlow traffic sign recognition under low-light conditions using GTSRB.

## GTSRB Data Preparation

### Files in this repository

| File or folder | Purpose |
|---|---|
| `data_utils.py` | Reads the GTSRB images and labels, creates the train/validation/test splits, and exports the CSVs and sample images. |
| `utils.py` | Provides the shared `preprocess()` function for training, evaluation, and prediction. It returns a 32 × 32 RGB image as a `float32` array with values in `[0, 1]`. |
| `class_names.json` | Maps the 43 class IDs (`0`–`42`) to traffic sign names. |
| `samples/` | Contains an original image and a preprocessed image for each class. |
| `splits/` | Contains `train.csv`, `val.csv`, and `test.csv`. Each row records an image path and its class ID. The paths are relative to the dataset folder used to generate the CSVs. |

### Download and extract the full dataset

Create a folder named `data_full` next to `data_utils.py`. Download these three ZIP files and extract all three into that same folder:

1. [Full training images and labels](https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/GTSRB_Final_Training_Images.zip)
2. [Official test images](https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/GTSRB_Final_Test_Images.zip)
3. [Official test labels](https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/GTSRB_Final_Test_GT.zip)

After extraction, the project should look like this:

```text
project/
├── data_utils.py
├── utils.py
├── class_names.json
└── data_full/
    ├── GT-final_test.csv
    └── GTSRB/
        ├── Final_Training/
        │   └── Images/
        └── Final_Test/
            └── Images/
```

### Run the data preparation script

Open a terminal in the project folder and run these commands with Python 3.10 or later:

```bash
python -m pip install numpy Pillow
python data_utils.py data_full
```

On systems where Python is available as `python3`, use `python3` in both commands.

The expected counts for the full archive are **31,379 training images**, **7,830 validation images**, and **12,630 test images**. The script splits the official training data by capture sequence within each class, using seed `42`, so images of the same sign stay together. The test set uses the official test images and labels.

The script writes fresh manifests to `data_full/splits/` and exports sample images to `samples/`. Use the freshly generated manifests when working with `data_full`.

### Use the data in training and evaluation

```python
from data_utils import load_arrays, load_class_names, load_splits

splits = load_splits("data_full")
x_train, y_train = load_arrays(splits["train"])
x_val, y_val = load_arrays(splits["val"])

test_records = splits["test"]  # List of (image path, class ID) pairs
class_names = load_class_names()
```

For single-image prediction, use `preprocess(image_path)` from `utils.py`.
