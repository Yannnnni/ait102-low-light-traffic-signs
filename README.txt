LOW-LIGHT TRAFFIC SIGN RECOGNITION
AIT102 group project

This folder contains a small desktop program that recognises German traffic
signs and compares two trained models when the picture gets darker. It is the
runnable part of our group project; the training scripts and the evaluation
script are here as well, so the whole project can be checked from one folder.


1. WHAT THE PROGRAM DOES
--------------------------------------------------------------------------
The program shows one traffic sign photo at a time and asks two models what it
is: a baseline CNN and a second CNN that was trained with randomly darkened
images. A slider changes the brightness of the picture from 100% down to 50%,
and both models are asked again on the darkened version. The predictions appear
side by side, so it is easy to see whether the extra training helped.

A second tab shows the numbers from the evaluation run: accuracy of both models
at 100%, 70% and 50% brightness, together with the charts and a few example
errors. The numbers are read from the CSV files, not typed into the code.


2. WHAT YOU NEED
--------------------------------------------------------------------------
Hardware and system
    A normal laptop is enough. The program runs on the CPU, no graphics card is
    needed. After TensorFlow is installed the project takes about 2 GB of disk
    space; TensorFlow itself is the large part.

Python
    Python 3.11 or 3.12. TensorFlow does not publish packages for 3.13 and
    newer on every platform, so 3.12 is the safest choice.

Packages
    Open a terminal in this folder and run:

        python -m pip install tensorflow-cpu pillow numpy

    On an Apple Silicon Mac the CPU-only package does not exist, so use:

        python -m pip install tensorflow pillow numpy

    (On Windows "python" may need to be "py". On macOS and Linux it is often
    "python3".)

You do not need the GTSRB dataset to run the program. The two trained models,
the class names and 43 sample images are already inside this folder. The
dataset is only needed if you want to retrain a model or run the evaluation
again.


3. HOW TO RUN
--------------------------------------------------------------------------
From this folder:

    python main.py

There are three optional arguments:

    python main.py --image samples/14_original.png --brightness 70
    python main.py --self-test

--image       opens the program with that picture already loaded
--brightness  starting brightness, 50 to 100
--self-test   opens no window. It loads both models, checks the preprocessing
              and the brightness formula, prints the predictions for one
              sample and exits. This is the quickest way to see whether the
              installation works.

Starting the program takes a few seconds the first time, because TensorFlow and
both checkpoints have to be loaded. The status bar at the bottom says what is
happening and changes to "Models ready" when the window is usable.


4. USING THE WINDOW
--------------------------------------------------------------------------
Choose image      pick any photo from the computer.
Random sample     load one of the 43 built-in GTSRB samples.
Brightness        drag the slider between 50% and 100%. The preview darkens at
                  once and both models run again on the darker input.
Reset to 100%     put the brightness back.
Prediction tab    the two model cards.
Evaluation tab    the results of the evaluation run.

Each card shows the most likely sign, how confident the model is, the three
most likely classes and, when the file name contains the correct class, whether
the prediction is right or wrong. The line under the two cards says whether the
models agree. At 100%, 70% and 50% the bottom of each card also shows the
accuracy that was measured on the test set at that brightness.

Keyboard shortcuts: Left and Right change the brightness by 5, Ctrl+O opens an
image, R picks a random sample.


5. WHAT IS IN THE FOLDER
--------------------------------------------------------------------------
    main.py                  the program described above
    README.txt               this file
    utils.py                 image preprocessing shared by everything
    data_utils.py            reading GTSRB and building the data splits
    class_names.json         the 43 class IDs and their sign names
    samples/                 one original image per class, used by the demo
    splits/                  train.csv, val.csv and test.csv manifests
    model.py                 the baseline CNN architecture
    train.py                 training script for the baseline model
    models/base_cnn.keras    trained baseline checkpoint
    models/enhanced_cnn.keras trained checkpoint of the darkened-image model
    curves/                  training log and accuracy/loss curves
    part_c/                  the brightness experiment script and its results
    evaluate.py              evaluation and error analysis script
    results/                 accuracy CSV, predictions, charts, example errors
    docs/                    the separate notes each member wrote

To run the demo only main.py, utils.py, class_names.json, samples/, models/ and
results/ are needed. The other files are the rest of the project.


6. HOW THE PROGRAM WORKS
--------------------------------------------------------------------------
The program is one file, main.py, built from small functions. A rough outline:

    load the class names  ->  load the two models in the background
    ->  user picks an image  ->  preprocess it  ->  apply brightness
    ->  run both models  ->  fill the two cards

A few notes on how it is put together.

Reading and preparing the image. utils.preprocess() turns any photo into a
32x32 RGB array with values between 0 and 1, because that is the input shape
the models were trained on. The function accepts a file path, a PIL image or a
numpy array, which is why the training scripts and the demo can share it.

Brightness. The slider value is a percentage; the program multiplies every
pixel by percent / 100. Since the pixels are already normalised to [0, 1], this
is the same thing as darkening the photo, and it matches the formula used when
the models were evaluated, so a 50% picture in the window is the same input
that produced the 50% row in the results table.

Python from the course is used all over the file. The class names are stored in
a dictionary that comes from class_names.json, so a class ID can be looked up
directly instead of searching a list. The three best predictions are kept as a
list of tuples and printed with a for loop. The slider value is snapped with if
statements and a short after() delay, which stops the program from running the
models dozens of times while the mouse is still moving. The model loading runs
in a background thread, so the window does not freeze while TensorFlow starts,
and the result is picked up by the main thread instead of being drawn from the
worker. File handling uses with open(...) so files are closed properly, and
try/except turns a missing model file into a message box instead of a crash.
Each model card is an object of a small class, so the same code builds both
cards.

The evaluation tab does not calculate anything. It reads
results/accuracy_summary.csv with the csv module, keeps the rows for the test
split, and puts them into a table. The charts are the PNG files written by the
evaluation script and are only displayed. If the evaluation is run again with
new models, the window shows the new numbers without any code change.


7. RESULTS SHOWN IN THE EVALUATION TAB
--------------------------------------------------------------------------
Official GTSRB test set, 12,622 images per brightness level. Eight test images
that are byte-for-byte copies of training images are removed by the evaluation
script, which is why the number is not 12,630.

    brightness   baseline CNN   augmented CNN   difference
    100%         97.73%         96.34%          -1.39 points
    70%          97.34%         96.42%          -0.92 points
    50%          96.12%         96.08%          -0.04 points

The baseline is slightly better on this test set at every brightness, but the
gap closes as the image gets darker: the baseline loses 1.61 points between
100% and 50%, the augmented model loses 0.26 points. On the 7,830 validation
images used while training, the augmented model was better at 70% and 50%
(+0.11 and +0.74 points). The two runs use different image sets, so we report
both instead of claiming that one model is simply better.


8. TROUBLESHOOTING
--------------------------------------------------------------------------
"ModuleNotFoundError: No module named 'tensorflow'"
    The packages were installed for a different Python. Install them again with
    the same command that starts the program, for example "py -3.12 -m pip
    install tensorflow-cpu pillow numpy".

"Model loading failed" or "Missing model file(s)"
    models/base_cnn.keras and models/enhanced_cnn.keras must both be in the
    models folder next to main.py. Copy the whole project folder, not only
    main.py.

The picture looks blurry
    The model input is 32x32 pixels, so the preview is an enlarged small image.
    This is expected and is the same resizing the models were trained with.

Predictions look wrong on a photo
    The models only know the 43 GTSRB classes and were trained on small, mostly
    centred German signs. Unusual angles, night photos or other kinds of signs
    can fail.

The window is too small or the text is too large
    Resize the window; the layout follows the window size.


9. WHERE THE DATA AND IDEAS CAME FROM
--------------------------------------------------------------------------
GTSRB dataset
    https://benchmark.ini.rub.de/gtsrb_news.html
    https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/

CNN layer arrangement and training callbacks
    https://keras.io/examples/vision/image_classification_from_scratch/
    https://www.tensorflow.org/tutorials/images/cnn
    https://www.tensorflow.org/api_docs/python/tf/keras/callbacks/EarlyStopping

Tkinter interface, grid and place layout
    https://docs.python.org/3/library/tkinter.html
    https://docs.python.org/3/library/tkinter.ttk.html
    https://tkdocs.com/tutorial/grid.html

Pillow image handling (EXIF rotation, brightness, resizing)
    https://pillow.readthedocs.io/en/stable/reference/ImageOps.html
    https://pillow.readthedocs.io/en/stable/reference/ImageEnhance.html

CSV files, argparse, threading, file dialogs
    https://docs.python.org/3/library/csv.html
    https://docs.python.org/3/library/argparse.html
    https://docs.python.org/3/library/threading.html
    https://docs.python.org/3/library/dialog.html

Loading a saved Keras model
    https://www.tensorflow.org/api_docs/python/tf/keras/models/load_model

Each file keeps the URL next to the part that was adapted.


10. HOW THE WORK WAS DIVIDED
--------------------------------------------------------------------------
Five people worked on this project:

    data preparation     data_utils.py, utils.py, class_names.json, splits/,
                         samples/
    baseline model       model.py, train.py, models/base_cnn.keras, curves/
    brightness model     part_c/, models/enhanced_cnn.keras
    evaluation           evaluate.py, results/
    integration          main.py, README.txt, combining the files, checking the
                         relative paths and packing the final zip
