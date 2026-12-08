AIT102 GROUP PROJECT - LOW-LIGHT TRAFFIC SIGN RECOGNITION
==========================================================
Course : AIT102 Python and TensorFlow Programming (XMUM, 202609)
Topic  : German traffic sign recognition under reduced brightness
Program: main.py - interactive desktop demo (Part E)

--------------------------------------------------------------------------------
1. WHAT THE PROGRAM DOES
--------------------------------------------------------------------------------
The program recognises German traffic signs (GTSRB, 43 classes) and shows how
two different CNNs behave when the picture gets darker.

Select an image, move the brightness slider from 100% down to 50%, and the two
models are asked to classify exactly the same picture at the same brightness:

    left panel  - Baseline CNN                (trained by member B)
    right panel - Brightness-Augmented CNN    (trained by member C)

For every image the window shows the predicted sign, the confidence, the three
most likely classes and whether the prediction is correct (when the ground
truth is known). A second tab shows the evaluation that member D ran on the
official GTSRB test set, so the numbers seen during the demo and the numbers in
the report come from the same source.

What the program demonstrates: at 100% brightness the two models are close; as
the image is darkened the baseline loses accuracy while the model trained with
random darkening keeps more of it.

--------------------------------------------------------------------------------
2. WHAT YOU NEED (USER REQUIREMENTS)
--------------------------------------------------------------------------------
To run the demo you need:

  * Windows, macOS or Linux with Python 3.11 or newer.
  * The Python packages in requirements (section 3). TensorFlow is the large one.
  * About 300 MB of free disk space for TensorFlow and the two model files.
  * Nothing else: the trained models, the class names and sample images are
    already inside this folder. You do NOT need to download GTSRB to run main.py.

Your input:

  * Any traffic sign photo in .png, .jpg, .jpeg, .bmp or .ppm format.
  * The sign should be roughly centred and fill a good part of the picture;
    small, heavily rotated or night-time photos are harder for a 32x32 model.
  * The image is resized to 32x32 pixels internally, so a large photo is fine
    but does not add detail - the preview looks soft for the same reason.
  * If the file name follows Part A's convention "14_original.png"
    (two-digit class ID + "_original"), the program also shows the ground truth
    and marks each prediction as correct or wrong.

Output you get:

  * The predicted sign name and class ID for both models.
  * A confidence percentage and a Top-3 list for each model.
  * A summary line saying whether the two models agree.
  * The measured test-set accuracy for the current brightness (100%, 70%, 50%).
  * A results tab with Part D's accuracy table, charts and example errors.

--------------------------------------------------------------------------------
3. HOW TO RUN
--------------------------------------------------------------------------------
Open a terminal in this folder (the folder that contains main.py) and run:

    python -m pip install -r requirements.txt
    python main.py

If "python" is not recognised, use "py main.py" on Windows or "python3 main.py"
on macOS/Linux.

Install manually if you prefer:

    python -m pip install tensorflow-cpu==2.22.0 pillow numpy

(Use "tensorflow" instead of "tensorflow-cpu" if you want GPU support. With
tensorflow-cpu the program also runs on a laptop without a graphics card.)

Optional arguments:

    python main.py --image samples/14_original.png --brightness 70
    python main.py --self-test

--image       opens the program with that picture already loaded.
--brightness  starting brightness, 50 to 100.
--self-test   no window: loads both models, checks the preprocessing and the
              brightness formula, prints predictions for one sample and exits.
              Use this to confirm the installation in a few seconds.

The first start takes a few seconds because TensorFlow and both checkpoints are
loaded; the status bar says "Loading the two checkpoints..." and then
"Models ready". After that every prediction is immediate.

--------------------------------------------------------------------------------
4. USING THE WINDOW
--------------------------------------------------------------------------------
  Choose image...   pick any picture from your computer.
  Random sample     load one of the 43 built-in GTSRB samples.
  Brightness slider 50% to 100%, in steps of 5. The preview darkens immediately
                    and both models are re-run on the darkened input.
  Reset to 100%     back to the unchanged image.
  Prediction tab    the two model cards described in section 1.
  Evaluation tab    Part D's results (see section 7).

Keyboard shortcuts:

    Left / Right arrow   brightness down / up by 5%
    Ctrl + O             open an image
    R                    random sample

The ticks under the slider mark 100%, 70% and 50% - the three levels that were
measured in the evaluation. At those levels the bottom of each card shows the
test-set accuracy for that exact brightness. Between them the card says that
only those three levels were measured, because no number exists for other
values.

--------------------------------------------------------------------------------
5. PROJECT STRUCTURE
--------------------------------------------------------------------------------
    main.py                  This program (Part E): window, prediction, results tab.
    README.txt               This manual.
    requirements.txt         Python packages needed to run the demo.

    utils.py                 Part A: shared preprocess(), 32x32 RGB in [0, 1].
    data_utils.py            Part A: GTSRB loading and train/val/test split.
    class_names.json         Part A: the 43 class IDs and their sign names.
    samples/                 Part A: one original image per class (used by the demo).
    splits/                  Part A: train.csv, val.csv, test.csv manifests.

    model.py                 Part B: build_base_cnn(), the baseline architecture.
    train.py                 Part B: training script for the baseline model.
    models/base_cnn.keras    Part B: trained baseline checkpoint (used by main.py).
    models/enhanced_cnn.keras Part C: trained brightness-augmented checkpoint.
    curves/                  Part B: training log and accuracy/loss curves.

    evaluate.py              Part D: evaluation, error analysis, chart export.
    results/                 Part D: accuracy CSV, per-image predictions,
                             error analysis, charts and example errors.
    docs/                    The original README of each part.
    part_c/                  Part C's experiment script and its own results.

Running the demo only needs: main.py, utils.py, class_names.json, samples/,
models/ and results/. The other files are the rest of the group's work and are
kept so the submission contains the complete project.

--------------------------------------------------------------------------------
6. HOW THE PROGRAM WORKS
--------------------------------------------------------------------------------
1. Part A's preprocess() opens the image, fixes the EXIF orientation, converts
   it to RGB, resizes it to 32x32 and divides by 255. The result is a float32
   array in [0, 1] - the same input the models were trained on.
2. The brightness slider multiplies those pixels by percent / 100. This is the
   identical formula used by Part C's experiment and Part D's evaluation, so a
   picture at 50% in the window is the same input as a 50% row in the results.
3. Both checkpoints receive the same array and return 43 probabilities. The
   highest one is the prediction; the top three are listed with their scores.
4. The results tab reads results/accuracy_summary.csv (test split only) and the
   PNG charts written by Part D. Nothing is hard-coded, so re-running Part D
   updates the window automatically.
5. Model loading happens in a background thread so the window stays responsive;
   errors such as a missing model file are reported in a dialog instead of a
   crash.

--------------------------------------------------------------------------------
7. RESULTS SHOWN IN THE EVALUATION TAB
--------------------------------------------------------------------------------
Official GTSRB test set, 12,622 images per brightness level (eight test images
that are byte-identical to training images are excluded by Part D):

    Brightness   Baseline CNN   Augmented CNN   Difference
    100%         97.73%         96.34%          -1.39 pp
    70%          97.34%         96.42%          -0.92 pp
    50%          96.12%         96.08%          -0.04 pp

Read this honestly: on this test set the baseline is slightly more accurate at
every level, but the gap shrinks from 1.39 to 0.04 percentage points as the
image gets darker. On Part C's 7,830 validation images the augmented model was
better at 70% and 50% (+0.11 and +0.74 pp). The two runs use different image
sets and different split sizes, which is why the report shows both.

The tab also shows the three charts produced by Part D (accuracy comparison,
accuracy trend, error distribution) and one representative error per category
(corrected error, new error, both wrong). Click any chart to open it larger.

--------------------------------------------------------------------------------
8. TROUBLESHOOTING
--------------------------------------------------------------------------------
"ModuleNotFoundError: No module named 'tensorflow'"
    Install the packages from section 3 with the same Python that runs main.py.

"Model loading failed / Missing model file(s)"
    models/base_cnn.keras and models/enhanced_cnn.keras must both be next to
    main.py. Copy the whole project folder, not only main.py.

The window opens but the picture looks blurry
    Normal: the model input is 32x32 pixels and the preview is an upscaled copy.

Predictions look wrong on a photo
    The model only knows the 43 GTSRB classes and was trained on small, centred
    German signs. Unusual angles, night photos or non-German signs can fail.

"Could not load the models" on a very old TensorFlow
    Use TensorFlow 2.16 or newer; the .keras files were saved with Keras 3.

Text is tiny or the window is too small on a high-DPI screen
    Resize the window; the layout scales with it. The program asks Windows for
    DPI awareness at start-up.

--------------------------------------------------------------------------------
9. DATA AND CODE SOURCES
--------------------------------------------------------------------------------
GTSRB dataset (German Traffic Sign Recognition Benchmark):
    https://benchmark.ini.rub.de/gtsrb_news.html
    Archives used by Part A:
    https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/

CNN layer arrangement inspired by:
    https://keras.io/examples/vision/image_classification_from_scratch/
    https://www.tensorflow.org/tutorials/images/cnn
    https://www.tensorflow.org/api_docs/python/tf/keras/callbacks/EarlyStopping

All code in this folder was written by the group and adapted from the sources
above; the files that follow a tutorial keep the URL in a comment.

--------------------------------------------------------------------------------
10. GROUP WORK SPLIT
--------------------------------------------------------------------------------
    A  data preparation  - data_utils.py, utils.py, class_names.json, splits/,
                           samples/
    B  baseline model    - model.py, train.py, models/base_cnn.keras, curves/
    C  brightness model  - part_c/run_experiment.py, models/enhanced_cnn.keras
    D  evaluation        - evaluate.py, results/
    E  integration       - main.py, README.txt, requirements.txt, final package
