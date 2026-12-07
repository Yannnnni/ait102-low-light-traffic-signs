README_partB
Part B: CNN Model Training and Evaluation on GTSRB Dataset

=====================================================================
1. PROJECT DEPENDENCY
=====================================================================
This script relies on the completed Part A data loading module.
Required files (must be in the same folder):

    data_utils.py     Part A: dataset split, load_splits(), load_arrays()
    utils.py          Part A: image preprocessing (preprocess, IMAGE_SIZE)
    model.py          Part B: CNN model definition
    train_base.py     Part B: main training and evaluation script
    data_full/        GTSRB dataset folder prepared in Part A

=====================================================================
2. PYTHON ENVIRONMENT
=====================================================================
Install the required packages first:

    python -m pip install tensorflow matplotlib scikit-learn

=====================================================================
3. HOW TO RUN
=====================================================================
1) Change directory to the project folder

    cd C:\Users\ASUS\Desktop\project

2) Quick test (small subset, only to check that nothing breaks)

    python train_base.py --limit 1000 --epochs 1

3) Full formal training (this produces the official result for the report)

    python train_base.py

=====================================================================
4. OUTPUT DESCRIPTION
=====================================================================
These folders are created (or overwritten) automatically after running:

    curves/    training accuracy and loss plot
    reports/   confusion matrix, classification report, metric files
    models/    saved best model (base_cnn.keras), chosen by val_accuracy

=====================================================================
5. TRAINING CONFIGURATION USED IN THE SUCCESSFUL RUN
=====================================================================
    Dataset          : GTSRB, 43 traffic sign classes
    Data split       : train / validation / test defined by Part A
    Optimizer        : Adam
    Loss function    : sparse categorical crossentropy
    Callbacks        : EarlyStopping, ReduceLROnPlateau,
                       ModelCheckpoint (keeps the best validation result)

Result of the recorded run:

    Training time    : 6.5 minutes
    Best epoch       : epoch 14
    Test accuracy    : 97.70 %
    Top-3 accuracy   : 99.30 %
    Macro F1 score   : 0.9588

=====================================================================
6. NOTES
=====================================================================
* __pycache__ is a cache folder, do not submit it.
* curves/, reports/ and models/ are runtime outputs, not source code.
  When another group member runs the script, these files are generated
  again automatically.
* The model restores the weights of the best epoch automatically, so the
  saved file and the reported scores come from the same model.
* Random layers used for augmentation are part of model.py and are saved
  inside base_cnn.keras, so no extra file is needed at prediction time.