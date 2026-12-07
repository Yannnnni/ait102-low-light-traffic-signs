Part B: CNN Model Training (Only Training, No Test Evaluation)

Required files (same directory):
- data_utils.py  (Part A: dataset split, load_splits, load_arrays)
- utils.py       (Part A: image preprocessing function)
- model.py       (CNN model definition for Part B)
- train.py       (Main training script for Part B)
- data_full      (GTSRB dataset prepared in Part A)

Environment setup:
python -m pip install tensorflow matplotlib scikit-learn

How to run:
1. Open terminal and change to this project folder
2. Run command:
python train.py

Output after running:
- models/: Save the best model selected by validation accuracy
- curves/: Save training accuracy and loss plot

Important notes:
1. This Part B script only uses training set and validation set.
   It does NOT load the test set and does NOT perform model evaluation.
   Test set evaluation, confusion matrix and metric calculation belong to Part D.
2. __pycache__ is cache folder, do not submit it.
3. The saved model in models/ will be used by Part D for testing.
