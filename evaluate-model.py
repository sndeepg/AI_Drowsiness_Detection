import os
import numpy as np
import tensorflow as tf

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "drowsiness_cnn.keras"
)

DATA_DIR = os.path.join(
    BASE_DIR,
    "data",
    "train"
)

IMAGE_SIZE = (128, 128)
BATCH_SIZE = 32

CLASS_NAMES = [
    "DROWSY",
    "NON-DROWSY"
]

print("\nLoading CNN model...")

if not os.path.exists(MODEL_PATH):

    print("ERROR: Model not found!")
    print(MODEL_PATH)
    raise SystemExit

model = tf.keras.models.load_model(
    MODEL_PATH
)

print("CNN model loaded successfully.")

print("\nLoading evaluation images...")

if not os.path.exists(DATA_DIR):

    print("ERROR: Dataset folder not found!")
    print(DATA_DIR)
    raise SystemExit

dataset = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    labels="inferred",
    label_mode="binary",
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)

print("\nDetected classes:")
print(dataset.class_names)

print("\nRunning predictions...")

y_true = []
y_probability = []

for images, labels in dataset:

    predictions = model.predict(
        images,
        verbose=0
    )

    predictions = predictions.reshape(-1)

    y_probability.extend(
        predictions.tolist()
    )

    y_true.extend(
        labels.numpy().reshape(-1).astype(int).tolist()
    )

y_true = np.array(y_true)
y_probability = np.array(y_probability)

y_pred = (
    y_probability >= 0.5
).astype(int)

accuracy = accuracy_score(
    y_true,
    y_pred
)

precision = precision_score(
    y_true,
    y_pred,
    zero_division=0
)

recall = recall_score(
    y_true,
    y_pred,
    zero_division=0
)

f1 = f1_score(
    y_true,
    y_pred,
    zero_division=0
)

cm = confusion_matrix(
    y_true,
    y_pred
)

print("\n")
print("========================================")
print("       CNN MODEL EVALUATION")
print("========================================")

print(
    f"Total Images : {len(y_true)}"
)

print(
    f"Accuracy     : {accuracy * 100:.2f}%"
)

print(
    f"Precision    : {precision * 100:.2f}%"
)

print(
    f"Recall       : {recall * 100:.2f}%"
)

print(
    f"F1 Score     : {f1 * 100:.2f}%"
)

print("========================================")

# =========================================================
# CONFUSION MATRIX
# =========================================================

print("\nConfusion Matrix:")
print()

print(
    "                 Predicted"
)

print(
    "              DROWSY  NON-DROWSY"
)

print(
    f"Actual DROWSY   {cm[0][0]:5d}     {cm[0][1]:5d}"
)

print(
    f"Actual NON-D    {cm[1][0]:5d}     {cm[1][1]:5d}"
)

# =========================================================
# CLASSIFICATION REPORT
# =========================================================

print("\nClassification Report:\n")

print(
    classification_report(
        y_true,
        y_pred,
        target_names=CLASS_NAMES,
        zero_division=0
    )
)

print("========================================")
print("          EVALUATION COMPLETE")
print("========================================\n")