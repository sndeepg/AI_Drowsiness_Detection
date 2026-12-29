import os
import tensorflow as tf
from tensorflow.keras import layers, models

# =========================================================
# PATHS
# =========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

TRAIN_DIR = os.path.join(BASE_DIR, "data", "train")
VAL_DIR = os.path.join(BASE_DIR, "data", "validation")

MODEL_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODEL_DIR, exist_ok=True)

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "drowsiness_cnn.keras"
)

# =========================================================
# SETTINGS
# =========================================================

IMG_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 10

# =========================================================
# LOAD DATASET
# =========================================================

print("\nLoading training dataset...")

train_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    shuffle=True,
    seed=42
)

print("\nLoading validation dataset...")

val_ds = tf.keras.utils.image_dataset_from_directory(
    VAL_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    shuffle=False
)

print("\nClasses:")
print(train_ds.class_names)

# =========================================================
# PERFORMANCE
# =========================================================

AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.prefetch(
    buffer_size=AUTOTUNE
)

val_ds = val_ds.prefetch(
    buffer_size=AUTOTUNE
)

# =========================================================
# CNN MODEL
# =========================================================

model = models.Sequential([

    layers.Input(
        shape=(128, 128, 3)
    ),

    # Normalize pixels
    layers.Rescaling(
        1.0 / 255
    ),

    # Data augmentation
    layers.RandomFlip(
        "horizontal"
    ),

    layers.RandomRotation(
        0.05
    ),

    layers.RandomZoom(
        0.10
    ),

    # CNN Block 1
    layers.Conv2D(
        32,
        (3, 3),
        activation="relu"
    ),

    layers.MaxPooling2D(
        (2, 2)
    ),

    # CNN Block 2
    layers.Conv2D(
        64,
        (3, 3),
        activation="relu"
    ),

    layers.MaxPooling2D(
        (2, 2)
    ),

    # CNN Block 3
    layers.Conv2D(
        128,
        (3, 3),
        activation="relu"
    ),

    layers.MaxPooling2D(
        (2, 2)
    ),

    # CNN Block 4
    layers.Conv2D(
        128,
        (3, 3),
        activation="relu"
    ),

    layers.MaxPooling2D(
        (2, 2)
    ),

    # Classifier
    layers.Flatten(),

    layers.Dense(
        128,
        activation="relu"
    ),

    layers.Dropout(
        0.5
    ),

    # Binary output
    layers.Dense(
        1,
        activation="sigmoid"
    )
])

# =========================================================
# COMPILE
# =========================================================

model.compile(

    optimizer="adam",

    loss="binary_crossentropy",

    metrics=[
        "accuracy"
    ]
)

# =========================================================
# MODEL SUMMARY
# =========================================================

print("\nCNN MODEL:")
model.summary()

# =========================================================
# CALLBACKS
# =========================================================

callbacks = [

    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True
    ),

    tf.keras.callbacks.ModelCheckpoint(
        MODEL_PATH,
        monitor="val_accuracy",
        save_best_only=True
    )
]

# =========================================================
# TRAIN
# =========================================================

print("\n========================================")
print("STARTING CNN TRAINING")
print("========================================\n")

history = model.fit(

    train_ds,

    validation_data=val_ds,

    epochs=EPOCHS,

    callbacks=callbacks
)

# =========================================================
# FINAL SAVE
# =========================================================

model.save(
    MODEL_PATH
)

print("\n========================================")
print("TRAINING COMPLETED")
print("========================================")

print("\nModel saved at:")
print(MODEL_PATH)

# =========================================================
# FINAL ACCURACY
# =========================================================

train_accuracy = history.history["accuracy"][-1]
val_accuracy = history.history["val_accuracy"][-1]

print(
    f"\nFinal Training Accuracy: "
    f"{train_accuracy * 100:.2f}%"
)

print(
    f"Final Validation Accuracy: "
    f"{val_accuracy * 100:.2f}%"
)