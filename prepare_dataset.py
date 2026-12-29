import os
import shutil
import random

# =========================================================
# CHANGE ONLY THIS PATH IF NEEDED
# =========================================================

DDD_PATH = r"C:\Users\Abhishek\Downloads\archive (2)\Driver Drowsiness Dataset (DDD)"

# =========================================================

SOURCE_DROWSY = os.path.join(DDD_PATH, "Drowsy")
SOURCE_NON_DROWSY = os.path.join(DDD_PATH, "Non Drowsy")

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(PROJECT_DIR, "data")

TRAIN_DROWSY = os.path.join(DATA_DIR, "train", "drowsy")
TRAIN_NON_DROWSY = os.path.join(DATA_DIR, "train", "non_drowsy")

VAL_DROWSY = os.path.join(DATA_DIR, "validation", "drowsy")
VAL_NON_DROWSY = os.path.join(DATA_DIR, "validation", "non_drowsy")

# Number of images per class
TOTAL_PER_CLASS = 2000

# 80% training
TRAIN_COUNT = 1600
VAL_COUNT = 400

random.seed(42)


def get_images(folder):

    files = []

    for file in os.listdir(folder):

        if file.lower().endswith(
            (".png", ".jpg", ".jpeg")
        ):
            files.append(file)

    return files


def prepare_folder(folder):

    os.makedirs(folder, exist_ok=True)


def copy_class(source, train_folder, val_folder, class_name):

    print()
    print("=" * 50)
    print(f"Preparing: {class_name}")
    print("=" * 50)

    files = get_images(source)

    print("Images available:", len(files))

    if len(files) < TOTAL_PER_CLASS:

        raise RuntimeError(
            f"Not enough images in {source}"
        )

    random.shuffle(files)

    selected = files[:TOTAL_PER_CLASS]

    train_files = selected[:TRAIN_COUNT]
    val_files = selected[TRAIN_COUNT:]

    prepare_folder(train_folder)
    prepare_folder(val_folder)

    print("Copying training images...")

    for i, file in enumerate(train_files, start=1):

        src = os.path.join(source, file)

        dst = os.path.join(
            train_folder,
            f"{class_name}_{i:05d}.png"
        )

        shutil.copy2(src, dst)

        if i % 200 == 0:
            print(f"Training: {i}/{TRAIN_COUNT}")

    print("Copying validation images...")

    for i, file in enumerate(val_files, start=1):

        src = os.path.join(source, file)

        dst = os.path.join(
            val_folder,
            f"{class_name}_{i:05d}.png"
        )

        shutil.copy2(src, dst)

        if i % 100 == 0:
            print(f"Validation: {i}/{VAL_COUNT}")

    print(f"{class_name} completed.")


# =========================================================
# CREATE DATASET
# =========================================================

copy_class(
    SOURCE_DROWSY,
    TRAIN_DROWSY,
    VAL_DROWSY,
    "drowsy"
)

copy_class(
    SOURCE_NON_DROWSY,
    TRAIN_NON_DROWSY,
    VAL_NON_DROWSY,
    "non_drowsy"
)

print()
print("=" * 60)
print("DATASET PREPARATION COMPLETED")
print("=" * 60)

print()
print("Training:")
print("  Drowsy     :", TRAIN_DROWSY)
print("  Non-Drowsy :", TRAIN_NON_DROWSY)

print()
print("Validation:")
print("  Drowsy     :", VAL_DROWSY)
print("  Non-Drowsy :", VAL_NON_DROWSY)

print()
print("Total images prepared: 4000")
print("Training images: 3200")
print("Validation images: 800")