import os
import sys
import numpy as np
import tensorflow as tf
from tensorflow.keras.utils import load_img, img_to_array


BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "drowsiness_cnn.keras"
)

print("\nLoading CNN model...")

if not os.path.exists(MODEL_PATH):

    print("ERROR: CNN model not found!")
    print("Expected:")
    print(MODEL_PATH)

    sys.exit(1)


model = tf.keras.models.load_model(
    MODEL_PATH
)

print("CNN model loaded successfully.")


def predict_image(image_path):

    if not os.path.exists(image_path):

        print("\nERROR: Image not found!")
        print(image_path)

        return


    print("\nProcessing image...")

    image = load_img(
        image_path,
        target_size=(128, 128)
    )


    image = img_to_array(
        image
    )


    image = np.expand_dims(
        image,
        axis=0
    )


    prediction = model.predict(
        image,
        verbose=0
    )[0][0]


    if prediction >= 0.5:

        label = "NON-DROWSY"

        confidence = (
            prediction * 100
        )

    else:

        label = "DROWSY"

        confidence = (
            (1 - prediction) * 100
        )

    print("\n========================================")

    print(
        "       DROWSINESS CNN PREDICTION"
    )

    print(
        "========================================"
    )

    print(
        f"Prediction : {label}"
    )

    print(
        f"Confidence : {confidence:.2f}%"
    )

    print(
        f"Raw Score  : {prediction:.4f}"
    )

    print(
        "========================================\n"
    )

if len(sys.argv) < 2:

    print("\nUsage:")

    print(
        'python predict_image.py "IMAGE_PATH"'
    )

else:

    image_path = sys.argv[1]

    predict_image(
        image_path
    )