from pathlib import Path
import json
import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps


BASE_DIR = Path(__file__).resolve().parents[1]
WEIGHTS_PATH = BASE_DIR / "model1.h5"
CLASS_NAMES_PATH = BASE_DIR / "models" / "class_names.json"


def load_class_names():
    with CLASS_NAMES_PATH.open("r", encoding="utf-8") as file:
        names = json.load(file)
    if len(names) != 25:
        raise ValueError("The class mapping must contain exactly 25 classes.")
    return names


def build_cnn_model():
    model = tf.keras.Sequential([
        tf.keras.Input(shape=(128, 128, 3)),
        tf.keras.layers.Conv2D(32, (3, 3), activation="relu"),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Conv2D(96, (3, 3), activation="relu"),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Conv2D(32, (3, 3), activation="relu"),
        tf.keras.layers.MaxPooling2D((2, 2)),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(25, activation="softmax"),
    ])
    return model


def load_model():
    if not WEIGHTS_PATH.is_file():
        raise FileNotFoundError("model1.h5 was not found.")
    model = build_cnn_model()
    model.load_weights(str(WEIGHTS_PATH))
    if tuple(model.input_shape[1:]) != (128, 128, 3):
        raise ValueError("Unexpected CNN input shape.")
    if model.output_shape[-1] != 25:
        raise ValueError("Unexpected CNN output shape.")
    return model


def preprocess_image(image):
    image = ImageOps.exif_transpose(image).convert("RGB")
    image = image.resize((128, 128), Image.Resampling.NEAREST)
    array = np.asarray(image, dtype=np.float32)
    return np.expand_dims(array, axis=0)


def analyze_prediction(predictions, quality):
    """
    Produce preliminary uncertainty information.

    The score and margin thresholds are conservative UI heuristics, not a
    calibrated out-of-distribution detector or independently validated
    disease accuracy. They must not be presented as proof of correctness.
    """
    if predictions.shape != (25,) or not np.all(np.isfinite(predictions)):
        raise ValueError("Prediction probabilities must be a finite 25-value array.")

    sorted_scores = np.sort(predictions)[::-1]
    top_score = float(sorted_scores[0])
    margin = float(sorted_scores[0] - sorted_scores[1])
    low_confidence = top_score < 0.50
    close_predictions = margin < 0.10
    poor_quality = quality.get("quality_status") != "Good"

    uncertain = low_confidence or close_predictions or poor_quality
    possible_unknown = poor_quality or low_confidence or close_predictions

    if poor_quality:
        uncertainty_reason = "The image quality check found a possible problem."
    elif low_confidence:
        uncertainty_reason = "The highest Softmax score is low and the result has not been validated."
    elif close_predictions:
        uncertainty_reason = "The top classes have closely separated scores."
    else:
        uncertainty_reason = "No preliminary quality or separation warning was triggered."

    return {
        "top_score": top_score,
        "margin": margin,
        "uncertain": uncertain,
        "possible_unknown": possible_unknown,
        "status": "Prediction uncertain" if uncertain else "Prediction available",
        "unknown_status": (
            "Unknown / Unsupported warning" if possible_unknown
            else "Within preliminary supported-image workflow"
        ),
        "reason": uncertainty_reason,
    }
