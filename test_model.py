"""
Project: Plant Leaf Disease Detection using CNN
File: test_model.py

Purpose:
1. Rebuild original CNN architecture.
2. Load existing trained weights.
3. Automatically identify 25 disease classes.
4. Load a real testing image.
5. Predict plant disease.
6. Display Top-3 predictions.
"""

# ==========================================
# STEP 1: IMPORT LIBRARIES
# ==========================================

import numpy as np
import tensorflow as tf

from pathlib import Path


# ==========================================
# STEP 2: PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

WEIGHTS_PATH = BASE_DIR / "model1.h5"

TRAIN_DIR = BASE_DIR / "dataset" / "train"

TEST_DIR = BASE_DIR / "dataset" / "test"

# Change this name to test another disease class
TEST_CLASS_NAME = "Apple___Healthy"


# ==========================================
# STEP 3: CHECK PROJECT FILES
# ==========================================

if not WEIGHTS_PATH.exists():
    raise FileNotFoundError(
        f"Model weights not found: {WEIGHTS_PATH}"
    )

if not TRAIN_DIR.exists():
    raise FileNotFoundError(
        f"Training directory not found: {TRAIN_DIR}"
    )

if not TEST_DIR.exists():
    raise FileNotFoundError(
        f"Testing directory not found: {TEST_DIR}"
    )


# ==========================================
# STEP 4: AUTOMATIC CLASS LABEL DETECTION
# ==========================================

class_names = sorted([
    folder.name
    for folder in TRAIN_DIR.iterdir()
    if folder.is_dir()
])

print("\n========================================")
print("          DATASET INFORMATION")
print("========================================")

print("Total Disease Classes:", len(class_names))

if len(class_names) != 25:
    raise ValueError(
        f"Expected 25 classes, found {len(class_names)}"
    )


# ==========================================
# STEP 5: BUILD ORIGINAL CNN ARCHITECTURE
# ==========================================

model = tf.keras.Sequential([

    tf.keras.Input(shape=(128, 128, 3)),

    # Convolution Block 1
    tf.keras.layers.Conv2D(
        32, (3, 3), activation="relu"
    ),
    tf.keras.layers.MaxPooling2D((2, 2)),
    tf.keras.layers.BatchNormalization(),

    # Convolution Block 2
    tf.keras.layers.Conv2D(
        64, (3, 3), activation="relu"
    ),
    tf.keras.layers.MaxPooling2D((2, 2)),
    tf.keras.layers.BatchNormalization(),

    # Convolution Block 3
    tf.keras.layers.Conv2D(
        64, (3, 3), activation="relu"
    ),
    tf.keras.layers.MaxPooling2D((2, 2)),
    tf.keras.layers.BatchNormalization(),

    # Convolution Block 4
    tf.keras.layers.Conv2D(
        96, (3, 3), activation="relu"
    ),
    tf.keras.layers.MaxPooling2D((2, 2)),
    tf.keras.layers.BatchNormalization(),

    # Convolution Block 5
    tf.keras.layers.Conv2D(
        32, (3, 3), activation="relu"
    ),
    tf.keras.layers.MaxPooling2D((2, 2)),
    tf.keras.layers.BatchNormalization(),

    # Flatten Layer
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Flatten(),

    # Fully Connected Layers
    tf.keras.layers.Dense(
        128, activation="relu"
    ),
    tf.keras.layers.Dropout(0.3),

    # Output Layer
    tf.keras.layers.Dense(
        25, activation="softmax"
    )

])


# ==========================================
# STEP 6: LOAD EXISTING TRAINED WEIGHTS
# ==========================================

print("\nLoading Existing CNN Model...")

model.load_weights(str(WEIGHTS_PATH))

print("CNN MODEL LOADED SUCCESSFULLY!")


# ==========================================
# STEP 7: VERIFY MODEL
# ==========================================

print("\n========================================")
print("             MODEL DETAILS")
print("========================================")

print("Input Shape:", model.input_shape)

print("Output Shape:", model.output_shape)

print("Total Parameters:", model.count_params())

if model.output_shape[-1] != len(class_names):
    raise ValueError(
        "CNN output classes do not match dataset classes!"
    )


# ==========================================
# STEP 8: SELECT TESTING IMAGE
# ==========================================

test_class_dir = TEST_DIR / TEST_CLASS_NAME

if not test_class_dir.exists():
    raise FileNotFoundError(
        f"Testing class folder not found: {test_class_dir}"
    )

image_files = sorted([
    file
    for file in test_class_dir.iterdir()
    if file.suffix.lower() in (
        ".jpg", ".jpeg", ".png"
    )
])

if not image_files:
    raise FileNotFoundError(
        "No testing images found!"
    )

# Select the first available image
image_path = image_files[0]

print("\n========================================")
print("           IMAGE INFORMATION")
print("========================================")

print("Selected Image:", image_path.name)

print("Expected Disease:", TEST_CLASS_NAME)


# ==========================================
# STEP 9: IMAGE PREPROCESSING
# ==========================================

image = tf.keras.utils.load_img(
    image_path,
    target_size=(128, 128),
    color_mode="rgb",
    interpolation="nearest"
)

image_array = tf.keras.utils.img_to_array(image)

# Add batch dimension
image_array = np.expand_dims(
    image_array,
    axis=0
)

# IMPORTANT:
# Original training generator used rescale=None.
# Therefore, pixel values are not divided by 255.


# ==========================================
# STEP 10: PREDICT PLANT DISEASE
# ==========================================

print("\nAnalyzing Leaf Image...")

predictions = model.predict(
    image_array,
    verbose=0
)[0]

if not np.all(np.isfinite(predictions)):
    raise ValueError(
        "Invalid prediction values returned by model!"
    )

predicted_index = int(np.argmax(predictions))

predicted_disease = class_names[predicted_index]

prediction_score = float(
    predictions[predicted_index] * 100
)


# ==========================================
# STEP 11: DISPLAY PREDICTION RESULTS
# ==========================================

print("\n========================================")
print("          PLANT DISEASE RESULT")
print("========================================")

print("Image Name:", image_path.name)

print("Expected Class:", TEST_CLASS_NAME)

print("Predicted Disease:", predicted_disease)

print(
    "Prediction Score: {:.2f}%".format(
        prediction_score
    )
)

print(
    "Prediction Matches:",
    predicted_disease == TEST_CLASS_NAME
)


# ==========================================
# STEP 12: DISPLAY TOP-3 PREDICTIONS
# ==========================================

top_indices = np.argsort(predictions)[::-1][:3]

print("\n------------ TOP 3 RESULTS ------------")

for rank, index in enumerate(top_indices, start=1):

    print(
        "{}. {} : {:.2f}%".format(
            rank,
            class_names[index],
            predictions[index] * 100
        )
    )


# ==========================================
# STEP 13: FINAL STATUS
# ==========================================

print("\n========================================")
print("          TESTING COMPLETED")
print("========================================")