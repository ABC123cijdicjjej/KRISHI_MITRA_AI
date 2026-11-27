"""
Evaluate model1.h5 against the repository test folders without changing the model.
"""

from pathlib import Path
import json

import numpy as np
from PIL import Image, ImageOps
from services.predictor import load_model


BASE_DIR = Path(__file__).resolve().parent
TEST_DIR = BASE_DIR / "dataset" / "test"
CLASS_NAMES_PATH = BASE_DIR / "models" / "class_names.json"


def normalize_test_name(folder_name):
    if folder_name == "Corn_(maize)___Common_rust_":
        return "Corn_(maize)___Common_rust"
    return folder_name


def main():
    with CLASS_NAMES_PATH.open("r", encoding="utf-8") as file:
        class_names = json.load(file)

    model = load_model()
    true_indices = []
    predicted_indices = []
    sample_count = 0

    for folder in sorted(TEST_DIR.iterdir()):
        if not folder.is_dir():
            continue
        normalized_name = normalize_test_name(folder.name)
        if normalized_name not in class_names:
            raise ValueError(f"Test folder cannot be mapped: {folder.name}")
        true_index = class_names.index(normalized_name)
        for path in folder.iterdir():
            if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            image = Image.open(path)
            image = ImageOps.exif_transpose(image).convert("RGB").resize((128, 128), Image.Resampling.NEAREST)
            array = np.expand_dims(np.asarray(image, dtype=np.float32), axis=0)
            prediction = model.predict(array, verbose=0)[0]
            if prediction.shape != (25,) or not np.all(np.isfinite(prediction)):
                raise ValueError(f"Invalid prediction for {path}")
            true_indices.append(true_index)
            predicted_indices.append(int(np.argmax(prediction)))
            sample_count += 1

    if sample_count == 0:
        raise RuntimeError("No test images were found.")

    accuracy = float(np.mean(np.asarray(true_indices) == np.asarray(predicted_indices)))
    matrix = np.zeros((len(class_names), len(class_names)), dtype=int)
    for true_index, predicted_index in zip(true_indices, predicted_indices):
        matrix[true_index, predicted_index] += 1

    precision = []
    recall = []
    f1 = []
    support = []
    for index in range(len(class_names)):
        true_positive = int(matrix[index, index])
        predicted_positive = int(matrix[:, index].sum())
        actual_positive = int(matrix[index, :].sum())
        class_precision = true_positive / predicted_positive if predicted_positive else 0.0
        class_recall = true_positive / actual_positive if actual_positive else 0.0
        class_f1 = (
            2 * class_precision * class_recall / (class_precision + class_recall)
            if class_precision + class_recall
            else 0.0
        )
        precision.append(class_precision)
        recall.append(class_recall)
        f1.append(class_f1)
        support.append(actual_positive)

    print(f"Test samples: {sample_count}")
    print(f"Overall test-set accuracy: {accuracy:.4f}")
    print("Per-class metrics:")
    for index, name in enumerate(class_names):
        print(f"{name}: precision={precision[index]:.4f}, recall={recall[index]:.4f}, f1={f1[index]:.4f}, support={int(support[index])}")
    print("Confusion matrix:")
    print(matrix)


if __name__ == "__main__":
    main()
