"""
Evaluate model1.h5 against testing_data, an independent folder outside
dataset/train and dataset/test.

This script reports measured results only. It does not change model1.h5.
"""

from pathlib import Path
import json

import numpy as np
from PIL import Image, ImageOps

from services.image_quality import assess_image
from services.predictor import analyze_prediction, load_model


BASE_DIR = Path(__file__).resolve().parent
UNSEEN_DIR = BASE_DIR / "testing_data"
CLASS_NAMES_PATH = BASE_DIR / "models" / "class_names.json"


LABELS_BY_FILENAME = {
    "a.blackrot.JPG": "Apple___Black_rot",
    "a.cedar.JPG": "Apple___Cedar_apple_rust",
    "a.cedar2.JPG": "Apple___Cedar_apple_rust",
    "a.healthy.JPG": "Apple___Healthy",
    "a.scab.JPG": "Apple___Apple_scab",
    "c.Cercosporaleaf_spotGray_leaf_spot.JPG": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "c.NorthernLeafBlight.jpg": "Corn_(maize)___Northern_Leaf_Blight",
    "c.commonrust.JPG": "Corn_(maize)___Common_rust",
    "c.healthy.jpg": "Corn_(maize)___Healthy",
    "g.blckrot.JPG": "Grape___Black_rot",
    "g.esca.JPG": "Grape___Esca_(Black_Measles)",
    "g.healthy.JPG": "Grape___Healthy",
    "g.leafblight.JPG": "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "p.earlyblight.JPG": "Potato___Early_blight",
    "p.healthy (2).JPG": "Potato___Healthy",
    "p.healthy.JPG": "Potato___Healthy",
    "p.lateblight.JPG": "Potato___Late_blight",
    "t.bacterialspot.JPG": "Tomato___Bacterial_spot",
    "t.earlyblight.JPG": "Tomato___Early_blight",
    "t.healthy.JPG": "Tomato___Healthy",
    "t.lateblight.JPG": "Tomato___Late_blight",
    "t.leafmold (2).JPG": "Tomato___Leaf_Mold",
    "t.leafmold.JPG": "Tomato___Leaf_Mold",
    "t.mosaicvirus.JPG": "Tomato___Tomato_mosaic_virus",
    "t.septleafmold.JPG": "Tomato___Septoria_leaf_spot",
    "t.spider.JPG": "Tomato___Spider_mites Two-spotted_spider_mite",
    "t.target1.JPG": "Tomato___Target_Spot",
    "t.targetspot (2).JPG": "Tomato___Target_Spot",
    "t.targetspot.JPG": "Tomato___Target_Spot",
    "t.yellocurls.JPG": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "t.yelloleafcurls.JPG": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
}


def main():
    with CLASS_NAMES_PATH.open("r", encoding="utf-8") as file:
        class_names = json.load(file)

    model = load_model()
    matched = 0
    uncertain = 0
    unknown_warnings = 0
    evaluated = 0

    print("Independent previously-unseen image evaluation")
    print(f"Folder: {UNSEEN_DIR}")

    for path in sorted(UNSEEN_DIR.iterdir()):
        if not path.is_file() or path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        expected = LABELS_BY_FILENAME.get(path.name)
        if expected is None:
            print(f"Skipped unmapped filename: {path.name}")
            continue

        image_bytes = path.read_bytes()
        quality = __import__("services.image_quality", fromlist=["assess_image"]).assess_image(
            image_bytes, path.name
        )
        image = Image.open(path)
        image = ImageOps.exif_transpose(image).convert("RGB").resize(
            (128, 128),
            Image.Resampling.NEAREST,
        )
        array = np.expand_dims(np.asarray(image, dtype=np.float32), axis=0)
        predictions = model.predict(array, verbose=0)[0]
        if predictions.shape != (25,) or not np.all(np.isfinite(predictions)):
            print(f"Invalid prediction: {path.name}")
            continue

        index = int(np.argmax(predictions))
        predicted = class_names[index]
        score = float(predictions[index] * 100)
        uncertainty = analyze_prediction(predictions, quality)
        evaluated += 1
        matched += int(predicted == expected)
        uncertain += int(uncertainty["uncertain"])
        unknown_warnings += int(uncertainty["possible_unknown"])

        print(
            f"{path.name}: expected={expected}; predicted={predicted}; "
            f"score={score:.2f}%; uncertain={uncertainty['uncertain']}"
        )

    if evaluated == 0:
        print("No images could be evaluated.")
        return
    print(f"Evaluated: {evaluated}")
    print(f"Exact label matches: {matched}/{evaluated}")
    print(f"Measured match rate: {matched / evaluated:.4f}")
    print(f"Preliminary uncertainty warnings: {uncertain}/{evaluated}")
    print(f"Unknown / unsupported preliminary warnings: {unknown_warnings}/{evaluated}")


if __name__ == "__main__":
    main()
