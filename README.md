# KRISHIMITRA AI

**Your Trusted, Multilingual Farming Companion**

KRISHIMITRA AI is an educational Streamlit application that combines an existing 25-class plant leaf CNN, image-quality checks, local crop observations and official agricultural resource links.

## Team and attribution

- **Student Developer & Integration:** SAVALAPURAM GUNAKARA RAO
- **Institution:** AITAM College, Tekkali, Andhra Pradesh
- **Original CNN model contributor:** S. Senthamil Selvan
- **Original repository:** https://github.com/selvan-01/Plant-Leaf-Disease-Detection-CNN

The original CNN model, architecture work and pretrained weights were provided by S. Senthamil Selvan. This project does not claim ownership of the original model, dataset or pretrained weights.

## Features

- Leaf upload and CNN prediction
- Reliability Passport
- New, previously unseen JPG/JPEG/PNG leaf-photo support
- Preliminary Unknown / Unsupported Image warnings
- SmartGrow educational guidance
- Crop Health Timeline using SQLite
- English, Telugu and Hindi interface strings
- Text-based voice assistant fallback
- Open-Meteo weather advisory
- Official KVK/agriculture resource links
- Feedback storage and local administrative review
- Privacy-conscious observation storage

## Technologies

- Python 3
- TensorFlow / Keras
- Streamlit
- NumPy
- Pillow
- OpenCV
- SQLite
- Open-Meteo API

## Folder structure

```text
app.py
model1.h5
model1.json
Cnn_train_fin.py
predict.py
predict_GUI.py
test_model.py
evaluate_model.py
PROJECT_AUDIT.md
models/
services/
translations/
pages/
tests/
data/
dataset/
testing_data/
```

## Installation

```powershell
cd "C:\Users\S GUNAKARA RAO\Plant-Leaf-Disease-Detection-CNN"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Run locally

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The application is normally available at `http://localhost:8501`.

## Tests and checks

```powershell
python -m compileall .
python -m pip check
python -m pytest -q tests
```

## Model evaluation

The evaluation script reads test directories and does not retrain or overwrite `model1.h5`:

```powershell
.\.venv\Scripts\python.exe evaluate_model.py
```

Run it to obtain actual test-set accuracy and per-class metrics. Model loading success is not a substitute for real-world field validation.

## Privacy and storage

Observations and feedback are stored locally in `data/krishimitra.db`. Uploaded photos are not copied to permanent storage unless a future explicit image-storage feature is implemented.

Cloud deployments may have ephemeral local storage and should not be considered a permanent private database. Export important records before deployment restarts or teardown.

## Limitations

- Softmax confidence is not an independently verified diagnosis.
- Weather data is informational and is not plant-disease evidence.
- The voice assistant is currently text-only.
- Expert and pesticide advice must be obtained through official agricultural professionals.
- No real-world field accuracy claim is made.

## Licensing status

No license file was found in the audited repository. Source, model weights and dataset redistribution should not proceed publicly without establishing redistribution rights.
