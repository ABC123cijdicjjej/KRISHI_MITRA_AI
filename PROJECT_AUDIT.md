# PROJECT_AUDIT.md

## Project identity

- **Application:** KRISHIMITRA AI
- **Tagline:** Your Trusted, Multilingual Farming Companion
- **Student Developer & Integration:** SAVALAPURAM GUNAKARA RAO
- **Institution:** AITAM College, Tekkali, Andhra Pradesh
- **Original CNN contributor:** S. Senthamil Selvan
- **Original repository:** https://github.com/selvan-01/Plant-Leaf-Disease-Detection-CNN

## Existing functionality

- Original CNN architecture: five convolution/pooling blocks, Batch Normalization, Dropout and a 25-unit Softmax output.
- Existing weights: `model1.h5`.
- Existing architecture JSON: `model1.json`.
- Training and testing directory structures for 25 PlantVillage categories.
- Original Tkinter and prediction scripts remain in the repository.
- A prior Streamlit application existed and was retained as the active entry point.

## Verified environment

- Python 3.13.5
- TensorFlow 2.21.0
- Streamlit 1.67.0
- NumPy 2.5.5
- Pillow 13.0.0
- OpenCV 5.1.0

The weights loaded successfully into the rebuilt architecture with input `(None, 128, 128, 3)` and output `(None, 25)`.

## Class mapping

The exact active mapping is stored in `models/class_names.json`. It is based on sorted training-directory folder names and therefore represents indices 0–24 for the original training configuration.

One confirmed naming mismatch is:

- Training: `Corn_(maize)___Common_rust`
- Testing: `Corn_(maize)___Common_rust_`

This is a test-folder naming inconsistency, not evidence that the model prediction index changed. The test evaluator must normalize this folder name explicitly and must not silently claim the mismatched name is a separate plant disease class.

## Preprocessing audit

- Training script uses `rescale=None`, then augmentation.
- Testing script in `Cnn_train_fin.py` uses `rescale=1./255`.
- Existing prediction scripts use raw 0–255 image arrays.
- The current application and predictor preserve raw 0–255 RGB arrays and a 128 × 128 NEAREST resize.

Successful model loading does not prove preprocessing or prediction accuracy.

## Model limitations

- Dataset test accuracy is not real-world field accuracy.
- A Softmax score is not independently verified accuracy.
- The model may classify unrelated or unsupported images as one of 25 categories.
- No external expert-reviewed diagnostic labels are stored in the app.
- No retraining was performed.
- `model1.h5` was not modified.

## Licensing

No repository license file or license declaration was found during the workspace audit. Redistribution rights for source, model weights and dataset should not be assumed. Do not publish the model or dataset publicly until the required permissions are established.

## Implementation status

Implemented:

- KRISHIMITRA AI branding and responsive Streamlit interface.
- English, Telugu and Hindi interface translation files.
- CNN loading, label mapping and image quality checks.
- Reliability Passport.
- Local SQLite observations and feedback.
- Crop Health Timeline, filters, CSV export and metadata comparison.
- SmartGrow educational guide structure with source links.
- Text-only voice fallback.
- Open-Meteo current weather retrieval.
- Official-source Expert Connect links.
- `.env.example`, `.gitignore`, audit and evaluation tooling.

Pending or explicitly unavailable:

- Browser speech-to-text/text-to-speech is not connected.
- No genuine expert-verification workflow or expert directory has been verified.
- Uploaded photographs are not permanently stored, so photograph comparison is not available in this privacy-preserving implementation.
- PDF export is not enabled because an additional PDF workflow is not needed for the core verified implementation.
- Cloud persistence is not guaranteed.
- Performance on real-world field images has not been established.

## Actual test-set evaluation

- Test images evaluated: 127
- Measured repository test-set accuracy: 66.14%
- The result is dataset test accuracy only, not real-world field accuracy.
- The evaluation used raw 0–255 RGB arrays, 128 × 128 NEAREST resize and the normalized test-folder name `Corn_(maize)___Common_rust`.

## Independent unseen-photo evaluation

- Evaluated folder: `testing_data`
- The folder is outside `dataset/train` and `dataset/test`.
- Evaluated images: 31
- Exact label matches: 28/31
- Measured independent-folder match rate: 90.32%
- Preliminary uncertainty warnings: 1/31
- Preliminary Unknown / Unsupported warnings: 1/31
- These results measure exact filename-mapped labels for this image folder only. They are not real-world field accuracy and do not calibrate an out-of-distribution detector.
