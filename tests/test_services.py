import io
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from services.database import (
    DATABASE_PATH,
    delete_observation,
    export_csv,
    initialize_database,
    list_observations,
    save_observation,
)
from services.image_quality import assess_image
from services.predictor import analyze_prediction, load_class_names, load_model
from services.translation_service import load_language
from services.weather import fetch_weather


def make_image_bytes(width=256, height=256, color=(120, 150, 90)):
    output = io.BytesIO()
    Image.new("RGB", (width, height), color).save(output, format="PNG")
    return output.getvalue()


def test_class_mapping_and_model_load():
    names = load_class_names()
    assert len(names) == 25
    model = load_model()
    assert model.input_shape == (None, 128, 128, 3)
    assert model.output_shape == (None, 25)


def test_valid_and_invalid_image_quality():
    valid = assess_image(make_image_bytes())
    assert valid["valid"] is True
    assert valid["width"] == 256
    invalid = assess_image(b"not an image")
    assert invalid["valid"] is False
    assert "file_format_status" in invalid
    assert "file_size_bytes" in invalid


def test_small_image_quality():
    quality = assess_image(make_image_bytes(64, 64))
    assert quality["resolution_status"] in {"Too small", "Low resolution"}


def test_translation_loading():
    for code in ("en", "te", "hi"):
        strings = load_language(code)
        assert "app_name" in strings
        assert "upload" in strings
        assert "predict" in strings


def test_sqlite_observation_crud(tmp_path, monkeypatch):
    import services.database as database
    monkeypatch.setattr(database, "DATABASE_PATH", tmp_path / "test.db")
    initialize_database()
    observation_id = save_observation({
        "crop": "Tomato",
        "nickname": "Plot 1",
        "filename": "leaf.jpg",
        "image_quality_status": "Good",
        "model_availability": "Model available",
        "predicted_class": "Tomato___Healthy",
        "model_score": 92.5,
        "model_version": "model1.h5",
        "validation_status": "Prediction not independently validated",
        "farmer_notes": "Test record",
    })
    records = list_observations(search="Plot 1")
    assert len(records) == 1
    assert export_csv(records)
    delete_observation(observation_id)
    assert list_observations(search="Plot 1") == []


def test_prediction_output_shape():
    model = load_model()
    output = model.predict(np.zeros((1, 128, 128, 3), dtype=np.float32), verbose=0)
    assert output.shape == (1, 25)
    assert np.all(np.isfinite(output))


def test_prediction_uncertainty_and_unknown_warning():
    predictions = np.full(25, 0.04, dtype=np.float32)
    predictions[3] = 0.04
    quality = {"quality_status": "Good"}
    result = analyze_prediction(predictions, quality)
    assert result["uncertain"] is True
    assert result["possible_unknown"] is True
    assert "Unknown / Unsupported" in result["unknown_status"]
