import json
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[1] / "translations"


def load_language(language_code):
    path = BASE_DIR / f"{language_code}.json"
    if not path.is_file():
        path = BASE_DIR / "en.json"
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)
