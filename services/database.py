import csv
import io
import sqlite3
import uuid
from datetime import datetime
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[1]
DATABASE_PATH = BASE_DIR / "data" / "krishimitra.db"


def get_connection():
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database():
    with get_connection() as connection:
        connection.executescript("""
            CREATE TABLE IF NOT EXISTS observations (
                id TEXT PRIMARY KEY,
                observed_at TEXT NOT NULL,
                crop TEXT,
                nickname TEXT,
                filename TEXT,
                image_quality_status TEXT,
                model_availability TEXT,
                predicted_class TEXT,
                model_score REAL,
                model_version TEXT,
                validation_status TEXT,
                farmer_notes TEXT
            );
            CREATE TABLE IF NOT EXISTS feedback (
                id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                helpful TEXT,
                incorrect_report INTEGER DEFAULT 0,
                feedback_text TEXT,
                follow_up_status TEXT DEFAULT 'Pending review'
            );
        """)


def save_observation(record):
    initialize_database()
    observation_id = record.get("id") or str(uuid.uuid4())
    values = (
        observation_id,
        record.get("observed_at") or datetime.now().isoformat(timespec="seconds"),
        record.get("crop"),
        record.get("nickname"),
        record.get("filename"),
        record.get("image_quality_status"),
        record.get("model_availability"),
        record.get("predicted_class"),
        record.get("model_score"),
        record.get("model_version"),
        record.get("validation_status"),
        record.get("farmer_notes"),
    )
    with get_connection() as connection:
        connection.execute("""
            INSERT OR REPLACE INTO observations
            (id, observed_at, crop, nickname, filename, image_quality_status,
             model_availability, predicted_class, model_score, model_version,
             validation_status, farmer_notes)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, values)
    return observation_id


def list_observations(crop=None, date_from=None, date_to=None, search=None):
    initialize_database()
    query = "SELECT * FROM observations WHERE 1=1"
    parameters = []
    if crop:
        query += " AND crop = ?"
        parameters.append(crop)
    if date_from:
        query += " AND substr(observed_at, 1, 10) >= ?"
        parameters.append(date_from)
    if date_to:
        query += " AND substr(observed_at, 1, 10) <= ?"
        parameters.append(date_to)
    if search:
        query += " AND (COALESCE(nickname, '') LIKE ? OR COALESCE(farmer_notes, '') LIKE ? OR COALESCE(predicted_class, '') LIKE ?)"
        term = f"%{search}%"
        parameters.extend([term, term, term])
    query += " ORDER BY observed_at DESC"
    with get_connection() as connection:
        return [dict(row) for row in connection.execute(query, parameters).fetchall()]


def get_observation(observation_id):
    initialize_database()
    with get_connection() as connection:
        row = connection.execute("SELECT * FROM observations WHERE id = ?", (observation_id,)).fetchone()
        return dict(row) if row else None


def delete_observation(observation_id):
    with get_connection() as connection:
        connection.execute("DELETE FROM observations WHERE id = ?", (observation_id,))


def export_csv(records):
    if not records:
        return ""
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=list(records[0].keys()))
    writer.writeheader()
    writer.writerows(records)
    return output.getvalue()


def save_feedback(helpful, feedback_text="", incorrect_report=False):
    initialize_database()
    feedback_id = str(uuid.uuid4())
    with get_connection() as connection:
        connection.execute("""
            INSERT INTO feedback (id, created_at, helpful, incorrect_report, feedback_text)
            VALUES (?, ?, ?, ?, ?)
        """, (feedback_id, datetime.now().isoformat(timespec="seconds"), helpful, int(incorrect_report), feedback_text))
    return feedback_id


def list_feedback():
    initialize_database()
    with get_connection() as connection:
        return [dict(row) for row in connection.execute("SELECT * FROM feedback ORDER BY created_at DESC").fetchall()]
