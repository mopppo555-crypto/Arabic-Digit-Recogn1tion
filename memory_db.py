
import json
import sqlite3
from datetime import datetime
from pathlib import Path


# Database location
DB_PATH = Path(__file__).resolve().parent / "data" / "memory.db"


def get_connection():

    DB_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    return sqlite3.connect(DB_PATH)


def initialize_database():

    with get_connection() as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS predictions (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                fingerprint TEXT NOT NULL UNIQUE,

                image BLOB NOT NULL,

                result TEXT NOT NULL,

                predictions TEXT NOT NULL,

                model TEXT NOT NULL,

                direction TEXT NOT NULL,

                created_at TEXT NOT NULL
            )
        """)

        conn.commit()


def save_prediction(
    fingerprint,
    image_bytes,
    result,
    predictions,
    model,
    direction
):

    initialize_database()

    with get_connection() as conn:

        cursor = conn.execute("""
            INSERT OR IGNORE INTO predictions
            (
                fingerprint,
                image,
                result,
                predictions,
                model,
                direction,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (

            fingerprint,

            sqlite3.Binary(image_bytes),

            result,

            json.dumps(
                predictions,
                ensure_ascii=False
            ),

            model,

            direction,

            datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            )

        ))

        conn.commit()

        return cursor.rowcount > 0


def get_all_predictions():

    initialize_database()

    with get_connection() as conn:

        conn.row_factory = sqlite3.Row

        rows = conn.execute("""
            SELECT
                id,
                image,
                result,
                predictions,
                model,
                direction,
                created_at

            FROM predictions

            ORDER BY id DESC
        """).fetchall()

    return [
        dict(row)
        for row in rows
    ]


def delete_prediction(record_id):

    initialize_database()

    with get_connection() as conn:

        conn.execute(
            "DELETE FROM predictions WHERE id = ?",
            (record_id,)
        )

        conn.commit()
