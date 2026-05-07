# src/storage.py
# Local SQLite storage. No external database services.
# Schema reflects MAMS-ACSA (aspect_category instead of aspect_term/domain).

import sqlite3

import pandas as pd

from src import config
from src.utils import log_message


class SQLiteStorage:
    def __init__(self, path=None):
        self.path = path or config.DB_PATH
        self.conn = sqlite3.connect(self.path)
        self._create_tables()

    # ── Schema ───────────────────────────────────────────────

    def _create_tables(self):
        cursor = self.conn.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS samples (
                sample_id        TEXT PRIMARY KEY,
                sentence_id      TEXT,
                original_split   TEXT,
                sentence         TEXT,
                aspect_category  TEXT,
                polarity         TEXT,
                label_id         INTEGER
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                run_id         TEXT,
                model_name     TEXT,
                seed           INTEGER,
                data_fraction  REAL,
                sample_id      TEXT,
                gold_label     INTEGER,
                pred_label     INTEGER,
                confidence     REAL
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS metrics (
                run_id         TEXT,
                model_name     TEXT,
                seed           INTEGER,
                data_fraction  REAL,
                split          TEXT,
                accuracy       REAL,
                macro_f1       REAL,
                weighted_f1    REAL
            )
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS run_logs (
                run_id      TEXT,
                model_name  TEXT,
                seed        INTEGER,
                start_time  TEXT,
                end_time    TEXT,
                status      TEXT,
                notes       TEXT
            )
        """)

        self.conn.commit()

    # ── Writers ──────────────────────────────────────────────

    def save_samples(self, df):
        """Insert or replace all rows from the filtered DataFrame."""
        records = [
            (
                row.sample_id,
                row.sentence_id,
                row.original_split,
                row.sentence,
                row.aspect_category,
                row.polarity,
                int(row.label_id),
            )
            for row in df.itertuples(index=False)
        ]
        cursor = self.conn.cursor()
        cursor.executemany(
            "INSERT OR REPLACE INTO samples VALUES (?, ?, ?, ?, ?, ?, ?)",
            records,
        )
        self.conn.commit()
        log_message(f"[storage] Saved {len(records)} samples to SQLite.")

    def save_predictions(self, df, run_id, model_name, seed, data_fraction):
        records = [
            (
                run_id,
                model_name,
                seed,
                data_fraction,
                row.sample_id,
                int(row.gold_label),
                int(row.pred_label),
                float(row.confidence),
            )
            for row in df.itertuples(index=False)
        ]
        cursor = self.conn.cursor()
        cursor.executemany(
            "INSERT INTO predictions VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            records,
        )
        self.conn.commit()

    def save_metrics(self, metrics_rows):
        """
        metrics_rows: list of dicts with keys:
          run_id, model_name, seed, data_fraction, split,
          accuracy, macro_f1, weighted_f1
        """
        records = [
            (
                r["run_id"], r["model_name"], r["seed"], r["data_fraction"],
                r["split"], r["accuracy"], r["macro_f1"], r["weighted_f1"],
            )
            for r in metrics_rows
        ]
        cursor = self.conn.cursor()
        cursor.executemany(
            "INSERT INTO metrics VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            records,
        )
        self.conn.commit()

    def save_run_log(self, run_id, model_name, seed, start_time, end_time, status, notes=""):
        cursor = self.conn.cursor()
        cursor.execute(
            "INSERT INTO run_logs VALUES (?, ?, ?, ?, ?, ?, ?)",
            (run_id, model_name, seed, start_time, end_time, status, notes),
        )
        self.conn.commit()

    def close(self):
        self.conn.close()