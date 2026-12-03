from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from .config import user_data_dir


class HistoryStore:
    def __init__(self) -> None:
        self.db_path = user_data_dir() / "history.sqlite3"
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self) -> None:
        with self._connect() as con:
            con.execute("""CREATE TABLE IF NOT EXISTS generations (
                id INTEGER PRIMARY KEY AUTOINCREMENT, image_path TEXT NOT NULL UNIQUE,
                prompt TEXT NOT NULL, negative_prompt TEXT NOT NULL DEFAULT '',
                width INTEGER NOT NULL, height INTEGER NOT NULL, seed INTEGER NOT NULL,
                model_id TEXT NOT NULL DEFAULT '', model_name TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)""")
            columns = {row["name"] for row in con.execute("PRAGMA table_info(generations)").fetchall()}
            if "model_id" not in columns:
                con.execute("ALTER TABLE generations ADD COLUMN model_id TEXT NOT NULL DEFAULT ''")
            if "model_name" not in columns:
                con.execute("ALTER TABLE generations ADD COLUMN model_name TEXT NOT NULL DEFAULT ''")

    def add(self, image_path: str, prompt: str, negative_prompt: str,
            width: int, height: int, seed: int,
            model_id: str = "", model_name: str = "") -> None:
        with self._connect() as con:
            con.execute("""INSERT OR REPLACE INTO generations
                (image_path, prompt, negative_prompt, width, height, seed, model_id, model_name)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (image_path, prompt, negative_prompt, width, height, seed, model_id, model_name))

    def list_recent(self, limit: int = 200) -> list[dict[str, Any]]:
        with self._connect() as con:
            rows = con.execute("SELECT * FROM generations ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [dict(row) for row in rows if Path(row["image_path"]).is_file()]

    def delete(self, image_path: str) -> None:
        with self._connect() as con:
            con.execute("DELETE FROM generations WHERE image_path = ?", (image_path,))
