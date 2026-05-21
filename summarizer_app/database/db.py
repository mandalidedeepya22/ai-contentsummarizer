import json
import os
import sqlite3
from datetime import datetime
from typing import List, Optional


class HistoryDB:
    def __init__(self, db_path: str = "history.db"):
        self.db_path = db_path
        db_dir = os.path.dirname(self.db_path)
        if db_dir and not os.path.exists(db_dir):
            os.makedirs(db_dir, exist_ok=True)
        self.connection = sqlite3.connect(self.db_path, check_same_thread=False)
        self.connection.row_factory = sqlite3.Row
        self._create_table()

    def _create_table(self) -> None:
        query = """
        CREATE TABLE IF NOT EXISTS summaries (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source_type TEXT,
            source_value TEXT,
            raw_text TEXT,
            summary_short TEXT,
            summary_detailed TEXT,
            bullets TEXT,
            takeaways TEXT,
            keywords TEXT,
            topics TEXT,
            sentiment TEXT,
            created_at TEXT
        )
        """
        self.connection.execute(query)
        self.connection.commit()

    def add_entry(
        self,
        source_type: str,
        source_value: str,
        raw_text: str,
        summary_short: str,
        summary_detailed: str,
        bullets: List[str],
        takeaways: List[str],
        keywords: List[str],
        topics: List[str],
        sentiment: str,
    ) -> int:
        query = """
        INSERT INTO summaries (
            source_type, source_value, raw_text, summary_short, summary_detailed,
            bullets, takeaways, keywords, topics, sentiment, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        cursor = self.connection.cursor()
        cursor.execute(
            query,
            (
                source_type,
                source_value,
                raw_text,
                summary_short,
                summary_detailed,
                json.dumps(bullets, ensure_ascii=False),
                json.dumps(takeaways, ensure_ascii=False),
                json.dumps(keywords, ensure_ascii=False),
                json.dumps(topics, ensure_ascii=False),
                sentiment,
                datetime.utcnow().isoformat(),
            ),
        )
        self.connection.commit()
        return cursor.lastrowid

    def fetch_history(self, limit: int = 20) -> List[sqlite3.Row]:
        query = "SELECT * FROM summaries ORDER BY id DESC LIMIT ?"
        cursor = self.connection.cursor()
        cursor.execute(query, (limit,))
        return cursor.fetchall()

    def delete_entry(self, entry_id: int) -> None:
        query = "DELETE FROM summaries WHERE id = ?"
        self.connection.execute(query, (entry_id,))
        self.connection.commit()

    def clear_history(self) -> None:
        query = "DELETE FROM summaries"
        self.connection.execute(query)
        self.connection.commit()

    def get_entry(self, entry_id: int) -> Optional[sqlite3.Row]:
        query = "SELECT * FROM summaries WHERE id = ?"
        cursor = self.connection.cursor()
        cursor.execute(query, (entry_id,))
        return cursor.fetchone()
