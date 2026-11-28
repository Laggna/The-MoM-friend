"""SQLite metadata + Markdown/JSON meeting files."""

import json
import shutil
import sqlite3
import uuid
from datetime import datetime
from pathlib import Path

from config import DB_PATH, MEETINGS_DIR


class MeetingStorage:
    def __init__(self, db_path: Path = DB_PATH):
        self.db_path = Path(db_path)
        self._init_db()

    def _connect(self):
        return sqlite3.connect(self.db_path)

    def _init_db(self):
        with self._connect() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS meetings (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    start_time TEXT,
                    end_time TEXT,
                    duration_seconds REAL,
                    transcript_path TEXT,
                    mom_path TEXT,
                    metadata_path TEXT,
                    created_at TEXT NOT NULL
                )
            """)

    def create_meeting(self, title="Untitled Meeting"):
        meeting_id = uuid.uuid4().hex[:8]
        directory = MEETINGS_DIR / meeting_id
        directory.mkdir(parents=True, exist_ok=False)
        now = datetime.now().isoformat(timespec="seconds")
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO meetings(id,title,start_time,created_at) VALUES(?,?,?,?)",
                (meeting_id, title.strip()[:200] or "Untitled Meeting", now, now),
            )
        return meeting_id, directory

    def finish_meeting(self, meeting_id, duration_seconds):
        now = datetime.now().isoformat(timespec="seconds")
        with self._connect() as conn:
            conn.execute(
                "UPDATE meetings SET end_time=?, duration_seconds=? WHERE id=?",
                (now, float(duration_seconds), meeting_id),
            )

    def _meeting_dir(self, meeting_id):
        if not meeting_id or Path(meeting_id).name != meeting_id or not all(c.isalnum() for c in meeting_id):
            raise ValueError("Invalid meeting id")
        directory = MEETINGS_DIR / meeting_id
        if not directory.is_dir():
            raise FileNotFoundError("Meeting not found")
        return directory

    def save_transcript(self, meeting_id, transcript_md):
        directory = self._meeting_dir(meeting_id)
        path = directory / "transcript.md"
        path.write_text(transcript_md, encoding="utf-8")
        with self._connect() as conn:
            conn.execute("UPDATE meetings SET transcript_path=? WHERE id=?", (str(path), meeting_id))

    def save_mom(self, meeting_id, mom_md):
        directory = self._meeting_dir(meeting_id)
        path = directory / "mom.md"
        path.write_text(mom_md, encoding="utf-8")
        with self._connect() as conn:
            conn.execute("UPDATE meetings SET mom_path=? WHERE id=?", (str(path), meeting_id))

    def save_metadata(self, meeting_id, metadata):
        directory = self._meeting_dir(meeting_id)
        path = directory / "metadata.json"
        payload = dict(metadata)
        payload["id"] = meeting_id
        payload["saved_at"] = datetime.now().isoformat(timespec="seconds")
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        with self._connect() as conn:
            conn.execute("UPDATE meetings SET metadata_path=? WHERE id=?", (str(path), meeting_id))

    def get_meeting(self, meeting_id):
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute("SELECT * FROM meetings WHERE id=?", (meeting_id,)).fetchone()
            return dict(row) if row else None

    def list_meetings(self):
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute("SELECT * FROM meetings ORDER BY start_time DESC").fetchall()
            return [dict(row) for row in rows]

    def read_file(self, meeting_id, field):
        meeting = self.get_meeting(meeting_id)
        if not meeting or field not in {"transcript_path", "mom_path"}:
            return None
        path = meeting.get(field)
        if not path:
            return None
        return Path(path).read_text(encoding="utf-8")

    def delete_meeting(self, meeting_id):
        directory = self._meeting_dir(meeting_id)
        shutil.rmtree(directory)
        with self._connect() as conn:
            conn.execute("DELETE FROM meetings WHERE id=?", (meeting_id,))
        return True

    def export_meeting(self, meeting_id, export_path: Path):
        source = self._meeting_dir(meeting_id)
        export_path = Path(export_path)
        export_path.mkdir(parents=True, exist_ok=True)
        destination = export_path / f"ddt_mis_{meeting_id}"
        shutil.make_archive(str(destination), "zip", root_dir=source)
        return destination.with_suffix(".zip")
