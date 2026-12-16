"""SQLite storage. Privacy rule: only embeddings and decisions are stored, never face images.

Tables
  voters  - one row per person allowed to vote today (random id + 128 float32 values)
  events  - every gate check: decision, best score, quality and liveness results
  reviews - cases the system was not sure about, waiting for an officer
"""
from __future__ import annotations

import json
import sqlite3
import time
import uuid
from pathlib import Path

import numpy as np

MEMORY = ":memory:"

SCHEMA = """
CREATE TABLE IF NOT EXISTS voters (
  voter_id   TEXT PRIMARY KEY,
  booth      TEXT,
  created_at REAL,
  source     TEXT,             -- 'auto' (new voter) or 'officer' (approved after review)
  embedding  BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS events (
  event_id   INTEGER PRIMARY KEY AUTOINCREMENT,
  ts         REAL,
  booth      TEXT,
  decision   TEXT,             -- NEW, REPEAT, REVIEW, REJECTED_QUALITY, REJECTED_LIVENESS, NO_FACE, MULTIPLE_FACES
  score      REAL,             -- best cosine similarity against enrolled voters (NULL if not matched)
  matched_id TEXT,
  details    TEXT              -- JSON: quality, liveness, timings
);
CREATE TABLE IF NOT EXISTS reviews (
  review_id  INTEGER PRIMARY KEY AUTOINCREMENT,
  event_id   INTEGER,
  ts         REAL,
  score      REAL,
  matched_id TEXT,
  status     TEXT DEFAULT 'PENDING',   -- PENDING, APPROVED_NEW, REJECTED_REPEAT
  officer_note TEXT,
  embedding  BLOB NOT NULL
);
"""


class Store:
    def __init__(self, path: str | Path):
        if str(path) == MEMORY:                          # private to this object, gone when it is closed
            self.db = sqlite3.connect(MEMORY, check_same_thread=False)
            self.db.execute("PRAGMA temp_store=MEMORY")  # SQLite's own temporary tables stay off the disk too
        else:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.executescript(SCHEMA)
        self._cache: tuple[list[str], np.ndarray] | None = None

    # ---------- voters ----------
    def gallery(self) -> tuple[list[str], np.ndarray]:
        """All enrolled embeddings as one (N, 128) matrix for fast matching."""
        if self._cache is None:
            rows = self.db.execute("SELECT voter_id, embedding FROM voters").fetchall()
            ids = [r[0] for r in rows]
            mat = np.stack([np.frombuffer(r[1], np.float32) for r in rows]) if rows else np.zeros((0, 128), np.float32)
            self._cache = (ids, mat)
        return self._cache

    def voter_info(self, voter_id: str) -> dict | None:
        row = self.db.execute("SELECT booth, created_at, source FROM voters WHERE voter_id=?", (voter_id,)).fetchone()
        return None if row is None else {"booth": row[0], "created_at": row[1], "source": row[2]}

    def enroll(self, emb: np.ndarray, booth: str, source: str = "auto") -> str:
        vid = uuid.uuid4().hex[:10]
        self.db.execute("INSERT INTO voters VALUES (?,?,?,?,?)",
                        (vid, booth, time.time(), source, emb.astype(np.float32).tobytes()))
        self.db.commit()
        self._cache = None
        return vid

    # ---------- events ----------
    def log(self, booth: str, decision: str, score: float | None, matched: str | None, details: dict) -> int:
        cur = self.db.execute("INSERT INTO events (ts, booth, decision, score, matched_id, details) VALUES (?,?,?,?,?,?)",
                              (time.time(), booth, decision, score, matched, json.dumps(details)))
        self.db.commit()
        return int(cur.lastrowid)

    def events(self, limit: int = 1000) -> list[dict]:
        cur = self.db.execute("SELECT event_id, ts, booth, decision, score, matched_id, details FROM events "
                              "ORDER BY event_id DESC LIMIT ?", (limit,))
        cols = [c[0] for c in cur.description]
        return [dict(zip(cols, r)) for r in cur.fetchall()]

    # ---------- officer review ----------
    def add_review(self, event_id: int, score: float, matched: str | None, emb: np.ndarray) -> int:
        cur = self.db.execute("INSERT INTO reviews (event_id, ts, score, matched_id, embedding) VALUES (?,?,?,?,?)",
                              (event_id, time.time(), score, matched, emb.astype(np.float32).tobytes()))
        self.db.commit()
        return int(cur.lastrowid)

    def pending_reviews(self) -> list[dict]:
        cur = self.db.execute("SELECT review_id, event_id, ts, score, matched_id FROM reviews "
                              "WHERE status='PENDING' ORDER BY review_id")
        cols = [c[0] for c in cur.description]
        return [dict(zip(cols, r)) for r in cur.fetchall()]

    def resolve_review(self, review_id: int, approve_as_new: bool, booth: str, note: str = "") -> str | None:
        row = self.db.execute("SELECT embedding FROM reviews WHERE review_id=?", (review_id,)).fetchone()
        if row is None:
            return None
        vid = None
        if approve_as_new:
            vid = self.enroll(np.frombuffer(row[0], np.float32), booth, source="officer")
        self.db.execute("UPDATE reviews SET status=?, officer_note=? WHERE review_id=?",
                        ("APPROVED_NEW" if approve_as_new else "REJECTED_REPEAT", note, review_id))
        self.db.commit()
        return vid

    # ---------- housekeeping ----------
    def counts(self) -> dict:
        n_vot = self.db.execute("SELECT COUNT(*) FROM voters").fetchone()[0]
        by = dict(self.db.execute("SELECT decision, COUNT(*) FROM events GROUP BY decision").fetchall())
        pend = self.db.execute("SELECT COUNT(*) FROM reviews WHERE status='PENDING'").fetchone()[0]
        return {"voters": n_vot, "pending_reviews": pend, **by}

    def wipe(self) -> None:
        """Delete all election data (run after the election; embeddings must not be kept)."""
        self.db.executescript("DELETE FROM voters; DELETE FROM events; DELETE FROM reviews;")
        self.db.commit()
        self.db.execute("VACUUM")
        self._cache = None
