"""SQLite incident store. Safe to share between threads."""

from __future__ import annotations

import csv
import io
import logging
import sqlite3
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path

log = logging.getLogger(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS incidents (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp    TEXT    NOT NULL,
    sector       TEXT    NOT NULL,
    source       TEXT    NOT NULL,
    tracker_id   INTEGER,
    triage_level TEXT    NOT NULL,
    posture      TEXT    NOT NULL,
    confidence   REAL    NOT NULL,
    x1 INTEGER, y1 INTEGER, x2 INTEGER, y2 INTEGER,
    snapshot     TEXT
);
CREATE INDEX IF NOT EXISTS idx_incidents_timestamp ON incidents (timestamp);
CREATE INDEX IF NOT EXISTS idx_incidents_level ON incidents (triage_level);
CREATE INDEX IF NOT EXISTS idx_incidents_sector ON incidents (sector);
CREATE TABLE IF NOT EXISTS clearances (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT    NOT NULL,
    cleared   INTEGER NOT NULL,
    reason    TEXT    NOT NULL DEFAULT '',
    archive   TEXT
);
"""

# Columns added after v0.3.0; existing databases get them on open
ADDED_COLUMNS = (
    ("verification", "TEXT NOT NULL DEFAULT ''"),
    ("keypoints", "INTEGER NOT NULL DEFAULT 0"),
    ("frame_width", "INTEGER NOT NULL DEFAULT 0"),  # 0 = logged before frame size was kept
    ("frame_height", "INTEGER NOT NULL DEFAULT 0"),
)

CSV_COLUMNS = [
    "id", "timestamp", "sector", "source", "tracker_id", "triage_level",
    "posture", "confidence", "box", "snapshot", "verification", "keypoints",
    "frame_width", "frame_height",
]  # fmt: skip


def _row_to_dict(row: sqlite3.Row) -> dict:
    data = dict(row)
    data["box"] = [data.pop("x1"), data.pop("y1"), data.pop("x2"), data.pop("y2")]
    return data


class IncidentStore:
    def __init__(self, db_path: Path, snapshots_dir: Path):
        self.db_path = Path(db_path)
        self.snapshots_dir = Path(snapshots_dir)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.snapshots_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(self.db_path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(SCHEMA)
        existing = {row[1] for row in self._db.execute("PRAGMA table_info(incidents)")}
        for name, decl in ADDED_COLUMNS:
            if name not in existing:
                self._db.execute(f"ALTER TABLE incidents ADD COLUMN {name} {decl}")
        self._db.commit()

    def close(self) -> None:
        with self._lock:
            self._db.close()

    # ------------------------------------------------------------------ writes

    def add(self, incident: dict) -> int:
        x1, y1, x2, y2 = (int(v) for v in incident["box"])
        with self._lock:
            cur = self._db.execute(
                "INSERT INTO incidents (timestamp, sector, source, tracker_id, triage_level, posture, "
                "confidence, x1, y1, x2, y2, snapshot, verification, keypoints, frame_width, frame_height) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    incident["timestamp"],
                    incident.get("sector", "Unspecified"),
                    incident.get("source", "unknown"),
                    incident.get("tracker_id"),
                    incident["triage_level"],
                    incident["posture"],
                    float(incident["confidence"]),
                    x1, y1, x2, y2,
                    incident.get("snapshot"),
                    incident.get("verification", ""),
                    int(incident.get("keypoints", 0)),
                    int(incident.get("frame_width", 0)),
                    int(incident.get("frame_height", 0)),
                ),
            )  # fmt: skip
            self._db.commit()
            return int(cur.lastrowid)

    def purge_older_than(self, days: int) -> int:
        """Delete incidents (and their snapshot files) older than `days`. Returns rows deleted."""
        cutoff = (datetime.now(UTC) - timedelta(days=days)).isoformat(timespec="seconds")
        with self._lock:
            rows = self._db.execute(
                "SELECT snapshot FROM incidents WHERE timestamp < ?", (cutoff,)
            ).fetchall()
            self._db.execute("DELETE FROM incidents WHERE timestamp < ?", (cutoff,))
            self._db.commit()
        for row in rows:
            path = self.snapshot_path(row["snapshot"])
            if path is not None:
                path.unlink(missing_ok=True)
        if rows:
            log.info("Purged %d incidents older than %d days", len(rows), days)
        return len(rows)

    def clear_all(self, reason: str = "") -> dict:
        """Empty the incident log. The rows are archived as CSV next to the database first,
        snapshot files are deleted, and the clearance itself is recorded."""
        now = datetime.now(UTC)
        archive = None
        with self._lock:
            count = int(self._db.execute("SELECT COUNT(*) FROM incidents").fetchone()[0])
            if count:
                folder = self.db_path.parent / "cleared"
                folder.mkdir(parents=True, exist_ok=True)
                archive = f"incidents-{now:%Y%m%d-%H%M%S}.csv"
                (folder / archive).write_text(self._csv_locked(), encoding="utf-8", newline="")
            snapshots = [r["snapshot"] for r in self._db.execute("SELECT snapshot FROM incidents")]
            self._db.execute("DELETE FROM incidents")
            record = {"timestamp": now.isoformat(timespec="seconds"), "cleared": count, "reason": reason}
            self._db.execute(
                "INSERT INTO clearances (timestamp, cleared, reason, archive) VALUES (?,?,?,?)",
                (record["timestamp"], count, reason, archive),
            )
            self._db.commit()
        for name in snapshots:
            path = self.snapshot_path(name)
            if path is not None:
                path.unlink(missing_ok=True)
        log.info("Incident log cleared: %d incidents archived to %s", count, archive)
        return {**record, "archive": archive}

    def clearances(self, limit: int = 20) -> list[dict]:
        """Past clearances, newest first."""
        with self._lock:
            rows = self._db.execute(
                "SELECT timestamp, cleared, reason, archive FROM clearances ORDER BY id DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------ reads

    def get(self, incident_id: int) -> dict | None:
        with self._lock:
            row = self._db.execute("SELECT * FROM incidents WHERE id = ?", (incident_id,)).fetchone()
        return _row_to_dict(row) if row else None

    def list(
        self,
        *,
        limit: int = 100,
        offset: int = 0,
        level: str | None = None,
        sector: str | None = None,
        since: str | None = None,
    ) -> list[dict]:
        """Newest first."""
        where, params = self._filters(level, sector, since)
        # WHERE is built from fixed column names only; all values are bound parameters
        sql = f"SELECT * FROM incidents{where} ORDER BY id DESC LIMIT ? OFFSET ?"  # noqa: S608
        with self._lock:
            rows = self._db.execute(sql, (*params, int(limit), int(offset))).fetchall()
        return [_row_to_dict(r) for r in rows]

    def count(self, *, level: str | None = None, sector: str | None = None) -> int:
        where, params = self._filters(level, sector, None)
        with self._lock:
            sql = f"SELECT COUNT(*) FROM incidents{where}"  # noqa: S608 (fixed clauses, bound values)
            return int(self._db.execute(sql, params).fetchone()[0])

    def summary(self) -> dict:
        with self._lock:
            total = self._db.execute("SELECT COUNT(*) FROM incidents").fetchone()[0]
            levels = self._db.execute(
                "SELECT triage_level, COUNT(*) FROM incidents GROUP BY triage_level"
            ).fetchall()
            sectors = self._db.execute("SELECT COUNT(DISTINCT sector) FROM incidents").fetchone()[0]
            by_sector = self._db.execute(
                "SELECT sector, COUNT(*) AS n FROM incidents "
                "GROUP BY sector ORDER BY n DESC, sector LIMIT 100"
            ).fetchall()
            tracked = self._db.execute(
                "SELECT COUNT(*) FROM (SELECT DISTINCT source, sector, tracker_id FROM incidents "
                "WHERE tracker_id IS NOT NULL)"
            ).fetchone()[0]
        by_level = {"CRITICAL": 0, "WARNING": 0, "AMBULATORY": 0}
        by_level.update({level: n for level, n in levels})
        return {
            "total": total,
            "by_level": by_level,
            "sectors": sectors,
            "by_sector": {sector: n for sector, n in by_sector},
            "tracked_people": tracked,
        }

    def to_csv(self) -> str:
        with self._lock:
            return self._csv_locked()

    def _csv_locked(self) -> str:
        """CSV of all incidents. Caller holds the lock."""
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        rows = self._db.execute("SELECT * FROM incidents ORDER BY id").fetchall()
        for row in rows:
            data = _row_to_dict(row)
            data["box"] = " ".join(str(v) for v in data["box"])
            writer.writerow({k: data.get(k) for k in CSV_COLUMNS})
        return buffer.getvalue()

    def snapshot_path(self, name: str | None) -> Path | None:
        """Resolve a stored snapshot name inside snapshots_dir (never outside it)."""
        if not name:
            return None
        base = self.snapshots_dir.resolve()
        path = (base / name).resolve()
        if base not in path.parents:
            return None
        return path

    @staticmethod
    def _filters(level, sector, since) -> tuple[str, tuple]:
        clauses, params = [], []
        if level:
            clauses.append("triage_level = ?")
            params.append(level)
        if sector:
            clauses.append("sector = ?")
            params.append(sector)
        if since:
            clauses.append("timestamp >= ?")
            params.append(since)
        return (" WHERE " + " AND ".join(clauses) if clauses else ""), tuple(params)
