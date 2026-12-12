import json
import sqlite3
import time
import uuid
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

from desk.agent import Decision, Intent
from desk.search import Team

LEASE_SECONDS = 120


class Conflict(Exception):
    """The event already exists with another payload or decision."""


@dataclass(frozen=True)
class Claim:
    item: dict
    lease: str | None


class RequestStore:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("""
                CREATE TABLE IF NOT EXISTS requests (
                    id TEXT PRIMARY KEY,
                    team TEXT NOT NULL,
                    event_id TEXT NOT NULL,
                    message TEXT NOT NULL,
                    intent TEXT NOT NULL,
                    status TEXT NOT NULL,
                    lease TEXT,
                    lease_until REAL,
                    result TEXT,
                    created_at REAL NOT NULL,
                    UNIQUE (team, event_id)
                )
            """)

    @contextmanager
    def _connect(self):
        with closing(sqlite3.connect(self.path, timeout=8)) as db:
            db.row_factory = sqlite3.Row
            with db:
                yield db

    @staticmethod
    def _view(row: sqlite3.Row) -> dict:
        result = json.loads(row["result"]) if row["result"] else {}
        return {
            "id": row["id"], "event_id": row["event_id"], "message": row["message"],
            "intent": row["intent"], **result, "status": row["status"],
        }

    def claim(self, team: Team, event_id: str, message: str, intent: Intent) -> Claim:
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            now = time.time()
            row = db.execute(
                "SELECT * FROM requests WHERE team = ? AND event_id = ?", (team, event_id)
            ).fetchone()
            lease = str(uuid.uuid4())
            if row is None:
                identifier = str(uuid.uuid4())
                db.execute(
                    """INSERT INTO requests
                       (id, team, event_id, message, intent, status, lease, lease_until, created_at)
                       VALUES (?, ?, ?, ?, ?, 'processing', ?, ?, ?)""",
                    (identifier, team, event_id, message, intent, lease, now + LEASE_SECONDS, now),
                )
            else:
                identifier = row["id"]
                if (row["message"], row["intent"]) != (message, intent):
                    raise Conflict("This event ID already has a different request.")
                expired = row["status"] == "processing" and row["lease_until"] <= now
                if row["status"] != "failed" and not expired:
                    return Claim(self._view(row), None)
                db.execute(
                    """UPDATE requests SET status = 'processing', lease = ?, lease_until = ?
                       WHERE id = ?""",
                    (lease, now + LEASE_SECONDS, identifier),
                )
            claimed = db.execute("SELECT * FROM requests WHERE id = ?", (identifier,)).fetchone()
            return Claim(self._view(claimed), lease)

    def complete(self, identifier: str, lease: str, decision: Decision) -> dict:
        with self._connect() as db:
            result = asdict(decision)
            if decision.category:
                result["ticket_id"] = f"DESK-{identifier}"
            db.execute(
                """UPDATE requests SET status = ?, result = ?, lease = NULL, lease_until = NULL
                   WHERE id = ? AND lease = ? AND status = 'processing'""",
                (decision.status, json.dumps(result), identifier, lease),
            )
            row = db.execute("SELECT * FROM requests WHERE id = ?", (identifier,)).fetchone()
            return self._view(row)

    def get(self, team: Team, identifier: str) -> dict | None:
        with self._connect() as db:
            row = db.execute(
                "SELECT * FROM requests WHERE id = ? AND team = ?", (identifier, team)
            ).fetchone()
            return self._view(row) if row else None

    def list(self, team: Team) -> list[dict]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT * FROM requests WHERE team = ? ORDER BY created_at DESC, id LIMIT 30",
                (team,),
            )
            return [self._view(row) for row in rows]

    def review(self, team: Team, identifier: str, approve: bool) -> dict | None:
        target = "approved" if approve else "declined"
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT * FROM requests WHERE id = ? AND team = ?", (identifier, team)
            ).fetchone()
            if row is None:
                return None
            if row["status"] == target:
                return self._view(row)
            if row["status"] != "awaiting_approval":
                raise Conflict("This ticket is no longer waiting for that decision.")
            result = json.loads(row["result"])
            result["answer"] = "The ticket was approved." if approve else "The ticket was declined."
            result["steps"].append("approval")
            db.execute(
                "UPDATE requests SET status = ?, result = ? WHERE id = ?",
                (target, json.dumps(result), identifier),
            )
            updated = db.execute("SELECT * FROM requests WHERE id = ?", (identifier,)).fetchone()
            return self._view(updated)
