"""The research ledger: a SQLite database plus a signed, hash-chained event log.

Several processes write to the same lab at once: the MCP server started by
Claude Code, another started by Codex, and the detached experiment workers.
SQLite in WAL mode with ``BEGIN IMMEDIATE`` transactions serializes writers
safely, and every connection is short-lived so no process holds locks.

Every state change also appends an event whose hash covers the previous event's
hash, and whose HMAC uses the lab key. ``verify`` replays the chain, so deleted,
reordered, or edited history is detected.
"""

from __future__ import annotations

import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from hypotrek.lab.security import LabKeys
from hypotrek.lab.util import canonical_json, dumps, loads, now_iso, sha256_text

SCHEMA_VERSION = 3

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);

CREATE TABLE IF NOT EXISTS events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    actor TEXT NOT NULL,
    kind TEXT NOT NULL,
    entity_id TEXT,
    payload TEXT NOT NULL,
    prev_hash TEXT NOT NULL,
    hash TEXT NOT NULL,
    signature TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS datasets (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    created TEXT NOT NULL,
    actor TEXT NOT NULL,
    source TEXT NOT NULL,
    target TEXT NOT NULL,
    task TEXT NOT NULL,
    classes TEXT,
    id_columns TEXT NOT NULL,
    group_column TEXT,
    time_column TEXT,
    columns TEXT NOT NULL,
    n_dev INTEGER NOT NULL,
    n_holdout INTEGER NOT NULL,
    split TEXT NOT NULL,
    dev_hash TEXT NOT NULL,
    holdout_hash TEXT NOT NULL,
    splits_hash TEXT NOT NULL,
    warnings TEXT NOT NULL,
    description TEXT,
    profile TEXT,
    lineage TEXT,
    exposures TEXT
);

CREATE TABLE IF NOT EXISTS studies (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    objective TEXT NOT NULL,
    dataset_id TEXT NOT NULL REFERENCES datasets(id),
    metric TEXT NOT NULL,
    budget TEXT NOT NULL,
    status TEXT NOT NULL,
    created TEXT NOT NULL,
    actor TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS hypotheses (
    id TEXT PRIMARY KEY,
    study_id TEXT NOT NULL REFERENCES studies(id),
    statement TEXT NOT NULL,
    rationale TEXT,
    prediction TEXT NOT NULL,
    parent_id TEXT,
    status TEXT NOT NULL,
    verdict TEXT,
    created TEXT NOT NULL,
    updated TEXT NOT NULL,
    actor TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    study_id TEXT NOT NULL REFERENCES studies(id),
    hypothesis_id TEXT,
    name TEXT NOT NULL,
    role TEXT NOT NULL,
    spec TEXT NOT NULL,
    fingerprint TEXT NOT NULL,
    status TEXT NOT NULL,
    created TEXT NOT NULL,
    started TEXT,
    finished TEXT,
    heartbeat REAL,
    actor TEXT NOT NULL,
    metrics TEXT,
    fold_scores TEXT,
    extras TEXT,
    error TEXT,
    compute_seconds REAL,
    provenance TEXT,
    signature TEXT,
    replicate_of TEXT,
    cancel_requested INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS runs_study ON runs(study_id);
CREATE INDEX IF NOT EXISTS runs_fp ON runs(study_id, fingerprint);

CREATE TABLE IF NOT EXISTS holdout_evals (
    id TEXT PRIMARY KEY,
    study_id TEXT NOT NULL REFERENCES studies(id),
    run_id TEXT NOT NULL REFERENCES runs(id),
    justification TEXT NOT NULL,
    status TEXT NOT NULL,
    created TEXT NOT NULL,
    finished TEXT,
    heartbeat REAL,
    actor TEXT NOT NULL,
    metrics TEXT,
    error TEXT,
    compute_seconds REAL,
    signature TEXT,
    notes TEXT
);

CREATE TABLE IF NOT EXISTS models (
    id TEXT PRIMARY KEY,
    study_id TEXT NOT NULL REFERENCES studies(id),
    run_id TEXT NOT NULL REFERENCES runs(id),
    include_holdout INTEGER NOT NULL,
    status TEXT NOT NULL,
    created TEXT NOT NULL,
    finished TEXT,
    heartbeat REAL,
    actor TEXT NOT NULL,
    error TEXT,
    compute_seconds REAL,
    manifest TEXT,
    signature TEXT
);

CREATE TABLE IF NOT EXISTS findings (
    id TEXT PRIMARY KEY,
    study_id TEXT NOT NULL REFERENCES studies(id),
    statement TEXT NOT NULL,
    evidence TEXT NOT NULL,
    confidence TEXT NOT NULL,
    tags TEXT NOT NULL,
    created TEXT NOT NULL,
    actor TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS notes (
    id TEXT PRIMARY KEY,
    study_id TEXT NOT NULL REFERENCES studies(id),
    kind TEXT NOT NULL,
    text TEXT NOT NULL,
    created TEXT NOT NULL,
    actor TEXT NOT NULL
);

-- Schema version 3: collaboration, governance and idempotency.

-- Registered agent identities. A token is shown once at creation; only its keyed hash is kept.
CREATE TABLE IF NOT EXISTS agents (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    token_hash TEXT NOT NULL UNIQUE,
    capabilities TEXT NOT NULL,
    provider TEXT,
    description TEXT,
    created TEXT NOT NULL,
    created_by TEXT NOT NULL,
    revoked INTEGER NOT NULL DEFAULT 0
);

-- Results of mutating calls that carried an idempotency key, per actor.
CREATE TABLE IF NOT EXISTS idempotency (
    actor TEXT NOT NULL,
    key TEXT NOT NULL,
    operation TEXT NOT NULL,
    request_hash TEXT NOT NULL,
    entity_id TEXT,
    created TEXT NOT NULL,
    PRIMARY KEY (actor, key)
);

-- Independent reviews of hypotheses, findings, runs and final candidates.
CREATE TABLE IF NOT EXISTS reviews (
    id TEXT PRIMARY KEY,
    study_id TEXT NOT NULL REFERENCES studies(id),
    target_type TEXT NOT NULL,
    target_id TEXT NOT NULL,
    decision TEXT NOT NULL,
    comments TEXT NOT NULL,
    concerns TEXT,
    created TEXT NOT NULL,
    actor TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS reviews_target ON reviews(target_type, target_id);

-- Final candidates frozen for confirmatory holdout evaluation.
CREATE TABLE IF NOT EXISTS freezes (
    id TEXT PRIMARY KEY,
    study_id TEXT NOT NULL REFERENCES studies(id),
    run_id TEXT NOT NULL REFERENCES runs(id),
    justification TEXT NOT NULL,
    status TEXT NOT NULL,
    created TEXT NOT NULL,
    actor TEXT NOT NULL
);

-- Research tasks on the coordination board (also the record of delegated A2A tasks).
CREATE TABLE IF NOT EXISTS tasks (
    id TEXT PRIMARY KEY,
    study_id TEXT NOT NULL REFERENCES studies(id),
    kind TEXT NOT NULL,
    title TEXT NOT NULL,
    brief TEXT NOT NULL,
    assigned_to TEXT,
    status TEXT NOT NULL,
    depends_on TEXT,
    result TEXT,
    error TEXT,
    external_id TEXT,
    usage TEXT,
    created TEXT NOT NULL,
    updated TEXT NOT NULL,
    actor TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS tasks_study ON tasks(study_id);
"""

GENESIS = "0" * 64


def _statements(script: str) -> list[str]:
    """Split the schema into statements (no statement contains a semicolon inside it)."""
    lines = [ln for ln in script.splitlines() if not ln.strip().startswith("--")]
    return [s.strip() for s in "\n".join(lines).split(";") if s.strip()]


# Columns stored as JSON text; decoded automatically on read.
JSON_COLUMNS = {
    "classes",
    "id_columns",
    "columns",
    "split",
    "warnings",
    "profile",
    "budget",
    "prediction",
    "verdict",
    "spec",
    "metrics",
    "fold_scores",
    "extras",
    "provenance",
    "evidence",
    "tags",
    "payload",
    "exposures",
    "notes",
    "manifest",
    "capabilities",
    "governance",
    "binding",
    "concerns",
    "brief",
    "depends_on",
    "result",
    "usage",
}


def _decode(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
        return None
    out = dict(row)
    for k in JSON_COLUMNS & out.keys():
        if isinstance(out[k], str):
            out[k] = loads(out[k])
    return out


# Columns added after schema version 1. Labs created by older versions gain them on open.
_ADDED_COLUMNS = {
    "datasets": {"lineage": "TEXT", "exposures": "TEXT"},
    "holdout_evals": {
        "notes": "TEXT",
        "reserved_seconds": "REAL",
        "independent": "INTEGER",
        "freeze_id": "TEXT",
    },
    # Version 3
    "runs": {"reserved_seconds": "REAL", "evidence_class": "TEXT"},
    "models": {"reserved_seconds": "REAL"},
    "studies": {"governance": "TEXT"},
    "hypotheses": {"kind": "TEXT", "binding": "TEXT", "review_status": "TEXT"},
    "findings": {"status": "TEXT"},
}


def _migrate(con: sqlite3.Connection) -> None:
    row = con.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()
    before = int(row[0]) if row else None
    for table, cols in _ADDED_COLUMNS.items():
        have = {r[1] for r in con.execute(f"PRAGMA table_info({table})")}
        for col, decl in cols.items():
            if col not in have:
                con.execute(f"ALTER TABLE {table} ADD COLUMN {col} {decl}")
    con.execute(
        "INSERT INTO meta(key, value) VALUES ('schema_version', ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (str(SCHEMA_VERSION),),
    )
    if before is None or before < 3:
        # Runs queued before version 3 did not record a compute reservation; reserve their timeout.
        con.execute(
            "UPDATE runs SET reserved_seconds = CAST(json_extract(spec, '$.timeout_seconds') AS REAL) "
            "WHERE reserved_seconds IS NULL"
        )
        con.execute("UPDATE hypotheses SET kind = 'exploratory' WHERE kind IS NULL")
        con.execute("UPDATE findings SET status = 'recorded' WHERE status IS NULL")


class Ledger:
    def __init__(self, db_path: Path, keys: LabKeys):
        self.db_path = db_path
        self.keys = keys

    # -- connections -----------------------------------------------------
    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.db_path, timeout=30.0, isolation_level=None)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA busy_timeout = 30000")
        con.execute("PRAGMA foreign_keys = ON")
        return con

    def initialize(self) -> None:
        con = self._connect()
        try:
            con.execute("PRAGMA journal_mode = WAL")
            con.execute("BEGIN IMMEDIATE")
            try:
                for stmt in _statements(SCHEMA):
                    con.execute(stmt)
                _migrate(con)
                con.execute("COMMIT")
            except BaseException:
                con.execute("ROLLBACK")
                raise
        finally:
            con.close()

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        """A write transaction. Retries the initial lock acquisition."""
        con = self._connect()
        try:
            for attempt in range(50):
                try:
                    con.execute("BEGIN IMMEDIATE")
                    break
                except sqlite3.OperationalError as e:  # pragma: no cover - contention
                    if "locked" not in str(e) or attempt == 49:
                        raise
                    time.sleep(0.1)
            try:
                yield con
                con.execute("COMMIT")
            except BaseException:
                con.execute("ROLLBACK")
                raise
        finally:
            con.close()

    @contextmanager
    def read(self) -> Iterator[sqlite3.Connection]:
        con = self._connect()
        try:
            yield con
        finally:
            con.close()

    # -- events ----------------------------------------------------------
    def append_event(
        self, con: sqlite3.Connection, actor: str, kind: str, entity_id: str | None, payload: dict[str, Any]
    ) -> None:
        """Append a chained, signed event. Must be called inside ``tx()``."""
        row = con.execute("SELECT hash FROM events ORDER BY seq DESC LIMIT 1").fetchone()
        prev = row["hash"] if row else GENESIS
        ts = now_iso()
        body = canonical_json(
            {"ts": ts, "actor": actor, "kind": kind, "entity_id": entity_id, "payload": payload, "prev": prev}
        )
        h = sha256_text(body)
        con.execute(
            "INSERT INTO events(ts, actor, kind, entity_id, payload, prev_hash, hash, signature) "
            "VALUES (?,?,?,?,?,?,?,?)",
            (ts, actor, kind, entity_id, canonical_json(payload), prev, h, self.keys.sign(h)),
        )

    # -- generic helpers --------------------------------------------------
    def insert(self, con: sqlite3.Connection, table: str, values: dict[str, Any]) -> None:
        cols = list(values)
        encoded = [dumps(v) if k in JSON_COLUMNS and v is not None else v for k, v in values.items()]
        con.execute(
            f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({', '.join('?' for _ in cols)})", encoded
        )

    def update(self, con: sqlite3.Connection, table: str, entity_id: str, values: dict[str, Any]) -> None:
        sets = ", ".join(f"{k} = ?" for k in values)
        encoded = [dumps(v) if k in JSON_COLUMNS and v is not None else v for k, v in values.items()]
        con.execute(f"UPDATE {table} SET {sets} WHERE id = ?", [*encoded, entity_id])

    def get(self, table: str, entity_id: str) -> dict[str, Any] | None:
        with self.read() as con:
            return _decode(con.execute(f"SELECT * FROM {table} WHERE id = ?", (entity_id,)).fetchone())

    def query(self, sql: str, params: tuple | list = ()) -> list[dict[str, Any]]:
        with self.read() as con:
            return [_decode(r) for r in con.execute(sql, params).fetchall()]  # type: ignore[misc]

    def scalar(self, sql: str, params: tuple | list = ()) -> Any:
        with self.read() as con:
            row = con.execute(sql, params).fetchone()
            return None if row is None else row[0]

    # -- verification -----------------------------------------------------
    def verify(self) -> dict[str, Any]:
        problems: list[str] = []
        prev = GENESIS
        n = 0
        with self.read() as con:
            for row in con.execute("SELECT * FROM events ORDER BY seq"):
                n += 1
                if row["prev_hash"] != prev:
                    problems.append(f"event {row['seq']}: chain broken (previous event missing or altered)")
                body = canonical_json(
                    {
                        "ts": row["ts"],
                        "actor": row["actor"],
                        "kind": row["kind"],
                        "entity_id": row["entity_id"],
                        "payload": loads(row["payload"]),
                        "prev": row["prev_hash"],
                    }
                )
                h = sha256_text(body)
                if h != row["hash"]:
                    problems.append(f"event {row['seq']}: content does not match its hash")
                if not self.keys.verify(row["hash"], row["signature"]):
                    problems.append(f"event {row['seq']}: invalid signature")
                prev = row["hash"]
        return {"events_checked": n, "problems": problems}
