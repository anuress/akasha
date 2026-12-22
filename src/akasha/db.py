"""SQLite access. The database is a derived index — never the only home of data."""
from __future__ import annotations

import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

SCHEMA_VERSION = 1


class SchemaMismatch(RuntimeError):
    """The database was built by a different schema version."""

# How chunks_fts splits text into terms, for whoever has to split other text the same way.
FTS_TOKENIZER = "porter unicode61 remove_diacritics 2"

# Dense vectors live in a vec0 virtual table that vectors.py creates on demand, because it
# needs the optional sqlite-vec extension.
SCHEMA = f"""
CREATE TABLE IF NOT EXISTS features (
  id TEXT PRIMARY KEY, slug TEXT NOT NULL UNIQUE, title TEXT, repo TEXT,
  status TEXT NOT NULL DEFAULT 'active',
  created_at TEXT NOT NULL, updated_at TEXT NOT NULL, deleted_at TEXT
);

CREATE TABLE IF NOT EXISTS documents (
  id TEXT PRIMARY KEY, source TEXT NOT NULL, path TEXT NOT NULL UNIQUE,
  title TEXT, repo TEXT, feature_id TEXT, kind TEXT,
  status TEXT NOT NULL DEFAULT 'active', supersedes TEXT,
  -- mtime and size together say a file is unchanged, so the indexer can skip it without
  -- reading it.
  mtime REAL, size INTEGER, indexed_at TEXT,
  last_accessed TEXT, access_count INTEGER NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL, updated_at TEXT NOT NULL, deleted_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_documents_feature ON documents(feature_id);
CREATE INDEX IF NOT EXISTS idx_documents_source ON documents(source);

CREATE TABLE IF NOT EXISTS chunks (
  id TEXT PRIMARY KEY, document_id TEXT NOT NULL, title TEXT, heading TEXT,
  body TEXT NOT NULL, ord INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_document ON chunks(document_id);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
  title, heading, body, id UNINDEXED, content='chunks', content_rowid='rowid',
  tokenize='{FTS_TOKENIZER}'
);

CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
  INSERT INTO chunks_fts(rowid, title, heading, body, id)
  VALUES (new.rowid, new.title, new.heading, new.body, new.id);
END;
CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
  INSERT INTO chunks_fts(chunks_fts, rowid, title, heading, body, id)
  VALUES ('delete', old.rowid, old.title, old.heading, old.body, old.id);
END;
CREATE TRIGGER IF NOT EXISTS chunks_au AFTER UPDATE ON chunks BEGIN
  INSERT INTO chunks_fts(chunks_fts, rowid, title, heading, body, id)
  VALUES ('delete', old.rowid, old.title, old.heading, old.body, old.id);
  INSERT INTO chunks_fts(rowid, title, heading, body, id)
  VALUES (new.rowid, new.title, new.heading, new.body, new.id);
END;

CREATE TABLE IF NOT EXISTS links (
  id TEXT PRIMARY KEY, from_document_id TEXT NOT NULL,
  to_document_id TEXT, to_ref TEXT, kind TEXT NOT NULL,
  created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_links_from ON links(from_document_id);
CREATE INDEX IF NOT EXISTS idx_links_to ON links(to_document_id);

CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);

CREATE TABLE IF NOT EXISTS events (
  id TEXT PRIMARY KEY, ts TEXT NOT NULL, kind TEXT NOT NULL, payload TEXT
);
CREATE INDEX IF NOT EXISTS idx_events_ts ON events(ts);
"""


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


@contextmanager
def transaction(conn: sqlite3.Connection):
    """Everything inside lands or nothing does, and no other process writes meanwhile.
    Connections autocommit, so without this each statement stands alone. Inside another
    transaction it joins that one."""
    if conn.in_transaction:
        yield
        return
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield
    except BaseException:
        conn.rollback()
        raise
    conn.commit()


@contextmanager
def brief_wait(conn: sqlite3.Connection, ms: int = 250):
    """For what a read logs about itself: a busy writer may cost the log entry, not hold up
    the answer for as long as a write is allowed to wait."""
    before = conn.execute("PRAGMA busy_timeout").fetchone()[0]
    conn.execute(f"PRAGMA busy_timeout={min(before, ms)}")
    try:
        yield
    finally:
        conn.execute(f"PRAGMA busy_timeout={before}")


def connect(db_path: Path, busy_timeout_ms: int = 5000) -> sqlite3.Connection:
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    # Several agent processes write concurrently; without this, a contended write
    # raises "database is locked" instead of waiting its turn.
    conn.execute(f"PRAGMA busy_timeout={int(busy_timeout_ms)}")
    # Read through a map of the file rather than by copying pages: a connection lasts one
    # call and starts with an empty cache, and a vector search reads most of the file. The
    # size is a ceiling, not an allocation; anything past it is read the ordinary way.
    conn.execute(f"PRAGMA mmap_size={1024 ** 3}")
    conn.execute("PRAGMA foreign_keys=ON")
    # Only a new database is written to here: every search opens one, and must not need the
    # write lock for it.
    known = conn.execute("SELECT 1 FROM sqlite_master WHERE name='meta'").fetchone()
    row = known and conn.execute(
        "SELECT value FROM meta WHERE key='schema_version'").fetchone()
    if row is None:
        conn.executescript(SCHEMA)
        conn.execute("INSERT INTO meta (key, value) VALUES ('schema_version', ?)"
                     " ON CONFLICT(key) DO NOTHING", (str(SCHEMA_VERSION),))
    elif row["value"] != str(SCHEMA_VERSION):
        conn.close()
        raise SchemaMismatch(
            f"{db_path} has schema version {row['value']}, expected {SCHEMA_VERSION}. "
            "The db is derived from markdown: delete it and run `akasha index`.")
    return conn
