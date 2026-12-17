"""Storage for users, listings, favourites and interest signals.

SQLite file by default (config.DB_PATH). With DATABASE_URL (PostgreSQL, e.g. Neon) the same tables live
there instead, so accounts and listings survive restarts on hosts whose disk is temporary (Render's free
plan). Every function also takes an explicit `path`: a SQLite file or a postgres:// address.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from . import auth, config
from .features import INPUT_KEYS

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY,
    username TEXT UNIQUE NOT NULL COLLATE NOCASE,
    email TEXT,
    password_hash TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS listings (
    id INTEGER PRIMARY KEY,
    user_id INTEGER REFERENCES users(id) ON DELETE CASCADE,
    is_demo INTEGER NOT NULL DEFAULT 0,
    source_pid TEXT,
    title TEXT,
    description TEXT,
    price REAL NOT NULL,
    features TEXT NOT NULL,
    lat REAL,
    lon REAL,
    contact TEXT,
    image BLOB,
    image_mime TEXT,
    created_at TEXT NOT NULL,
    expires_at TEXT
);
CREATE TABLE IF NOT EXISTS favorites (
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    listing_id INTEGER NOT NULL REFERENCES listings(id) ON DELETE CASCADE,
    created_at TEXT NOT NULL,
    PRIMARY KEY (user_id, listing_id)
);
CREATE TABLE IF NOT EXISTS interests (
    listing_id INTEGER NOT NULL REFERENCES listings(id) ON DELETE CASCADE,
    viewer TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (listing_id, viewer)
);
CREATE INDEX IF NOT EXISTS idx_listings_user ON listings(user_id);
"""

# The same tables in PostgreSQL: identity ids, BYTEA images, double precision, and a case-insensitive
# unique username (what COLLATE NOCASE gives SQLite).
PG_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id BIGSERIAL PRIMARY KEY,
    username TEXT NOT NULL,
    email TEXT,
    password_hash TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS users_username_ci ON users (lower(username));
CREATE TABLE IF NOT EXISTS listings (
    id BIGSERIAL PRIMARY KEY,
    user_id BIGINT REFERENCES users(id) ON DELETE CASCADE,
    is_demo INTEGER NOT NULL DEFAULT 0,
    source_pid TEXT,
    title TEXT,
    description TEXT,
    price DOUBLE PRECISION NOT NULL,
    features TEXT NOT NULL,
    lat DOUBLE PRECISION,
    lon DOUBLE PRECISION,
    contact TEXT,
    image BYTEA,
    image_mime TEXT,
    created_at TEXT NOT NULL,
    expires_at TEXT
);
CREATE TABLE IF NOT EXISTS favorites (
    user_id BIGINT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    listing_id BIGINT NOT NULL REFERENCES listings(id) ON DELETE CASCADE,
    created_at TEXT NOT NULL,
    PRIMARY KEY (user_id, listing_id)
);
CREATE TABLE IF NOT EXISTS interests (
    listing_id BIGINT NOT NULL REFERENCES listings(id) ON DELETE CASCADE,
    viewer TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (listing_id, viewer)
);
CREATE INDEX IF NOT EXISTS idx_listings_user ON listings(user_id);
"""

_PG_PREFIXES = ("postgres://", "postgresql://")


def target(path: Path | str | None = None) -> str:
    """Where the data lives: the given path, else DATABASE_URL (PostgreSQL), else the SQLite file."""
    if path is not None:
        return str(path)
    url = os.environ.get("DATABASE_URL", "").strip()
    return url if url.startswith(_PG_PREFIXES) else str(config.DB_PATH)


def is_postgres(path: Path | str | None = None) -> bool:
    return target(path).startswith(_PG_PREFIXES)


class _PgConn:
    """The few sqlite3 connection methods this module uses, on top of psycopg (qmark → %s)."""

    def __init__(self, conn):
        self._conn = conn

    def execute(self, sql: str, params=()):
        return self._conn.execute(sql.replace("?", "%s"), tuple(params))

    def executescript(self, script: str) -> None:
        for statement in (part.strip() for part in script.split(";")):
            if statement:
                self._conn.execute(statement)


# One PostgreSQL connection per process, reused under a lock: opening one (TLS, auth) costs more than the
# queries, and Streamlit sessions run in threads. A connection idle for a while is checked first, since
# Neon closes them when its compute sleeps.
_pg_lock = threading.Lock()
_pg_conn = None
_pg_url = ""
_pg_used = 0.0
_PG_IDLE_CHECK = 60


def _pg_connection(url: str):
    global _pg_conn, _pg_url, _pg_used
    import psycopg
    from psycopg.rows import dict_row

    conn = _pg_conn
    fresh = conn is not None and _pg_url == url and not conn.closed and not conn.broken
    if fresh and time.monotonic() - _pg_used > _PG_IDLE_CHECK:
        try:
            conn.execute("SELECT 1")
            conn.commit()
        except Exception:
            fresh = False
    if not fresh:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
        _pg_conn = psycopg.connect(url, row_factory=dict_row, connect_timeout=15, keepalives=1)
        _pg_url = url
    return _pg_conn


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _num(value):
    """Plain Python float (or None) for a coordinate that may come from numpy/pandas."""
    return None if value is None or value != value else float(value)


@contextmanager
def connect(path: Path | str | None = None):
    where = target(path)
    if where.startswith(_PG_PREFIXES):
        global _pg_conn, _pg_used
        with _pg_lock:
            conn = _pg_connection(where)
            try:
                yield _PgConn(conn)
                conn.commit()
            except BaseException:
                try:
                    conn.rollback()
                except Exception:  # the connection itself broke: open a new one next time
                    _pg_conn = None
                raise
            finally:
                _pg_used = time.monotonic()
        return
    file = Path(where)
    file.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(file, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def _duplicate(error: Exception) -> bool:
    if isinstance(error, sqlite3.IntegrityError):
        return True
    try:
        from psycopg import errors
    except ImportError:
        return False
    return isinstance(error, errors.UniqueViolation)


def init(path: Path | str | None = None) -> None:
    with connect(path) as conn:
        conn.executescript(PG_SCHEMA if is_postgres(path) else SCHEMA)


# ---- users ---------------------------------------------------------------
def create_user(username: str, password: str, email: str = "", path: Path | None = None) -> str | None:
    """Returns an error key, or None on success."""
    username = (username or "").strip()
    email = (email or "").strip()
    if not auth.username_ok(username):
        return "err_username"
    if not auth.password_ok(password):
        return "err_password"
    if not auth.email_ok(email):
        return "err_email"
    try:
        with connect(path) as conn:
            conn.execute(
                "INSERT INTO users (username, email, password_hash, created_at) VALUES (?, ?, ?, ?)",
                (username, email, auth.hash_password(password), _now()),
            )
    except Exception as e:
        if _duplicate(e):
            return "err_user_exists"
        raise
    return None


def authenticate(username: str, password: str, path: Path | None = None) -> dict | None:
    with connect(path) as conn:
        row = conn.execute("SELECT * FROM users WHERE lower(username) = lower(?)", ((username or "").strip(),)).fetchone()
    if row and auth.verify_password(password or "", row["password_hash"]):
        return {"id": row["id"], "username": row["username"], "email": row["email"],
                "created_at": row["created_at"]}
    return None


# ---- listings ------------------------------------------------------------
def add_listing(user_id: int | None, price: float, features: dict, *, title: str = "",
                description: str = "", lat: float | None = None, lon: float | None = None,
                contact: str = "", image: bytes | None = None, image_mime: str | None = None,
                days: int | None = 30, is_demo: bool = False, source_pid: str | None = None,
                created_at: str | None = None, path: Path | None = None) -> int:
    clean = {k: features[k] for k in INPUT_KEYS}
    expires = (datetime.now() + timedelta(days=days)).isoformat(timespec="seconds") if days else None
    with connect(path) as conn:
        row = conn.execute(
            """INSERT INTO listings (user_id, is_demo, source_pid, title, description, price, features,
                   lat, lon, contact, image, image_mime, created_at, expires_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) RETURNING id""",
            (user_id, int(is_demo), source_pid, title.strip()[:120], description.strip()[:2000],
             float(price), json.dumps(clean), _num(lat), _num(lon), contact.strip()[:80], image, image_mime,
             created_at or _now(), expires),
        ).fetchone()
        return int(row["id"])


def seed_demo_listings(market: pd.DataFrame, pids: list[str], n: int = config.DEMO_LISTINGS,
                       path: Path | None = None) -> int:
    """Publish real hold-out sales (never seen in training) as demo listings."""
    with connect(path) as conn:
        if conn.execute("SELECT COUNT(*) AS n FROM listings WHERE is_demo = 1").fetchone()["n"]:
            return 0
    pool = market[market["pid"].isin(pids)]
    pool = pool.sample(n=min(n, len(pool)), random_state=config.RANDOM_STATE)
    rng = np.random.default_rng(config.RANDOM_STATE)
    for _, row in pool.iterrows():
        created = datetime.now() - timedelta(days=int(rng.integers(0, 30)), hours=int(rng.integers(0, 24)))
        add_listing(None, round(row["sale_price"] / 500) * 500, row.to_dict(), lat=row["lat"],
                    lon=row["lon"], days=None, is_demo=True, source_pid=row["pid"],
                    created_at=created.isoformat(timespec="seconds"), path=path)
    return len(pool)


_LISTING_COLUMNS = """l.id, l.user_id, l.is_demo, l.title, l.description, l.price, l.features, l.lat, l.lon,
    l.contact, l.created_at, l.expires_at, (l.image IS NOT NULL) AS has_image,
    (SELECT COUNT(*) FROM interests i WHERE i.listing_id = l.id) AS interest_count,
    (SELECT COUNT(*) FROM favorites f WHERE f.listing_id = l.id) AS favorite_count,
    u.username AS seller"""


def _frame(rows) -> pd.DataFrame:
    df = pd.DataFrame([dict(r) for r in rows])
    if df.empty:
        return df
    feats = pd.DataFrame([json.loads(f) for f in df.pop("features")])
    return pd.concat([df.reset_index(drop=True), feats], axis=1)


def active_listings(path: Path | None = None) -> pd.DataFrame:
    with connect(path) as conn:
        rows = conn.execute(
            f"""SELECT {_LISTING_COLUMNS} FROM listings l LEFT JOIN users u ON u.id = l.user_id
                WHERE l.expires_at IS NULL OR l.expires_at > ? ORDER BY l.created_at DESC""",
            (_now(),),
        ).fetchall()
    return _frame(rows)


def user_listings(user_id: int, path: Path | None = None) -> pd.DataFrame:
    with connect(path) as conn:
        rows = conn.execute(
            f"""SELECT {_LISTING_COLUMNS} FROM listings l LEFT JOIN users u ON u.id = l.user_id
                WHERE l.user_id = ? ORDER BY l.created_at DESC""",
            (user_id,),
        ).fetchall()
    return _frame(rows)


def listing_image(listing_id: int, path: Path | None = None) -> tuple[bytes, str] | None:
    with connect(path) as conn:
        row = conn.execute("SELECT image, image_mime FROM listings WHERE id = ?", (listing_id,)).fetchone()
    return (bytes(row["image"]), row["image_mime"]) if row and row["image"] else None


def delete_listing(listing_id: int, user_id: int, path: Path | None = None) -> bool:
    with connect(path) as conn:
        cur = conn.execute("DELETE FROM listings WHERE id = ? AND user_id = ?", (listing_id, user_id))
        return cur.rowcount > 0


def extend_listing(listing_id: int, user_id: int, days: int = 30, path: Path | None = None) -> bool:
    new_expiry = (datetime.now() + timedelta(days=days)).isoformat(timespec="seconds")
    with connect(path) as conn:
        cur = conn.execute("UPDATE listings SET expires_at = ? WHERE id = ? AND user_id = ?",
                           (new_expiry, listing_id, user_id))
        return cur.rowcount > 0


# ---- favourites & interest ----------------------------------------------
def toggle_favorite(user_id: int, listing_id: int, path: Path | None = None) -> bool:
    """Returns True if the listing is now a favourite."""
    with connect(path) as conn:
        cur = conn.execute("DELETE FROM favorites WHERE user_id = ? AND listing_id = ?",
                           (user_id, listing_id))
        if cur.rowcount:
            return False
        conn.execute("INSERT INTO favorites (user_id, listing_id, created_at) VALUES (?, ?, ?)",
                     (user_id, listing_id, _now()))
        return True


def favorite_ids(user_id: int, path: Path | None = None) -> set[int]:
    with connect(path) as conn:
        rows = conn.execute("SELECT listing_id FROM favorites WHERE user_id = ?", (user_id,)).fetchall()
    return {int(r["listing_id"]) for r in rows}


def add_interest(listing_id: int, viewer: str, path: Path | None = None) -> bool:
    """Returns True if this viewer's interest is new."""
    with connect(path) as conn:
        cur = conn.execute(
            "INSERT INTO interests (listing_id, viewer, created_at) VALUES (?, ?, ?) ON CONFLICT DO NOTHING",
            (listing_id, viewer, _now()),
        )
        return cur.rowcount > 0
