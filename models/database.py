"""
models/database.py
==================
PURPOSE:
  Lightweight SQLite3 database layer. No SQLAlchemy required — only the
  Python standard library (sqlite3) so the project runs without pip install
  complications.

DATABASE SCHEMA:
  ┌─────────────────────────────────────────────────────────────────┐
  │  users        id, username, email, password_hash, created_at   │
  │  ratings      id, user_id, movie_id, rating, review, created_at│
  │  watchlist    id, user_id, movie_id, added_at                  │
  │  view_history id, user_id, movie_id, viewed_at                 │
  └─────────────────────────────────────────────────────────────────┘

DESIGN DECISIONS:
  - row_factory=sqlite3.Row → access columns by name (like a dict).
  - WAL journal mode → allows concurrent reads (important for Flask).
  - All mutations go through helper functions for clean calling code.
  - Passwords are stored as Werkzeug PBKDF2 hashes, never plain text.
"""

import sqlite3
import os
from contextlib import contextmanager
from werkzeug.security import generate_password_hash, check_password_hash
import logging

logger = logging.getLogger(__name__)

# Absolute path to the SQLite database file
_DB_PATH: str | None = None


def init_app(app):
    """
    Called from app.py with the Flask app object.
    Sets the DB path, creates tables, and seeds demo users.
    """
    global _DB_PATH
    instance_dir = app.instance_path
    os.makedirs(instance_dir, exist_ok=True)
    _DB_PATH = os.path.join(instance_dir, "cineai.db")
    _create_tables()
    logger.info("Database initialised at %s", _DB_PATH)


def _get_db_path() -> str:
    if _DB_PATH is None:
        # Fallback for testing outside Flask context
        path = os.path.join(os.path.dirname(__file__), "..", "instance", "cineai.db")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        return os.path.abspath(path)
    return _DB_PATH


@contextmanager
def get_db():
    """
    Context manager: yields an open sqlite3.Connection.
    Auto-commits on success, rolls back on exception, always closes.

    Usage:
        with get_db() as conn:
            conn.execute("INSERT INTO …")
    """
    conn = sqlite3.connect(_get_db_path())
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


# ─────────────────────────────────────────────────────────────────────────────
# Schema — CREATE TABLE statements
# ─────────────────────────────────────────────────────────────────────────────

_DDL = """
-- Registered user accounts
CREATE TABLE IF NOT EXISTS users (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    username      TEXT UNIQUE NOT NULL COLLATE NOCASE,
    email         TEXT UNIQUE NOT NULL COLLATE NOCASE,
    password_hash TEXT NOT NULL,
    created_at    TEXT NOT NULL DEFAULT (datetime('now'))
);

-- User star ratings (0.5–5.0) + optional review text
CREATE TABLE IF NOT EXISTS ratings (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id    INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    movie_id   INTEGER NOT NULL,
    rating     REAL    NOT NULL CHECK(rating BETWEEN 0.5 AND 5.0),
    review     TEXT    NOT NULL DEFAULT '',
    created_at TEXT    NOT NULL DEFAULT (datetime('now')),
    UNIQUE(user_id, movie_id)
);

-- Movies the user wants to watch
CREATE TABLE IF NOT EXISTS watchlist (
    id       INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id  INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    movie_id INTEGER NOT NULL,
    added_at TEXT    NOT NULL DEFAULT (datetime('now')),
    UNIQUE(user_id, movie_id)
);

-- Track which movies a user has viewed (for "Recently Viewed")
CREATE TABLE IF NOT EXISTS view_history (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id   INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    movie_id  INTEGER NOT NULL,
    viewed_at TEXT    NOT NULL DEFAULT (datetime('now'))
);
"""


def _create_tables():
    with get_db() as conn:
        conn.executescript(_DDL)


# ─────────────────────────────────────────────────────────────────────────────
# User helpers
# ─────────────────────────────────────────────────────────────────────────────

def create_user(username: str, email: str, password: str) -> dict | None:
    """
    Hash the password and insert a new user.
    Returns the new user dict, or None if username/email already exists.
    """
    pw_hash = generate_password_hash(password)
    try:
        with get_db() as conn:
            cur = conn.execute(
                "INSERT INTO users (username, email, password_hash) VALUES (?,?,?)",
                (username.strip(), email.strip().lower(), pw_hash),
            )
            return {"id": cur.lastrowid, "username": username, "email": email.lower()}
    except sqlite3.IntegrityError:
        return None


def get_user_by_login(login: str) -> dict | None:
    """Find a user by username OR email (case-insensitive)."""
    with get_db() as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE username=? OR email=?",
            (login, login.lower()),
        ).fetchone()
    return dict(row) if row else None


def get_user_by_id(user_id: int) -> dict | None:
    with get_db() as conn:
        row = conn.execute("SELECT * FROM users WHERE id=?", (user_id,)).fetchone()
    return dict(row) if row else None


def verify_password(user: dict, password: str) -> bool:
    return check_password_hash(user["password_hash"], password)


# ─────────────────────────────────────────────────────────────────────────────
# Rating helpers
# ─────────────────────────────────────────────────────────────────────────────

def upsert_rating(user_id: int, movie_id: int, rating: float, review: str = "") -> None:
    """
    Insert a new rating or update the existing one (UPSERT).
    SQLite's ON CONFLICT clause handles this atomically.
    """
    with get_db() as conn:
        conn.execute(
            """
            INSERT INTO ratings (user_id, movie_id, rating, review)
            VALUES (?,?,?,?)
            ON CONFLICT(user_id, movie_id)
            DO UPDATE SET
              rating     = excluded.rating,
              review     = excluded.review,
              created_at = datetime('now')
            """,
            (user_id, movie_id, rating, review),
        )


def get_user_rating(user_id: int, movie_id: int) -> dict | None:
    with get_db() as conn:
        row = conn.execute(
            "SELECT * FROM ratings WHERE user_id=? AND movie_id=?",
            (user_id, movie_id),
        ).fetchone()
    return dict(row) if row else None


def get_user_ratings(user_id: int) -> list[dict]:
    """Return all ratings by a user, newest first."""
    with get_db() as conn:
        rows = conn.execute(
            "SELECT * FROM ratings WHERE user_id=? ORDER BY created_at DESC",
            (user_id,),
        ).fetchall()
    return [dict(r) for r in rows]


def get_movie_reviews(movie_id: int) -> list[dict]:
    """Return public reviews (non-empty) for a movie, newest first."""
    with get_db() as conn:
        rows = conn.execute(
            """
            SELECT r.rating, r.review, r.created_at, u.username
            FROM   ratings r
            JOIN   users   u ON r.user_id = u.id
            WHERE  r.movie_id=? AND r.review != ''
            ORDER  BY r.created_at DESC
            """,
            (movie_id,),
        ).fetchall()
    return [dict(r) for r in rows]


def get_all_ratings_for_ml() -> list[dict]:
    """Return all (user_id, movie_id, rating) rows for the ML engine."""
    with get_db() as conn:
        rows = conn.execute(
            "SELECT user_id, movie_id, rating FROM ratings"
        ).fetchall()
    return [dict(r) for r in rows]


def get_user_top_rated(user_id: int, n: int = 5) -> list[dict]:
    with get_db() as conn:
        rows = conn.execute(
            "SELECT movie_id, rating FROM ratings WHERE user_id=? ORDER BY rating DESC LIMIT ?",
            (user_id, n),
        ).fetchall()
    return [dict(r) for r in rows]


# ─────────────────────────────────────────────────────────────────────────────
# Watchlist helpers
# ─────────────────────────────────────────────────────────────────────────────

def add_to_watchlist(user_id: int, movie_id: int) -> bool:
    """Returns True on success, False if already in watchlist."""
    try:
        with get_db() as conn:
            conn.execute(
                "INSERT INTO watchlist (user_id, movie_id) VALUES (?,?)",
                (user_id, movie_id),
            )
        return True
    except sqlite3.IntegrityError:
        return False


def remove_from_watchlist(user_id: int, movie_id: int) -> bool:
    with get_db() as conn:
        cur = conn.execute(
            "DELETE FROM watchlist WHERE user_id=? AND movie_id=?",
            (user_id, movie_id),
        )
    return cur.rowcount > 0


def get_watchlist_ids(user_id: int) -> list[int]:
    with get_db() as conn:
        rows = conn.execute(
            "SELECT movie_id FROM watchlist WHERE user_id=? ORDER BY added_at DESC",
            (user_id,),
        ).fetchall()
    return [r["movie_id"] for r in rows]


def in_watchlist(user_id: int, movie_id: int) -> bool:
    with get_db() as conn:
        row = conn.execute(
            "SELECT 1 FROM watchlist WHERE user_id=? AND movie_id=?",
            (user_id, movie_id),
        ).fetchone()
    return row is not None


# ─────────────────────────────────────────────────────────────────────────────
# View history helpers
# ─────────────────────────────────────────────────────────────────────────────

def record_view(user_id: int, movie_id: int) -> None:
    """
    Record (or bump) a view. We delete the old row first and re-insert
    so ORDER BY viewed_at always gives the most recent visit.
    """
    with get_db() as conn:
        conn.execute(
            "DELETE FROM view_history WHERE user_id=? AND movie_id=?",
            (user_id, movie_id),
        )
        conn.execute(
            "INSERT INTO view_history (user_id, movie_id) VALUES (?,?)",
            (user_id, movie_id),
        )


def get_view_history_ids(user_id: int, limit: int = 12) -> list[int]:
    with get_db() as conn:
        rows = conn.execute(
            "SELECT movie_id FROM view_history WHERE user_id=? ORDER BY viewed_at DESC LIMIT ?",
            (user_id, limit),
        ).fetchall()
    return [r["movie_id"] for r in rows]
