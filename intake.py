"""SQLite intake: record a counter effect and its retry receipt together."""
from contextlib import closing
from dataclasses import dataclass
import sqlite3


class KeyConflict(ValueError):
    """A retry token already belongs to a different operation."""


@dataclass(frozen=True)
class Receipt:
    value: int


def _identifier(value):
    if type(value) is not str or not value or len(value) > 96 or "\0" in value:
        raise ValueError("invalid identifier")


def _int64(value):
    if type(value) is not int or not -(1 << 63) <= value < (1 << 63):
        raise ValueError("expected signed 64-bit integer")


class Intake:
    def __init__(self, path):
        self._path = path
        with closing(self._connect()) as db:
            db.executescript("""
                BEGIN IMMEDIATE;
                CREATE TABLE IF NOT EXISTS counters(name TEXT PRIMARY KEY, value INTEGER NOT NULL);
                CREATE TABLE IF NOT EXISTS receipts(
                    token TEXT PRIMARY KEY, counter TEXT NOT NULL,
                    delta INTEGER NOT NULL, value INTEGER NOT NULL
                );
                COMMIT;
            """)

    def _connect(self):
        return sqlite3.connect(self._path, timeout=5, isolation_level=None)

    def apply(self, token, counter, delta):
        _identifier(token)
        _identifier(counter)
        _int64(delta)
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            prior = db.execute(
                "SELECT counter, delta, value FROM receipts WHERE token = ?", (token,)
            ).fetchone()
            if prior is not None:
                if prior[:2] != (counter, delta):
                    raise KeyConflict("token already used for another request")
                return Receipt(prior[2])
            row = db.execute("SELECT value FROM counters WHERE name = ?", (counter,)).fetchone()
            value = (row[0] if row else 0) + delta
            _int64(value)
            db.execute(
                "INSERT INTO counters VALUES (?, ?) "
                "ON CONFLICT(name) DO UPDATE SET value = excluded.value",
                (counter, value),
            )
            db.execute("INSERT INTO receipts VALUES (?, ?, ?, ?)", (token, counter, delta, value))
            return Receipt(value)

    def value(self, counter):
        _identifier(counter)
        with closing(self._connect()) as db:
            row = db.execute("SELECT value FROM counters WHERE name = ?", (counter,)).fetchone()
        return row[0] if row else 0
