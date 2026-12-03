"""The pantry's memory: one SQLite table of events.

Nothing stores "current stock" directly. Stock is always worked out from events:
  purchase  - something came in (from a receipt), owned by the buyer or 'shared'
  use       - someone said they used something (optional, only for unusual amounts)
  count     - a photo (or a person) saw how much of an item is actually there
This keeps the full history, which the estimator learns habits from.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS people (name TEXT PRIMARY KEY);
CREATE TABLE IF NOT EXISTS events (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    day     TEXT NOT NULL,                 -- ISO date
    kind    TEXT NOT NULL CHECK (kind IN ('purchase', 'use', 'count')),
    item    TEXT NOT NULL,                 -- normalised name, e.g. 'onion'
    owner   TEXT NOT NULL,                 -- whose stock: a person or 'shared'
    person  TEXT,                          -- who bought / used / counted
    amount  REAL NOT NULL,                 -- in the item's canonical unit
    source  TEXT,                          -- 'receipt', 'photo', 'chat', 'simulation'
    note    TEXT
);
CREATE INDEX IF NOT EXISTS idx_events_item ON events (item, owner, day);
"""


@dataclass
class Event:
    day: date
    kind: str
    item: str
    owner: str
    amount: float
    person: str | None = None
    source: str | None = None
    note: str | None = None


class PantryDB:
    def __init__(self, path: str | Path = "data/pantry.db"):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)

    @contextmanager
    def _tx(self):
        try:
            yield self.conn
            self.conn.commit()
        except Exception:
            self.conn.rollback()
            raise

    def reset(self) -> None:
        with self._tx() as c:
            c.execute("DELETE FROM events")
            c.execute("DELETE FROM people")

    def add_people(self, names: list[str]) -> None:
        with self._tx() as c:
            c.executemany("INSERT OR IGNORE INTO people (name) VALUES (?)", [(n,) for n in names])

    def people(self) -> list[str]:
        return [r["name"] for r in self.conn.execute("SELECT name FROM people ORDER BY rowid")]

    def add(self, ev: Event) -> None:
        self.add_many([ev])

    def add_many(self, events: list[Event]) -> None:
        rows = [(e.day.isoformat(), e.kind, e.item, e.owner, e.person, float(e.amount), e.source, e.note)
                for e in events]
        with self._tx() as c:
            c.executemany(
                "INSERT INTO events (day, kind, item, owner, person, amount, source, note)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?)", rows)

    def events(self, item: str | None = None, owner: str | None = None,
               until: date | None = None) -> list[Event]:
        sql, args = "SELECT * FROM events WHERE 1=1", []
        if item:
            sql += " AND item = ?"
            args.append(item)
        if owner:
            sql += " AND owner = ?"
            args.append(owner)
        if until:
            sql += " AND day <= ?"
            args.append(until.isoformat())
        sql += " ORDER BY day, id"
        return [Event(date.fromisoformat(r["day"]), r["kind"], r["item"], r["owner"], r["amount"],
                      r["person"], r["source"], r["note"])
                for r in self.conn.execute(sql, args)]

    def stocks(self) -> list[tuple[str, str]]:
        """Every (item, owner) pair the pantry has ever seen."""
        return [(r["item"], r["owner"]) for r in
                self.conn.execute("SELECT DISTINCT item, owner FROM events ORDER BY item, owner")]

    def last_day(self) -> date | None:
        r = self.conn.execute("SELECT MAX(day) AS d FROM events").fetchone()
        return date.fromisoformat(r["d"]) if r and r["d"] else None
