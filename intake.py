"""SQLite intake: record a counter effect and its retry receipt together.

Optional bounded change feed:
    store.enable_feed(capacity)
    store.subscribe("audit" | "mirror")
    store.pull(kind) / store.ack(kind, epoch, through)
    store.retained_changes()

All feed state lives in the same SQLite file and every state transition is
committed in one write transaction, so separate connections always observe a
whole operation, never half of one.
"""
from contextlib import closing
from dataclasses import dataclass
import sqlite3


class KeyConflict(ValueError):
    """A retry token already belongs to a different operation."""


class FeedFull(Exception):
    """The bounded change feed cannot retain another committed change."""


@dataclass(frozen=True)
class Receipt:
    value: int


def _identifier(value):
    if type(value) is not str or not value or len(value) > 96 or "\0" in value:
        raise ValueError("invalid identifier")


def _int64(value):
    if type(value) is not int or not -(1 << 63) <= value < (1 << 63):
        raise ValueError("expected signed 64-bit integer")


def _require_int(value, *, minimum, name):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


_SUB_COLUMNS = (
    "kind, epoch, mode, progress, base_seq, retain_floor, "
    "del_epoch, del_through"
)


class Intake:
    # Optional hook invoked inside a write transaction while the connection
    # holds the write lock. Always None in production; tests may override it
    # to create deterministic cross-connection interleaving points.
    _txn_hook = None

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

    # ------------------------------------------------------------------ utils

    def _feed_enabled(self, db):
        row = db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='feed_meta'"
        ).fetchone()
        return row is not None

    def _feed_state(self, db):
        """Return (capacity, head) or None when the feed is not enabled."""
        if not self._feed_enabled(db):
            return None
        capacity = db.execute(
            "SELECT value FROM feed_meta WHERE key = 'capacity'"
        ).fetchone()[0]
        head = db.execute(
            "SELECT value FROM feed_meta WHERE key = 'head'"
        ).fetchone()[0]
        return capacity, head

    def _get_subscription(self, db, kind):
        """Validate kind/enablement and return the subscription row."""
        if kind not in ("audit", "mirror"):
            raise ValueError("unknown subscription kind")
        if not self._feed_enabled(db):
            raise ValueError("change feed is not enabled")
        row = db.execute(
            f"SELECT {_SUB_COLUMNS} FROM subs WHERE kind = ?", (kind,)
        ).fetchone()
        if row is None:
            raise ValueError(f"subscription {kind!r} is not enabled")
        return row

    def _release_changes(self, db):
        """Delete increments no subscriber still owes.

        Each subscription stores ``retain_floor`` f: every change with
        seq > f must stay available, while seq <= f may be deleted. The
        smallest floor across subscribers decides what can go. A NULL floor
        means that subscriber currently imposes no retention obligation.
        """
        row = db.execute(
            "SELECT MIN(retain_floor) FROM subs WHERE retain_floor IS NOT NULL"
        ).fetchone()
        floor = row[0]
        if floor is None:
            db.execute("DELETE FROM changes")
        else:
            db.execute("DELETE FROM changes WHERE seq <= ?", (floor,))

    # ------------------------------------------------------------------ write

    def apply(self, token, counter, delta):
        _identifier(token)
        _identifier(counter)
        _int64(delta)
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if self._txn_hook is not None:
                self._txn_hook(db)
            prior = db.execute(
                "SELECT counter, delta, value FROM receipts WHERE token = ?",
                (token,),
            ).fetchone()
            if prior is not None:
                # Replays never consume a sequence number, even when full.
                if prior[:2] != (counter, delta):
                    raise KeyConflict("token already used for another request")
                return Receipt(prior[2])
            row = db.execute(
                "SELECT value FROM counters WHERE name = ?", (counter,)
            ).fetchone()
            value = (row[0] if row else 0) + delta
            _int64(value)

            feed = self._feed_state(db)
            new_seq = None
            roll_mirror = False
            if feed is not None:
                capacity, head = feed
                new_seq = head
                audit_row = db.execute(
                    "SELECT progress FROM subs WHERE kind = 'audit'"
                ).fetchone()
                if audit_row is not None:
                    audit_owed = db.execute(
                        "SELECT COUNT(*) FROM changes WHERE seq > ?",
                        (audit_row[0],),
                    ).fetchone()[0]
                    # Audit alone (including this write) must always fit.
                    # If it does not, nothing the mirror does can make room,
                    # so refuse without changing anything.
                    if audit_owed + 1 > capacity:
                        raise FeedFull("change feed capacity exceeded")
                retained = db.execute(
                    "SELECT COUNT(*) FROM changes"
                ).fetchone()[0]
                if retained + 1 > capacity:
                    # The union of obligations overflows while audit alone
                    # still fits (or there is no audit): the mirror must be
                    # what is holding the extra space.
                    mirror = db.execute(
                        "SELECT 1 FROM subs WHERE kind = 'mirror'"
                    ).fetchone()
                    if mirror is None:
                        # Without a mirror every retained row is audit-owed,
                        # which already fit above; reaching here is impossible.
                        raise FeedFull("change feed capacity exceeded")
                    # Accept the write and invalidate the mirror generation
                    # below, all in this one commit. Audit-owed increments are
                    # never touched.
                    roll_mirror = True

            db.execute(
                "INSERT INTO counters VALUES (?, ?) "
                "ON CONFLICT(name) DO UPDATE SET value = excluded.value",
                (counter, value),
            )
            db.execute(
                "INSERT INTO receipts VALUES (?, ?, ?, ?)",
                (token, counter, delta, value),
            )
            if new_seq is not None:
                if roll_mirror:
                    # Old epoch and its outstanding batch cease to exist; the
                    # next pull delivers a replacement baseline. The provisional
                    # floor keeps the triggering increment (seq > new_seq - 1)
                    # while releasing everything the dead generation owned.
                    db.execute(
                        "UPDATE subs SET epoch = epoch + 1, mode = 'snapshot', "
                        "progress = NULL, base_seq = NULL, retain_floor = ?, "
                        "del_epoch = NULL, del_through = NULL "
                        "WHERE kind = 'mirror'",
                        (new_seq - 1,),
                    )
                    db.execute(
                        "DELETE FROM snapshot_rows WHERE kind = 'mirror'"
                    )
                db.execute(
                    "INSERT INTO changes VALUES (?, ?, ?, ?)",
                    (new_seq, counter, delta, value),
                )
                db.execute(
                    "UPDATE feed_meta SET value = ? WHERE key = 'head'",
                    (new_seq + 1,),
                )
                self._release_changes(db)
            return Receipt(value)

    def value(self, counter):
        _identifier(counter)
        with closing(self._connect()) as db:
            row = db.execute(
                "SELECT value FROM counters WHERE name = ?", (counter,)
            ).fetchone()
        return row[0] if row else 0

    # ------------------------------------------------------------------- feed

    def enable_feed(self, capacity):
        if type(capacity) is not int or not 1 <= capacity <= 1024:
            raise ValueError("capacity must be an integer in 1..1024")
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute(
                "CREATE TABLE IF NOT EXISTS feed_meta("
                "key TEXT PRIMARY KEY, value INTEGER NOT NULL)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS changes("
                "seq INTEGER PRIMARY KEY, counter TEXT NOT NULL, "
                "delta INTEGER NOT NULL, value INTEGER NOT NULL) WITHOUT ROWID"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS subs("
                "kind TEXT PRIMARY KEY CHECK(kind IN ('audit', 'mirror')), "
                "epoch INTEGER NOT NULL, "
                "mode TEXT NOT NULL CHECK(mode IN ('events', 'snapshot')), "
                "progress INTEGER, base_seq INTEGER, retain_floor INTEGER, "
                "del_epoch INTEGER, del_through INTEGER)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS snapshot_rows("
                "kind TEXT NOT NULL, epoch INTEGER NOT NULL, "
                "counter TEXT NOT NULL, value INTEGER NOT NULL, "
                "PRIMARY KEY(kind, epoch, counter)) WITHOUT ROWID"
            )
            row = db.execute(
                "SELECT value FROM feed_meta WHERE key = 'capacity'"
            ).fetchone()
            if row is not None:
                if row[0] != capacity:
                    raise ValueError("feed capacity cannot be changed once enabled")
                return
            db.execute(
                "INSERT INTO feed_meta VALUES ('capacity', ?)", (capacity,)
            )
            # head is the next sequence number to hand out. The externally
            # visible head starts at 0 (nothing delivered yet), so the first
            # committed token receives seq 1.
            db.execute("INSERT INTO feed_meta VALUES ('head', 1)")

    def retained_changes(self):
        with closing(self._connect()) as db:
            if not self._feed_enabled(db):
                return 0
            return db.execute("SELECT COUNT(*) FROM changes").fetchone()[0]

    def subscribe(self, kind):
        if kind not in ("audit", "mirror"):
            raise ValueError("unknown subscription kind")
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if not self._feed_enabled(db):
                raise ValueError("change feed is not enabled")
            existing = db.execute(
                "SELECT 1 FROM subs WHERE kind = ?", (kind,)
            ).fetchone()
            if existing is not None:
                # Re-subscribing never resets progress or generations.
                return
            head = db.execute(
                "SELECT value FROM feed_meta WHERE key = 'head'"
            ).fetchone()[0]
            if kind == "audit":
                # Deliver only sequences after the head at subscribe time.
                # progress -1 is the internal "nothing delivered yet"
                # sentinel; seq numbers start at 1.
                progress = head - 1
                db.execute(
                    f"INSERT INTO subs({_SUB_COLUMNS}) "
                    "VALUES ('audit', 1, 'events', ?, NULL, ?, NULL, NULL)",
                    (progress, progress),
                )
            else:
                # A mirror with no selected cutoff owes no retention yet.
                db.execute(
                    f"INSERT INTO subs({_SUB_COLUMNS}) "
                    "VALUES ('mirror', 1, 'snapshot', NULL, NULL, NULL, "
                    "NULL, NULL)"
                )

    def pull(self, kind):
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if self._txn_hook is not None:
                self._txn_hook(db)
            (
                sub_kind,
                epoch,
                mode,
                progress,
                base_seq,
                retain_floor,
                del_epoch,
                del_through,
            ) = self._get_subscription(db, kind)

            if del_epoch is not None:
                # Exactly one outstanding batch per subscriber: redeliver the
                # same epoch, through and content, even after reopening, and
                # never append later writes to it.
                if mode == "snapshot":
                    snapshot = dict(
                        db.execute(
                            "SELECT counter, value FROM snapshot_rows "
                            "WHERE kind = ? AND epoch = ? ORDER BY counter",
                            (kind, del_epoch),
                        ).fetchall()
                    )
                    return {
                        "epoch": del_epoch,
                        "through": del_through,
                        "snapshot": snapshot,
                        "events": [],
                    }
                events = db.execute(
                    "SELECT seq, counter, delta, value FROM changes "
                    "WHERE seq > ? AND seq <= ? ORDER BY seq",
                    (progress, del_through),
                ).fetchall()
                return {
                    "epoch": del_epoch,
                    "through": del_through,
                    "snapshot": None,
                    "events": [tuple(event) for event in events],
                }

            if mode == "snapshot":
                # First successful pull of this generation selects and freezes
                # its cutoff (the current head). This may be the rollover seq
                # or a later one, depending on writes that landed in between.
                head = db.execute(
                    "SELECT value FROM feed_meta WHERE key = 'head'"
                ).fetchone()[0]
                cutoff = max(head - 1, 0)
                db.execute(
                    "INSERT INTO snapshot_rows(kind, epoch, counter, value) "
                    "SELECT ?, ?, name, value FROM counters",
                    (kind, epoch),
                )
                db.execute(
                    "UPDATE subs SET base_seq = ?, retain_floor = ?, "
                    "del_epoch = epoch, del_through = ? WHERE kind = ?",
                    (cutoff, cutoff, cutoff, kind),
                )
                # Increments at or before the cutoff now live inside the
                # baseline and no longer need change-feed storage.
                self._release_changes(db)
                snapshot = dict(
                    db.execute(
                        "SELECT counter, value FROM snapshot_rows "
                        "WHERE kind = ? AND epoch = ? ORDER BY counter",
                        (kind, epoch),
                    ).fetchall()
                )
                return {
                    "epoch": epoch,
                    "through": cutoff,
                    "snapshot": snapshot,
                    "events": [],
                }

            events = db.execute(
                "SELECT seq, counter, delta, value FROM changes "
                "WHERE seq > ? ORDER BY seq",
                (progress,),
            ).fetchall()
            if not events:
                return None
            through = events[-1][0]
            db.execute(
                "UPDATE subs SET del_epoch = epoch, del_through = ? "
                "WHERE kind = ?",
                (through, kind),
            )
            return {
                "epoch": epoch,
                "through": through,
                "snapshot": None,
                "events": [tuple(event) for event in events],
            }

    def ack(self, kind, epoch, through):
        # Booleans are not integers here.
        _require_int(epoch, minimum=1, name="epoch")
        _require_int(through, minimum=0, name="through")
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if self._txn_hook is not None:
                self._txn_hook(db)
            (
                sub_kind,
                current_epoch,
                mode,
                progress,
                base_seq,
                retain_floor,
                del_epoch,
                del_through,
            ) = self._get_subscription(db, kind)
            if (
                del_epoch is None
                or del_epoch != epoch
                or del_through != through
            ):
                # Stale generation, wrong tail, nothing outstanding, or a
                # duplicate ack: never move progress or retention.
                return False
            if mode == "snapshot":
                # Baseline acknowledged: follow only increments after the
                # cutoff from now on.
                db.execute(
                    "UPDATE subs SET mode = 'events', progress = ?, "
                    "base_seq = NULL, retain_floor = ?, "
                    "del_epoch = NULL, del_through = NULL WHERE kind = ?",
                    (base_seq, base_seq, kind),
                )
                db.execute(
                    "DELETE FROM snapshot_rows WHERE kind = ?", (kind,)
                )
            else:
                db.execute(
                    "UPDATE subs SET del_epoch = NULL, del_through = NULL, "
                    "progress = ?, retain_floor = ? WHERE kind = ?",
                    (through, through, kind),
                )
            self._release_changes(db)
            return True
