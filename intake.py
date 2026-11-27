"""SQLite intake: record a counter effect and its retry receipt together.

Persistent counter bounds and ordered multi-lane backfill:
    store.set_bounds(counter, low, high)
    store.apply_backfill([[(token, counter, delta), ...], ...])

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


class BoundsExceeded(Exception):
    """A new token would move a counter outside its persistent bounds."""


class NoBackfillOrder(Exception):
    """No lane-preserving interleaving keeps every counter in range."""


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
                CREATE TABLE IF NOT EXISTS bounds(
                    counter TEXT PRIMARY KEY, low INTEGER NOT NULL,
                    high INTEGER NOT NULL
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

    def _get_bounds(self, db, counter):
        row = db.execute(
            "SELECT low, high FROM bounds WHERE counter = ?", (counter,)
        ).fetchone()
        return row  # None means the full signed 64-bit range applies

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
            return self._commit_new(db, token, counter, delta)

    def _commit_new(self, db, token, counter, delta):
        """Insert one brand-new receipt inside the caller's transaction.

        Bounds, overflow, feed capacity and mirror rollover are handled here
        so a single backfill transaction can reuse exactly the same rules as a
        standalone ``apply``. The caller must hold a write transaction and has
        already established that ``token`` is not registered.
        """
        row = db.execute(
            "SELECT value FROM counters WHERE name = ?", (counter,)
        ).fetchone()
        value = (row[0] if row else 0) + delta
        _int64(value)
        bound = self._get_bounds(db, counter)
        if bound is not None and not (bound[0] <= value <= bound[1]):
            raise BoundsExceeded(
                f"counter {counter!r} would leave its bounds"
            )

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

    def set_bounds(self, counter, low, high):
        _identifier(counter)
        _int64(low)
        _int64(high)
        if low > high:
            raise ValueError("low must be <= high")
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if self._txn_hook is not None:
                self._txn_hook(db)
            row = db.execute(
                "SELECT value FROM counters WHERE name = ?", (counter,)
            ).fetchone()
            current = row[0] if row else 0
            if not (low <= current <= high):
                raise ValueError(
                    "new bounds do not contain the current counter value"
                )
            db.execute(
                "INSERT INTO bounds VALUES (?, ?, ?) "
                "ON CONFLICT(counter) DO UPDATE SET "
                "low = excluded.low, high = excluded.high",
                (counter, low, high),
            )

    # -------------------------------------------------------------- backfill

    def apply_backfill(self, lanes):
        valid_lanes = self._validate_backfill_lanes(lanes)
        if not any(valid_lanes):
            return []
        tokens = [row[0] for lane in valid_lanes for row in lane]
        counters = {row[1] for lane in valid_lanes for row in lane}
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if self._txn_hook is not None:
                self._txn_hook(db)

            placeholders = ",".join("?" for _ in tokens)
            prior = {
                row[0]: row[1:]
                for row in db.execute(
                    f"SELECT token, counter, delta, value FROM receipts "
                    f"WHERE token IN ({placeholders})",
                    tokens,
                )
            }
            # Registered tokens are resolved first: exact inputs replay the
            # stored receipt, any mismatch rejects the whole batch. Each
            # marked row is (token, counter, delta, kind) with kind None for
            # replays and "new" for rows that still have to be applied.
            marked_lanes = []
            replay = {}
            for lane in valid_lanes:
                marked = []
                for token, counter, delta in lane:
                    if token in prior:
                        p_counter, p_delta, p_value = prior[token]
                        if (p_counter, p_delta) != (counter, delta):
                            raise KeyConflict(
                                "token already used for another request"
                            )
                        replay[token] = Receipt(p_value)
                        marked.append((token, counter, delta, None))
                    else:
                        marked.append((token, counter, delta, "new"))
                marked_lanes.append(marked)

            # Seed working values for every counter touched by the batch,
            # plus the persistent bounds each step must stay inside.
            values = {}
            for counter in counters:
                row = db.execute(
                    "SELECT value FROM counters WHERE name = ?", (counter,)
                ).fetchone()
                values[counter] = row[0] if row else 0
            bounds = {}
            for counter in counters:
                bounds[counter] = self._get_bounds(db, counter)

            order = self._find_order(marked_lanes, values, bounds)
            if order is None:
                raise NoBackfillOrder(
                    "no lane-preserving interleaving keeps every counter "
                    "inside its bounds"
                )

            new_count = sum(1 for entry in order if entry[3] == "new")
            feed = self._feed_state(db)
            if feed is not None and new_count:
                capacity, _head = feed
                audit_row = db.execute(
                    "SELECT progress FROM subs WHERE kind = 'audit'"
                ).fetchone()
                if audit_row is not None:
                    audit_owed = db.execute(
                        "SELECT COUNT(*) FROM changes WHERE seq > ?",
                        (audit_row[0],),
                    ).fetchone()[0]
                    if audit_owed + new_count > capacity:
                        # A found order plus an unauditable batch is a
                        # backlog problem, not an ordering problem.
                        raise FeedFull("change feed capacity exceeded")

            results = []
            for token, counter, delta, kind in order:
                if kind == "new":
                    receipt = self._commit_new(db, token, counter, delta)
                else:
                    receipt = replay[token]
                results.append((token, receipt))
            return results

    @staticmethod
    def _validate_backfill_lanes(lanes):
        if not isinstance(lanes, (list, tuple)) or not (
            1 <= len(lanes) <= 3
        ):
            raise ValueError("lanes must be a list or tuple of 1 to 3 lanes")
        valid_lanes = []
        seen_tokens = set()
        counters = set()
        for lane in lanes:
            if not isinstance(lane, (list, tuple)):
                raise ValueError("each lane must be a list or tuple of rows")
            if len(lane) > 40:
                raise ValueError("each lane may contain at most 40 rows")
            valid_lane = []
            for row in lane:
                if not isinstance(row, (list, tuple)) or len(row) != 3:
                    raise ValueError(
                        "each row must be a (token, counter, delta) triple"
                    )
                token, counter, delta = row
                _identifier(token)
                _identifier(counter)
                _int64(delta)
                if token in seen_tokens:
                    raise ValueError("duplicate token within one backfill")
                seen_tokens.add(token)
                counters.add(counter)
                if len(counters) > 8:
                    raise ValueError(
                        "a backfill may touch at most 8 different counters"
                    )
                valid_lane.append((token, counter, delta))
            valid_lanes.append(valid_lane)
        return valid_lanes

    @staticmethod
    def _find_order(marked_lanes, values, bounds):
        """Return a legal lane-preserving interleaving or None.

        A search state is the tuple of per-lane positions, which uniquely
        determines every counter value because only new rows mutate state
        and each new row belongs to one fixed position tuple. Replay rows
        never change a counter and are always immediately legal, so they
        only occupy their lane position.

        States proven dead are memoized, so the search explores at most one
        state per reachable position tuple instead of enumerating event
        permutations. Any complete interleaving is acceptable, so the first
        depth-first solution is returned.
        """
        lane_count = len(marked_lanes)
        limits = tuple(len(lane) for lane in marked_lanes)
        dead = set()
        path = []

        def legal(counter, next_value):
            if not (-(1 << 63) <= next_value < (1 << 63)):
                return False
            bound = bounds[counter]
            return bound is None or bound[0] <= next_value <= bound[1]

        def search(positions, working):
            if all(
                positions[i] == limits[i] for i in range(lane_count)
            ):
                return True
            if positions in dead:
                return False
            for lane_index in range(lane_count):
                pos = positions[lane_index]
                if pos == limits[lane_index]:
                    continue
                token, counter, delta, kind = marked_lanes[lane_index][pos]
                if kind is None:
                    next_positions = list(positions)
                    next_positions[lane_index] += 1
                    path.append((token, counter, delta, None))
                    if search(tuple(next_positions), working):
                        return True
                    path.pop()
                    continue
                next_value = working[counter] + delta
                if not legal(counter, next_value):
                    continue
                next_positions = list(positions)
                next_positions[lane_index] += 1
                next_working = dict(working)
                next_working[counter] = next_value
                path.append((token, counter, delta, "new"))
                if search(tuple(next_positions), next_working):
                    return True
                path.pop()
            dead.add(positions)
            return False

        start = tuple(0 for _ in range(lane_count))
        if search(start, dict(values)):
            return list(path)
        return None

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
