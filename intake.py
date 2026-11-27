"""SQLite intake: record a counter effect and its retry receipt together.

Persistent counter bounds and ordered multi-lane backfill:
    store.set_bounds(counter, low, high)
    store.apply_backfill([[(token, counter, delta), ...], ...])

Interchangeable execution-slot reservations for not-yet-started tasks:
    rid = store.reserve_slots(["pool-a", "pool-b"])
    pool, receipt = store.start_reserved(rid, token)
    store.cancel_reservation(rid)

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


class ReservationBlocked(Exception):
    """The operation leaves no feasible placement for pending reservations."""


class UnknownReservation(Exception):
    """The token is new but no pending reservation carries that id."""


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
                CREATE TABLE IF NOT EXISTS reservation_meta(
                    key TEXT PRIMARY KEY, value INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS reservations(
                    id INTEGER PRIMARY KEY,
                    status TEXT NOT NULL CHECK(status IN ('pending', 'started', 'cancelled')),
                    token TEXT,
                    pool TEXT
                );
                CREATE TABLE IF NOT EXISTS reservation_pools(
                    reservation_id INTEGER NOT NULL,
                    pool TEXT NOT NULL,
                    PRIMARY KEY(reservation_id, pool)
                ) WITHOUT ROWID;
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

    # ---------------------------------------------------------- reservations

    def _load_pending_reservations(self, db):
        """Return ``[(id, [pool, ...]), ...]`` for every pending reservation.

        Only ``pending`` rows still own candidate-pool rows; started and
        cancelled reservations have become real occupancy or disappeared.
        """
        pending = [
            row[0]
            for row in db.execute(
                "SELECT id FROM reservations WHERE status = 'pending' "
                "ORDER BY id"
            )
        ]
        if not pending:
            return []
        placeholders = ",".join("?" for _ in pending)
        pools = {}
        for reservation_id, pool in db.execute(
            f"SELECT reservation_id, pool FROM reservation_pools "
            f"WHERE reservation_id IN ({placeholders}) ORDER BY pool",
            pending,
        ):
            pools.setdefault(reservation_id, []).append(pool)
        return [(reservation_id, pools.get(reservation_id, []))
                for reservation_id in pending]

    def _reservation_placement(
        self, db, *, value_overrides=None, bound_overrides=None
    ):
        """Find a pool assignment for every pending reservation.

        Each pool may absorb at most ``high - current_occupancy`` pending
        tasks. The search is a capacitated bipartite matching (Kuhn
        augmenting paths with per-pool free-slot accounting), so it may
        reassign every not-yet-started task instead of keeping the first
        arrangement it stumbled on. Returned mapping is
        ``{reservation_id: pool}``; ``None`` means no feasible placement.

        ``value_overrides`` / ``bound_overrides`` let a caller test the
        state *as it would be after its own commit* before writing it.
        """
        pending = self._load_pending_reservations(db)
        if not pending:
            return {}
        value_overrides = value_overrides or {}
        bound_overrides = bound_overrides or {}

        free = {}
        pools = {pool for _id, candidates in pending for pool in candidates}
        for pool in pools:
            if pool in bound_overrides:
                high = bound_overrides[pool][1]
            else:
                bound = self._get_bounds(db, pool)
                if bound is None:
                    # A reservation pool must have a registered upper bound;
                    # treat a vanished bound as having no room rather than
                    # inventing one.
                    high = None
                else:
                    high = bound[1]
            if high is None:
                free[pool] = 0
                continue
            if pool in value_overrides:
                current = value_overrides[pool]
            else:
                row = db.execute(
                    "SELECT value FROM counters WHERE name = ?", (pool,)
                ).fetchone()
                current = row[0] if row else 0
            free[pool] = high - current

        candidates = {
            reservation_id: list(pool_list)
            for reservation_id, pool_list in pending
        }
        assignment = {}
        assigned = {pool: [] for pool in pools}

        def augment(reservation_id, seen):
            for pool in candidates[reservation_id]:
                if pool in seen:
                    continue
                seen.add(pool)
                if free[pool] > 0 or any(
                    augment(other, seen) for other in assigned[pool]
                ):
                    previous = assignment.get(reservation_id)
                    if previous is not None:
                        assigned[previous].remove(reservation_id)
                        free[previous] += 1
                    if free[pool] > 0:
                        free[pool] -= 1
                    assigned[pool].append(reservation_id)
                    assignment[reservation_id] = pool
                    return True
            return False

        for reservation_id, _pool_list in pending:
            if not augment(reservation_id, set()):
                return None
        return assignment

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

    def _commit_new(self, db, token, counter, delta, check_reservations=True):
        """Insert one brand-new receipt inside the caller's transaction.

        Bounds, overflow, feed capacity and mirror rollover are handled here
        so a single backfill transaction can reuse exactly the same rules as a
        standalone ``apply``. The caller must hold a write transaction and has
        already established that ``token`` is not registered.

        When ``check_reservations`` is true a plain write also has to leave a
        feasible placement for every pending reservation. Backfills pass
        ``False`` and run one placement check against the batch's final
        occupancy instead, since reservations constrain only the committed
        end state, never uncommitted intermediate values.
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

        if check_reservations:
            placement = self._reservation_placement(
                db, value_overrides={counter: value}
            )
            if placement is None:
                raise ReservationBlocked(
                    "write would leave pending reservations without a pool"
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
            # Narrowing an upper bound may steal room promised to tasks that
            # have only been reserved, not started. Check the would-be bound
            # before committing anything.
            placement = self._reservation_placement(
                db, bound_overrides={counter: (low, high)}
            )
            if placement is None:
                raise ReservationBlocked(
                    "new bounds would leave pending reservations without a pool"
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

            # Reservations constrain only the batch's committed end state,
            # not the uncommitted intermediate values of the interleaving.
            final_values = dict(values)
            for token, counter, delta, kind in order:
                if kind == "new":
                    final_values[counter] += delta
            placement = self._reservation_placement(
                db, value_overrides=final_values
            )
            if placement is None:
                raise ReservationBlocked(
                    "backfill would leave pending reservations without a pool"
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
                    receipt = self._commit_new(
                        db, token, counter, delta, check_reservations=False
                    )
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

    # ------------------------------------------------------- slot reservation

    @staticmethod
    def _require_reservation_id(reservation_id):
        # Booleans are integers in Python but are never valid reservation ids.
        if type(reservation_id) is not int or reservation_id < 1:
            raise ValueError("reservation id must be a positive integer")

    def reserve_slots(self, pools):
        if not isinstance(pools, (list, tuple)) or not (
            1 <= len(pools) <= 8
        ):
            raise ValueError(
                "pools must be a list or tuple of 1 to 8 counter names"
            )
        candidates = []
        for pool in pools:
            _identifier(pool)
            if pool in candidates:
                raise ValueError("pool names must be distinct")
            candidates.append(pool)

        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if self._txn_hook is not None:
                self._txn_hook(db)
            for pool in candidates:
                if self._get_bounds(db, pool) is None:
                    raise ValueError(
                        f"pool {pool!r} has no set_bounds upper bound"
                    )
            pending_count = db.execute(
                "SELECT COUNT(*) FROM reservations WHERE status = 'pending'"
            ).fetchone()[0]
            if pending_count >= 32:
                raise ReservationBlocked(
                    "at most 32 pending reservations may exist at once"
                )

            row = db.execute(
                "SELECT value FROM reservation_meta WHERE key = 'next_id'"
            ).fetchone()
            reservation_id = (row[0] if row else 1)
            # The new reservation is part of the set that must still fit:
            # every pending task needs one feasible slot in its own
            # candidate pools, free space summed across pools is not enough.
            db.execute(
                "INSERT INTO reservations(id, status) VALUES (?, 'pending')",
                (reservation_id,),
            )
            db.executemany(
                "INSERT INTO reservation_pools(reservation_id, pool) "
                "VALUES (?, ?)",
                [(reservation_id, pool) for pool in candidates],
            )
            placement = self._reservation_placement(db)
            if placement is None:
                raise ReservationBlocked(
                    "no feasible pool placement for all pending reservations"
                )
            if row is None:
                db.execute(
                    "INSERT INTO reservation_meta VALUES ('next_id', ?)",
                    (reservation_id + 1,),
                )
            else:
                db.execute(
                    "UPDATE reservation_meta SET value = ? WHERE key = "
                    "'next_id'",
                    (reservation_id + 1,),
                )
            return reservation_id

    def start_reserved(self, reservation_id, token):
        self._require_reservation_id(reservation_id)
        _identifier(token)
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if self._txn_hook is not None:
                self._txn_hook(db)
            # Token provenance is checked first: a token already registered
            # for any other purpose is a KeyConflict even when the
            # reservation id is unknown or no longer pending.
            prior = db.execute(
                "SELECT counter, delta, value FROM receipts WHERE token = ?",
                (token,),
            ).fetchone()
            row = db.execute(
                "SELECT status, token, pool FROM reservations "
                "WHERE id = ?",
                (reservation_id,),
            ).fetchone()
            if prior is not None:
                if (
                    row is not None
                    and row[0] == "started"
                    and row[1] == token
                ):
                    # Exact retry of this reservation's own start: hand back
                    # the original pool and the original receipt, reusing the
                    # normal receipt retention, with no new counter change.
                    return row[2], Receipt(prior[2])
                raise KeyConflict(
                    "token already used for another request"
                )
            if row is None or row[0] != "pending":
                raise UnknownReservation(
                    "no pending reservation with that id for this token"
                )

            candidates = [
                item[0]
                for item in db.execute(
                    "SELECT pool FROM reservation_pools "
                    "WHERE reservation_id = ? ORDER BY pool",
                    (reservation_id,),
                )
            ]
            # Choose any candidate pool that still leaves every *other*
            # pending reservation a feasible placement. A started task is
            # real occupancy and can never be moved again.
            placement = self._reservation_placement(db)
            if placement is None:
                raise ReservationBlocked(
                    "pending reservations lost their feasible placement"
                )
            pool = placement[reservation_id]
            if pool not in candidates:
                raise ReservationBlocked(
                    "no candidate pool can host this reservation"
                )

            # The real start goes through the ordinary single-write counting
            # semantics, feed accounting included. Any failure here rolls the
            # whole transaction back: the reservation stays pending, the
            # token stays unused and no partial counter change remains.
            receipt = self._commit_new(
                db, token, pool, 1, check_reservations=False
            )
            db.execute(
                "UPDATE reservations SET status = 'started', token = ?, "
                "pool = ? WHERE id = ?",
                (token, pool, reservation_id),
            )
            db.execute(
                "DELETE FROM reservation_pools WHERE reservation_id = ?",
                (reservation_id,),
            )
            return pool, receipt

    def cancel_reservation(self, reservation_id):
        self._require_reservation_id(reservation_id)
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if self._txn_hook is not None:
                self._txn_hook(db)
            row = db.execute(
                "SELECT status FROM reservations WHERE id = ?",
                (reservation_id,),
            ).fetchone()
            if row is None or row[0] != "pending":
                return False
            db.execute(
                "UPDATE reservations SET status = 'cancelled' WHERE id = ?",
                (reservation_id,),
            )
            db.execute(
                "DELETE FROM reservation_pools WHERE reservation_id = ?",
                (reservation_id,),
            )
            return True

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
