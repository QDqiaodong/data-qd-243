"""SQLite intake: record a counter effect and its retry receipt together.

Persistent counter bounds and ordered multi-lane backfill:
    store.set_bounds(counter, low, high)
    store.apply_backfill([[(token, counter, delta), ...], ...])

Interchangeable execution-slot reservations for not-yet-started tasks:
    rid = store.reserve_slots(["pool-a", "pool-b"])
    pool, receipt = store.start_reserved(rid, token)
    store.cancel_reservation(rid)

Retiring a producer by moving its receipts into a local cold SQLite file:
    moved = store.archive_receipts("producer", "producer.sqlite",
                                   before_switch=hook)
Retired tokens then replay from the cold archive (KeyConflict on changed
inputs, ProducerRetired for never-used tokens, ArchiveUnavailable when the
archive itself cannot be read).

Overlapping metering groups (a counter reachable along several paths is
counted once), with optional per-group ceilings enforced at commit time:
    store.replace_scopes({"fleet": [("scope", "left"), ("counter", "x")]},
                         {"fleet": 5})
    store.scope_value("fleet")

Wrapping hardware-register meters: buffer raw samples first, then settle only
provably complete intervals into an existing counter:
    store.register_meter("dev", "pulses", modulus=100, max_gap=3,
                         tick=0, reading=90)
    store.record_meter_samples("dev", [(2, 5), (4, 95), (6, 10)])
    store.meter_usage("dev", 6)          # pairwise modular usage preview
    store.settle_meter("dev", 6, "seg-1")  # one counted write + baseline move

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
from pathlib import Path
import os
import sqlite3
import uuid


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


class ProducerRetired(Exception):
    """The token is new, but its producer is retired and its cold archive
    confirms the token was never used."""


class ArchiveUnavailable(Exception):
    """A registered cold archive is missing, unreadable or does not match
    its registry entry. The token's status is unknown, so it is never treated
    as absent."""


class ArchiveChanged(Exception):
    """The retired producer committed new receipts between the first copy and
    the final switch. Routing was not changed and the producer stays writable;
    retry against a fresh target."""


class ScopeLimitExceeded(Exception):
    """A committed write (or a new scope layout) would push a metered group
    over its ceiling."""


class MeterSealed(Exception):
    """A tick at or before the device's settlement baseline can no longer be
    written or previewed."""


class MeterSampleConflict(Exception):
    """A received tick already carries a different reading."""


class MeterBufferFull(Exception):
    """The device already holds the maximum number of unsettled samples."""


class MeterGap(Exception):
    """Two adjacent samples are more than the device's max_gap ticks apart, so
    the pulse count between them cannot be reconstructed."""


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

# Archive limits; see Intake.archive_receipts.
_MAX_ARCHIVE_PRODUCERS = 16
_MAX_ARCHIVE_ROWS = 4096
_MAX_PRODUCER_NAME = 32

# Scope (metering group) limits; see Intake.replace_scopes.
_MAX_SCOPES = 1024
_MAX_SCOPE_MEMBERS = 8192
_MAX_SCOPE_CEILINGS = 8

# Register-meter limits; see Intake.register_meter.
_MAX_METERS = 16
_MAX_METER_SAMPLES = 8192
_MAX_METER_BATCH = 256
_MIN_MODULUS = 2
_MAX_MODULUS = (1 << 31) - 1
_MAX_METER_GAP = 1024
_MAX_TICK = (1 << 31) - 1
# Settled samples are grouped into fixed-size blocks, each carrying a small
# running summary so preview/settle never scan the whole unsettled range.
_METER_BLOCK_SIZE = 64
_METER_TOKEN_CHARS = frozenset(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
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
                CREATE TABLE IF NOT EXISTS archive_meta(
                    key TEXT PRIMARY KEY, value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS archive_registry(
                    producer TEXT PRIMARY KEY,
                    path TEXT NOT NULL,
                    hot_id TEXT NOT NULL,
                    archive_id TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS scope_meta(
                    key TEXT PRIMARY KEY, value INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS scope_defs(name TEXT PRIMARY KEY);
                CREATE TABLE IF NOT EXISTS scope_members(
                    scope TEXT NOT NULL, kind TEXT NOT NULL,
                    member TEXT NOT NULL,
                    PRIMARY KEY(scope, kind, member)
                ) WITHOUT ROWID;
                CREATE TABLE IF NOT EXISTS scope_ceilings(
                    scope TEXT PRIMARY KEY, ceiling INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS scope_totals(
                    scope TEXT PRIMARY KEY, total TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS meters(
                    name TEXT PRIMARY KEY,
                    counter TEXT NOT NULL,
                    modulus INTEGER NOT NULL,
                    max_gap INTEGER NOT NULL,
                    base_tick INTEGER NOT NULL,
                    base_reading INTEGER NOT NULL,
                    last_token TEXT,
                    last_tick INTEGER,
                    last_value INTEGER,
                    buffered INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS meter_samples(
                    device TEXT NOT NULL,
                    tick INTEGER NOT NULL,
                    reading INTEGER NOT NULL,
                    PRIMARY KEY(device, tick)
                ) WITHOUT ROWID;
                CREATE TABLE IF NOT EXISTS meter_blocks(
                    device TEXT NOT NULL,
                    block INTEGER NOT NULL,
                    first_tick INTEGER NOT NULL,
                    last_tick INTEGER NOT NULL,
                    first_reading INTEGER NOT NULL,
                    last_reading INTEGER NOT NULL,
                    delta_sum INTEGER NOT NULL,
                    gaps INTEGER NOT NULL,
                    PRIMARY KEY(device, block)
                ) WITHOUT ROWID;
                COMMIT;
            """)
            # Files written by an earlier build can already hold a meters
            # table without the maintained buffer count. Add the column once
            # and backfill it from the raw samples, so later work never has to
            # count the whole buffer.
            columns = {
                row[1]
                for row in db.execute("PRAGMA table_info(meters)")
            }
            if columns and "buffered" not in columns:
                db.execute(
                    "ALTER TABLE meters ADD COLUMN buffered INTEGER NOT NULL "
                    "DEFAULT 0"
                )
                db.execute(
                    "UPDATE meters SET buffered = ("
                    "SELECT COUNT(*) FROM meter_samples "
                    "WHERE meter_samples.device = meters.name)"
                )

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

    # ------------------------------------------------------------- scopes
    #
    # A scope is a named metering group. Its direct members are either
    # ("counter", name) or ("scope", other_scope); the transitive closure is
    # never materialised, so a counter reachable through many overlapping
    # paths is still one distinct counter. Only the handful of scopes with a
    # ceiling keep a maintained exact sum; every other scope is summed on
    # demand by walking its direct edges and deduplicating reachable counters.
    #
    # ``scope_meta.version`` changes on every committed configuration. An
    # Intake instance caches the edge topology for one version at a time and
    # re-reads it (a bounded number of rows) the first time it sees a new
    # version inside a write transaction. A write never walks the whole group:
    # it follows reverse edges from one counter to the (at most 8) metered
    # ancestors, then adjusts each ancestor's stored exact total by delta.

    def _scope_version(self, db):
        row = db.execute(
            "SELECT value FROM scope_meta WHERE key = 'version'"
        ).fetchone()
        return row[0] if row else 0

    def _scope_ceilings(self, db):
        return {
            scope: ceiling
            for scope, ceiling in db.execute(
                "SELECT scope, ceiling FROM scope_ceilings"
            )
        }

    def _scope_graph(self, db):
        """Return ``(forward, reverse)`` direct-member maps.

        ``forward[scope]`` is the list of ``(kind, name)`` direct members and
        ``reverse[member]`` maps a ``(kind, name)`` to the scopes directly
        containing it. Only direct edges are stored.
        """
        forward = {}
        reverse = {}
        for scope, kind, member in db.execute(
            "SELECT scope, kind, member FROM scope_members"
        ):
            forward.setdefault(scope, []).append((kind, member))
            reverse.setdefault((kind, member), []).append(scope)
        return forward, reverse

    def _cached_graph(self, db):
        version = self._scope_version(db)
        cached = getattr(self, "_scope_cache", None)
        if cached is not None and cached[0] == version:
            return cached[1], cached[2]
        forward, reverse = self._scope_graph(db)
        self._scope_cache = (version, forward, reverse)
        return forward, reverse

    @staticmethod
    def _reachable_counters(edge_map, scope):
        """Every distinct counter reachable from ``scope``.

        ``edge_map`` maps a scope to its direct ``(kind, name)`` members. The
        traversal visits each scope at most once, so a counter reachable along
        several overlapping paths is only collected once. A cyclic layout can
        never be committed, so no cycle guard beyond ``seen`` is needed.
        """
        counters = set()
        seen = set()
        stack = [scope]
        while stack:
            current = stack.pop()
            for kind, member in edge_map.get(current, ()):
                if kind == "counter":
                    counters.add(member)
                elif member not in seen:
                    seen.add(member)
                    stack.append(member)
        return counters

    def _reachable_scopes(self, reverse, start):
        """All scopes transitively containing a member location ``start``."""
        ancestors = set()
        stack = [start]
        while stack:
            node = stack.pop()
            for scope in reverse.get(node, ()):
                if scope not in ancestors:
                    ancestors.add(scope)
                    stack.append(("scope", scope))
        return ancestors

    def _scope_totals(self, db, scopes):
        """Exact sums for ``scopes`` from the committed counter table.

        Uses Python integers so groups never overflow or truncate at 64 bits.
        """
        forward, _reverse = self._cached_graph(db)
        values = {}
        totals = {}
        for scope in scopes:
            reachable = self._reachable_counters(forward, scope)
            total = 0
            for counter in reachable:
                if counter not in values:
                    row = db.execute(
                        "SELECT value FROM counters WHERE name = ?",
                        (counter,),
                    ).fetchone()
                    values[counter] = row[0] if row else 0
                total += values[counter]
            totals[scope] = total
        return totals

    def _validate_scopes(self, scopes, ceilings):
        if not isinstance(scopes, dict):
            raise ValueError("scopes must be a dict")
        if not isinstance(ceilings, dict):
            raise ValueError("ceilings must be a dict")
        if len(scopes) > _MAX_SCOPES:
            raise ValueError("at most 1024 scopes may be configured")
        memberships = 0
        parsed = {}
        for scope, members in scopes.items():
            _identifier(scope)
            if not isinstance(members, (list, tuple)):
                raise ValueError("scope members must be a list or tuple")
            seen = set()
            edges = []
            for member in members:
                if not isinstance(member, (list, tuple)) or len(member) != 2:
                    raise ValueError(
                        "scope members must be ('counter'|'scope', name)"
                    )
                kind, name = member
                if kind not in ("counter", "scope"):
                    raise ValueError("unknown scope member kind")
                _identifier(name)
                if (kind, name) in seen:
                    raise ValueError("duplicate member within one scope")
                seen.add((kind, name))
                edges.append((kind, name))
            memberships += len(edges)
            parsed[scope] = edges
        if memberships > _MAX_SCOPE_MEMBERS:
            raise ValueError("at most 8192 direct memberships may be configured")
        if len(ceilings) > _MAX_SCOPE_CEILINGS:
            raise ValueError("at most 8 scopes may have a ceiling")
        parsed_ceilings = {}
        for scope, ceiling in ceilings.items():
            _identifier(scope)
            if scope not in parsed:
                raise ValueError("ceiling refers to an unknown scope")
            _int64(ceiling)
            parsed_ceilings[scope] = ceiling
        # Every referenced scope must exist, and the scope graph must be acyclic.
        refs = {scope: [] for scope in parsed}
        for scope, edges in parsed.items():
            for kind, name in edges:
                if kind == "scope":
                    if name not in parsed:
                        raise ValueError(
                            "scope member refers to an unknown scope"
                        )
                    refs[scope].append(name)
        # Iterative Kahn's algorithm: a leftover node means a cycle. This
        # avoids Python recursion limits on deep (up to 1,024) chains.
        indegree = {scope: 0 for scope in parsed}
        for scope, children in refs.items():
            for child in children:
                indegree[child] += 1
        ready = [scope for scope, degree in indegree.items() if degree == 0]
        visited = 0
        while ready:
            scope = ready.pop()
            visited += 1
            for child in refs[scope]:
                indegree[child] -= 1
                if indegree[child] == 0:
                    ready.append(child)
        if visited != len(parsed):
            raise ValueError("scope references form a cycle")
        return parsed, parsed_ceilings

    def replace_scopes(self, scopes, ceilings):
        """Replace the complete scope configuration in one transaction.

        ``scopes`` maps a scope name to a list/tuple of ``("counter", name)``
        or ``("scope", name)`` members; ``ceilings`` maps only metered scopes
        to a signed 64-bit ceiling. Returns ``None``. An invalid request raises
        ``ValueError`` and leaves the previous configuration untouched. If the
        new layout would put a metered scope over its ceiling, raises
        ``ScopeLimitExceeded`` and switches neither that scope nor any other.
        """
        parsed, parsed_ceilings = self._validate_scopes(scopes, ceilings)
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if self._txn_hook is not None:
                self._txn_hook(db)
            # Totals are taken against the committed counters (the same
            # snapshot this transaction reads) while the edges are being
            # replaced, so query and write observe one committed state.
            totals = self._totals_under(parsed, parsed_ceilings, db)
            if any(
                totals[scope] > ceiling
                for scope, ceiling in parsed_ceilings.items()
            ):
                raise ScopeLimitExceeded(
                    "new scope layout is already over a ceiling"
                )
            # Totals are stored as arbitrary-precision decimal text so group
            # sums never overflow or truncate at 64 bits.
            db.execute("DELETE FROM scope_members")
            db.execute("DELETE FROM scope_ceilings")
            db.execute("DELETE FROM scope_defs")
            db.execute("DELETE FROM scope_totals")
            db.executemany(
                "INSERT INTO scope_defs(name) VALUES (?)",
                [(scope,) for scope in parsed],
            )
            db.executemany(
                "INSERT INTO scope_members(scope, kind, member) "
                "VALUES (?, ?, ?)",
                [
                    (scope, kind, name)
                    for scope, edges in parsed.items()
                    for kind, name in edges
                ],
            )
            db.executemany(
                "INSERT INTO scope_ceilings(scope, ceiling) VALUES (?, ?)",
                sorted(parsed_ceilings.items()),
            )
            db.executemany(
                "INSERT INTO scope_totals(scope, total) VALUES (?, ?)",
                sorted((scope, str(total)) for scope, total in totals.items()),
            )
            row = db.execute(
                "SELECT value FROM scope_meta WHERE key = 'version'"
            ).fetchone()
            version = (row[0] if row else 0) + 1
            db.execute(
                "INSERT INTO scope_meta VALUES ('version', ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (version,),
            )

    def _totals_under(self, parsed, metered, db):
        """Exact totals for ``metered`` scopes under a proposed layout."""
        values = {}
        totals = {}
        for scope in metered:
            total = 0
            for counter in self._reachable_counters(parsed, scope):
                if counter not in values:
                    row = db.execute(
                        "SELECT value FROM counters WHERE name = ?",
                        (counter,),
                    ).fetchone()
                    values[counter] = row[0] if row else 0
                total += values[counter]
            totals[scope] = total
        return totals

    def scope_value(self, name):
        """Sum every distinct counter reachable from ``name`` exactly once.

        Missing counters count as zero, an empty scope is 0, and an unknown
        scope raises ``ValueError``. Metered or not, any configured scope can
        be read. Exact Python integers, no 64-bit overflow.
        """
        _identifier(name)
        with closing(self._connect()) as db:
            db.execute("BEGIN")
            try:
                known = db.execute(
                    "SELECT 1 FROM scope_defs WHERE name = ?", (name,)
                ).fetchone()
                if known is None:
                    raise ValueError(f"unknown scope {name!r}")
                row = db.execute(
                    "SELECT total FROM scope_totals WHERE scope = ?", (name,)
                ).fetchone()
                if row is not None:
                    return int(row[0])
                totals = self._scope_totals(db, [name])
                return totals[name]
            finally:
                db.execute("COMMIT")

    def _scope_limits(self, db, counter, delta):
        """Metered scopes this single counter change would push over their
        ceiling. Only metered ancestors of the counter are examined, and their
        stored totals are adjusted, so no large group is rescanned."""
        ceilings = self._scope_ceilings(db)
        if not ceilings:
            return []
        _forward, reverse = self._cached_graph(db)
        ancestors = self._reachable_scopes(reverse, ("counter", counter))
        candidates = sorted(
            scope for scope in ancestors if scope in ceilings
        )
        if not candidates:
            return []
        exceeded = []
        for scope in candidates:
            row = db.execute(
                "SELECT total FROM scope_totals WHERE scope = ?", (scope,)
            ).fetchone()
            total = int(row[0]) if row is not None else 0
            if total + delta > ceilings[scope]:
                exceeded.append(scope)
        return exceeded

    def _check_scope_limits(self, db, counter, delta):
        exceeded = self._scope_limits(db, counter, delta)
        if exceeded:
            raise ScopeLimitExceeded(
                f"scope {exceeded[0]!r} would exceed its ceiling"
            )

    def _check_batch_scope_limits(self, db, deltas):
        """Check the committed end state of a multi-counter batch.

        ``deltas`` maps each touched counter to its total committed change.
        Only metered ancestors are examined, using their stored totals, so a
        large overlapping layout is never rescanned.
        """
        ceilings = self._scope_ceilings(db)
        if not ceilings:
            return
        _forward, reverse = self._cached_graph(db)
        net = {}
        for counter, delta in deltas.items():
            if not delta:
                continue
            for scope in self._reachable_scopes(
                reverse, ("counter", counter)
            ):
                if scope in ceilings:
                    net[scope] = net.get(scope, 0) + delta
        for scope in sorted(net):
            row = db.execute(
                "SELECT total FROM scope_totals WHERE scope = ?", (scope,)
            ).fetchone()
            total = int(row[0]) if row is not None else 0
            if total + net[scope] > ceilings[scope]:
                raise ScopeLimitExceeded(
                    f"scope {scope!r} would exceed its ceiling"
                )

    def _update_scope_totals(self, db, counter, delta):
        """Add ``delta`` to every metered scope that reaches ``counter``."""
        if not delta:
            return
        metered = self._scope_ceilings(db)
        if not metered:
            return
        _forward, reverse = self._cached_graph(db)
        ancestors = self._reachable_scopes(reverse, ("counter", counter))
        for scope in sorted(ancestors & metered.keys()):
            row = db.execute(
                "SELECT total FROM scope_totals WHERE scope = ?", (scope,)
            ).fetchone()
            if row is None:
                db.execute(
                    "INSERT INTO scope_totals VALUES (?, ?)",
                    (scope, str(delta)),
                )
            else:
                db.execute(
                    "UPDATE scope_totals SET total = ? WHERE scope = ?",
                    (str(int(row[0]) + delta), scope),
                )

    # ------------------------------------------------------------ archives

    @staticmethod
    def _validate_producer(producer):
        # Producer names follow the identifier rules but are capped at 32
        # characters and may never contain "/", since the producer owns every
        # token starting with its name plus a literal "/".
        if (
            type(producer) is not str
            or not producer
            or len(producer) > _MAX_PRODUCER_NAME
            or "/" in producer
            or "\0" in producer
        ):
            raise ValueError("invalid producer name")

    def _validate_archive_target(self, target):
        if isinstance(target, bytes) or not isinstance(
            target, (str, os.PathLike)
        ):
            raise ValueError(
                "archive target must be a path to a new local SQLite file"
            )
        if not str(target):
            raise ValueError(
                "archive target must be a path to a new local SQLite file"
            )
        try:
            absolute = Path(target).resolve(strict=False)
            hot_absolute = Path(self._path).resolve(strict=False)
        except (OSError, ValueError) as exc:
            raise ValueError("invalid archive target path") from exc
        if absolute == hot_absolute:
            raise ValueError("archive target must not be the hot database")
        try:
            if absolute.exists():
                raise ValueError("archive target already exists")
            if not absolute.parent.is_dir():
                raise ValueError(
                    "archive target directory does not exist"
                )
        except OSError as exc:
            raise ValueError("invalid archive target path") from exc
        return str(absolute)

    @staticmethod
    def _escape_like(text):
        return text.replace("!", "!!").replace("%", "!%").replace("_", "!_")

    def _producer_receipts(self, db, producer):
        """All receipts whose token starts with ``producer + "/"``.

        The match is a literal prefix, not a regex or a bare SQL wildcard:
        LIKE is used only with an escaped pattern so the token primary key can
        drive a range scan, and every row is re-checked in Python.
        """
        prefix = producer + "/"
        pattern = self._escape_like(prefix) + "%"
        rows = db.execute(
            "SELECT token, counter, delta, value FROM receipts "
            "WHERE token LIKE ? ESCAPE '!' ORDER BY token",
            (pattern,),
        ).fetchall()
        return [row for row in rows if row[0].startswith(prefix)]

    @staticmethod
    def _open_cold_ro(path):
        # A read-only URI connection can never write into a cold file.
        uri = Path(path).as_uri() + "?mode=ro"
        return sqlite3.connect(uri, uri=True, timeout=5, isolation_level=None)

    @staticmethod
    def _load_cold_meta(cold):
        tables = {
            row[0]
            for row in cold.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        if tables != {"cold_meta", "cold_receipts"}:
            raise ArchiveUnavailable(
                "cold archive has an unexpected table layout"
            )
        meta = dict(cold.execute("SELECT key, value FROM cold_meta"))
        for key in ("hot_id", "archive_id", "producer", "count"):
            if key not in meta:
                raise ArchiveUnavailable(
                    f"cold archive is missing its {key} marker"
                )
        return meta

    def _check_cold_identity(self, cold, entry):
        producer, _path, hot_id, archive_id = entry
        meta = self._load_cold_meta(cold)
        if (
            meta["hot_id"] != hot_id
            or meta["archive_id"] != archive_id
            or meta["producer"] != producer
        ):
            raise ArchiveUnavailable(
                "cold archive does not match its registry entry"
            )

    def _verify_cold_file(self, entry, expected_count):
        """Open the cold file read-only and prove it is a complete, matching
        archive before any hot routing change may commit."""
        producer, _path, _hot_id, _archive_id = entry
        prefix = producer + "/"
        try:
            with closing(self._open_cold_ro(entry[1])) as cold:
                self._check_cold_identity(cold, entry)
                meta = dict(cold.execute("SELECT key, value FROM cold_meta"))
                count = cold.execute(
                    "SELECT COUNT(*) FROM cold_receipts"
                ).fetchone()[0]
                if str(count) != meta["count"] or count != expected_count:
                    raise ArchiveUnavailable(
                        "cold archive receipt count does not match its marker"
                    )
                stray = cold.execute(
                    "SELECT COUNT(*) FROM cold_receipts "
                    "WHERE substr(token, 1, ?) <> ?",
                    (len(prefix), prefix),
                ).fetchone()[0]
                if stray:
                    raise ArchiveUnavailable(
                        "cold archive contains receipts of another producer"
                    )
        except ArchiveUnavailable:
            raise
        except (sqlite3.Error, OSError) as exc:
            raise ArchiveUnavailable(
                "cold archive cannot be opened or read"
            ) from exc

    def _cold_lookup(self, entry, token):
        """Return the stored ``(counter, delta, value)`` for a token routed to
        a retired producer's cold archive, or None when the archive is
        readable and definitely does not contain it."""
        try:
            with closing(self._open_cold_ro(entry[1])) as cold:
                self._check_cold_identity(cold, entry)
                return cold.execute(
                    "SELECT counter, delta, value FROM cold_receipts "
                    "WHERE token = ?",
                    (token,),
                ).fetchone()
        except ArchiveUnavailable:
            raise
        except (sqlite3.Error, OSError) as exc:
            raise ArchiveUnavailable(
                "cold archive cannot be opened or read"
            ) from exc

    def _cold_lookup_cached(self, entry, token, cache):
        """Variant keeping one verified read-only connection per producer for
        the duration of a backfill transaction."""
        producer = entry[0]
        held = cache.get(producer)
        if isinstance(held, ArchiveUnavailable):
            raise held
        if held is None:
            try:
                cold = self._open_cold_ro(entry[1])
                self._check_cold_identity(cold, entry)
            except ArchiveUnavailable as exc:
                cache[producer] = exc
                raise
            except (sqlite3.Error, OSError) as exc:
                failure = ArchiveUnavailable(
                    "cold archive cannot be opened or read"
                )
                cache[producer] = failure
                raise failure from exc
            cache[producer] = cold
        else:
            cold = held
        try:
            return cold.execute(
                "SELECT counter, delta, value FROM cold_receipts "
                "WHERE token = ?",
                (token,),
            ).fetchone()
        except sqlite3.Error as exc:
            raise ArchiveUnavailable(
                "cold archive cannot be opened or read"
            ) from exc

    def _retired_owner(self, db, token):
        """Return the registry entry of the retired producer that owns this
        token, or None when no archive route applies.

        Producer names cannot contain "/", so at most one prefix can match;
        the registry never holds more than 16 entries.
        """
        entries = db.execute(
            "SELECT producer, path, hot_id, archive_id "
            "FROM archive_registry ORDER BY producer"
        ).fetchall()
        for producer, path, hot_id, archive_id in entries:
            if token.startswith(producer + "/"):
                return producer, path, hot_id, archive_id
        return None

    def archive_receipts(self, producer, target, *, before_switch=None):
        """Move one retired producer's receipts out of the hot database into a
        caller-owned local SQLite cold archive.

        Returns the number of receipt rows moved (zero is a valid empty
        archive). On success the hot registry routes the producer's tokens to
        ``target`` and every archived row is deleted from the hot database in
        the same final transaction; counters, subscriptions and change
        sequence numbers are untouched.
        """
        self._validate_producer(producer)
        target_path = self._validate_archive_target(target)
        if before_switch is not None and not callable(before_switch):
            raise ValueError("before_switch must be callable")

        # Phase 1: a short write transaction validates the request against the
        # current routing and takes an ordered snapshot. It commits before any
        # cold-file work, so the hot write lock is never held while copying.
        with closing(self._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                archived = db.execute(
                    "SELECT 1 FROM archive_registry WHERE producer = ?",
                    (producer,),
                ).fetchone()
                if archived is not None:
                    raise ValueError("producer is already archived")
                producer_count = db.execute(
                    "SELECT COUNT(*) FROM archive_registry"
                ).fetchone()[0]
                if producer_count >= _MAX_ARCHIVE_PRODUCERS:
                    raise ValueError(
                        f"at most {_MAX_ARCHIVE_PRODUCERS} producers may be "
                        "archived per database"
                    )
                snapshot = self._producer_receipts(db, producer)
                if len(snapshot) > _MAX_ARCHIVE_ROWS:
                    raise ValueError(
                        f"at most {_MAX_ARCHIVE_ROWS} receipts may be archived "
                        "in one call"
                    )
                row = db.execute(
                    "SELECT value FROM archive_meta WHERE key = 'hot_id'"
                ).fetchone()
                if row is None:
                    # The stable identity of this hot database; generated once
                    # and reused by every later archive out of it.
                    hot_id = uuid.uuid4().hex
                    db.execute(
                        "INSERT INTO archive_meta VALUES ('hot_id', ?)",
                        (hot_id,),
                    )
                else:
                    hot_id = row[0]
                db.execute("COMMIT")
            except BaseException:
                db.execute("ROLLBACK")
                raise

        # Phase 2: build the complete cold file without any hot write lock,
        # then reopen it read-only to prove it is durable and readable. An
        # existing target is never opened for writing, hence never overwritten.
        archive_id = uuid.uuid4().hex
        entry = (producer, target_path, hot_id, archive_id)
        try:
            with closing(sqlite3.connect(target_path)) as cold, cold:
                cold.executescript("""
                    CREATE TABLE cold_meta(
                        key TEXT PRIMARY KEY, value TEXT NOT NULL
                    );
                    CREATE TABLE cold_receipts(
                        token TEXT PRIMARY KEY, counter TEXT NOT NULL,
                        delta INTEGER NOT NULL, value INTEGER NOT NULL
                    ) WITHOUT ROWID;
                """)
                cold.executemany(
                    "INSERT INTO cold_receipts VALUES (?, ?, ?, ?)",
                    snapshot,
                )
                cold.executemany(
                    "INSERT INTO cold_meta VALUES (?, ?)",
                    [
                        ("hot_id", hot_id),
                        ("archive_id", archive_id),
                        ("producer", producer),
                        ("count", str(len(snapshot))),
                    ],
                )
            self._verify_cold_file(entry, len(snapshot))
        except BaseException:
            # An unregistered cold file can never become authoritative; leave
            # it for the caller to remove and keep the hot database as the
            # sole source of truth.
            raise

        # Phase 3: the single switch-point hook. No hot write transaction is
        # open here, so other connections can keep writing while it runs.
        if before_switch is not None:
            before_switch()

        # Phase 4: the only remaining hot write transaction. Routing insertion
        # and receipt deletion commit together; any failure rolls both back.
        with closing(self._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                # Re-prove the cold file immediately before trusting it.
                self._verify_cold_file(entry, len(snapshot))
                archived = db.execute(
                    "SELECT 1 FROM archive_registry WHERE producer = ?",
                    (producer,),
                ).fetchone()
                if archived is not None:
                    raise ValueError("producer is already archived")
                producer_count = db.execute(
                    "SELECT COUNT(*) FROM archive_registry"
                ).fetchone()[0]
                if producer_count >= _MAX_ARCHIVE_PRODUCERS:
                    raise ValueError(
                        f"at most {_MAX_ARCHIVE_PRODUCERS} producers may be "
                        "archived per database"
                    )
                current = self._producer_receipts(db, producer)
                if current != snapshot:
                    # The producer wrote again after the first copy. Refuse
                    # without losing anything: it stays writable and the
                    # caller may retry against a fresh, empty target.
                    raise ArchiveChanged(
                        "producer committed new receipts during archiving"
                    )
                db.execute(
                    "INSERT INTO archive_registry "
                    "(producer, path, hot_id, archive_id) VALUES (?, ?, ?, ?)",
                    entry,
                )
                prefix = producer + "/"
                db.execute(
                    "DELETE FROM receipts WHERE token LIKE ? ESCAPE '!'",
                    (self._escape_like(prefix) + "%",),
                )
                db.execute("COMMIT")
            except BaseException:
                db.execute("ROLLBACK")
                raise
        return len(snapshot)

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
            entry = self._retired_owner(db, token)
            if entry is not None:
                # Retired producers can never write into the hot database:
                # exact retries replay from the cold archive, changed inputs
                # stay KeyConflict, and an archive that proves the token was
                # never used reports the producer as retired.
                cold_prior = self._cold_lookup(entry, token)
                if cold_prior is None:
                    raise ProducerRetired(
                        "producer is retired and the token was never used"
                    )
                if cold_prior[:2] != (counter, delta):
                    raise KeyConflict("token already used for another request")
                return Receipt(cold_prior[2])
            return self._commit_new(db, token, counter, delta)

    def _commit_new(
        self, db, token, counter, delta, check_reservations=True,
        check_scopes=True,
    ):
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
        # Group ceilings bind every genuinely committed counter change: a
        # plain write, a backfill step and a reservation start all pass here.
        if check_scopes:
            self._check_scope_limits(db, counter, delta)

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
        self._update_scope_totals(db, counter, delta)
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
            # Tokens absent from the hot database may still belong to a
            # retired producer: their receipts live in that producer's cold
            # archive, which is consulted read-only inside this transaction.
            # One verified connection per touched archive is reused for the
            # whole batch and closed whether it commits or rejects.
            cold_cache = {}
            try:
                cold_prior = {}
                for token in tokens:
                    if token in prior:
                        continue
                    entry = self._retired_owner(db, token)
                    if entry is not None:
                        cold_prior[token] = self._cold_lookup_cached(
                            entry, token, cold_cache
                        )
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
                        elif token in cold_prior:
                            archived = cold_prior[token]
                            if archived is None:
                                # A readable archive proving the token was
                                # never used blocks the whole batch without a
                                # hot write.
                                raise ProducerRetired(
                                    "producer is retired and the token was "
                                    "never used"
                                )
                            p_counter, p_delta, p_value = archived
                            if (p_counter, p_delta) != (counter, delta):
                                raise KeyConflict(
                                    "token already used for another request"
                                )
                            replay[token] = Receipt(p_value)
                            marked.append((token, counter, delta, None))
                        else:
                            marked.append((token, counter, delta, "new"))
                    marked_lanes.append(marked)
            finally:
                for held in cold_cache.values():
                    if not isinstance(held, ArchiveUnavailable):
                        held.close()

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
            # Group ceilings apply to the committed end state only: the
            # uncommitted intermediate values of the chosen interleaving are
            # never constrained by them. Per-step bounds were already enforced
            # while choosing the order above.
            self._check_batch_scope_limits(
                db,
                {counter: final_values[counter] - values[counter]
                 for counter in counters},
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
                        db, token, counter, delta, check_reservations=False,
                        check_scopes=False,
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
            entry = self._retired_owner(db, token)
            if entry is not None:
                # A retired producer's token can never start a new slot, even
                # against a still-pending reservation. Exact retries replay
                # the original pool from the reservation row and the original
                # receipt from the cold archive; unknown tokens raise
                # ProducerRetired once the archive proves they were never used.
                cold_prior = self._cold_lookup(entry, token)
                if cold_prior is None:
                    raise ProducerRetired(
                        "producer is retired and the token was never used"
                    )
                if (
                    row is not None
                    and row[0] == "started"
                    and row[1] == token
                ):
                    return row[2], Receipt(cold_prior[2])
                raise KeyConflict("token already used for another request")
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

    # ------------------------------------------------------------ meters

    @staticmethod
    def _meter_int(value, *, minimum, maximum, name):
        if type(value) is not int or not (minimum <= value <= maximum):
            raise ValueError(
                f"{name} must be an integer in {minimum}..{maximum}"
            )

    @staticmethod
    def _validate_meter_token(token):
        # Meter tokens share the database-wide receipt namespace but follow a
        # narrower spelling: 1..96 ASCII letters, digits, underscores or
        # hyphens, never a producer archive prefix.
        if (
            type(token) is not str
            or not 1 <= len(token) <= 96
            or any(ch not in _METER_TOKEN_CHARS for ch in token)
        ):
            raise ValueError(
                "meter token must be 1..96 ASCII letters, digits, '_' or '-'"
            )

    def _get_meter(self, db, name):
        row = db.execute(
            "SELECT name, counter, modulus, max_gap, base_tick, base_reading, "
            "last_token, last_tick, last_value, buffered "
            "FROM meters WHERE name = ?",
            (name,),
        ).fetchone()
        if row is None:
            raise ValueError(f"unknown meter {name!r}")
        return row

    def _recompute_block(self, db, device, block, modulus, max_gap):
        """Rebuild one block summary from its raw samples.

        A block stores only its own internal facts (first/last sample, the sum
        of internal pair deltas and internal gaps), so inserting or deleting a
        sample invalidates exactly one block and never rewrites later blocks.
        Edges crossing block boundaries are evaluated while stitching blocks.
        """
        lo = block * _METER_BLOCK_SIZE
        hi = lo + _METER_BLOCK_SIZE
        raw = db.execute(
            "SELECT tick, reading FROM meter_samples "
            "WHERE device = ? AND tick >= ? AND tick < ? ORDER BY tick",
            (device, lo, hi),
        ).fetchall()
        if not raw:
            db.execute(
                "DELETE FROM meter_blocks WHERE device = ? AND block = ?",
                (device, block),
            )
            return
        delta_sum = 0
        gaps = 0
        for (tick_a, read_a), (tick_b, read_b) in zip(raw, raw[1:]):
            if tick_b - tick_a > max_gap:
                gaps += 1
            delta_sum += (read_b - read_a) % modulus
        db.execute(
            "INSERT INTO meter_blocks VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(device, block) DO UPDATE SET "
            "first_tick = excluded.first_tick, "
            "last_tick = excluded.last_tick, "
            "first_reading = excluded.first_reading, "
            "last_reading = excluded.last_reading, "
            "delta_sum = excluded.delta_sum, gaps = excluded.gaps",
            (
                device, block, raw[0][0], raw[-1][0],
                raw[0][1], raw[-1][1], delta_sum, gaps,
            ),
        )

    def _meter_window(
        self, db, device, base_tick, base_reading, through, modulus, max_gap
    ):
        """Return ``(usage, gap_count)`` for every sample in
        ``(base_tick, through]`` against the baseline reading.

        Samples are ordered by tick; each adjacent pair contributes
        ``(later - earlier) % modulus`` and counts a gap when the pair is more
        than ``max_gap`` ticks apart. Partial blocks at both ends are read as
        raw rows; whole blocks in between contribute their stored summaries
        plus one boundary edge each, so the cost never grows with history
        outside the queried range.
        """
        size = _METER_BLOCK_SIZE
        usage = 0
        gaps = 0
        prev_tick, prev_reading = base_tick, base_reading

        def eat(raw_rows):
            nonlocal usage, gaps, prev_tick, prev_reading
            for tick, reading in raw_rows:
                if tick - prev_tick > max_gap:
                    gaps += 1
                usage += (reading - prev_reading) % modulus
                prev_tick, prev_reading = tick, reading

        base_block = base_tick // size
        through_block = through // size
        if base_block == through_block:
            eat(db.execute(
                "SELECT tick, reading FROM meter_samples "
                "WHERE device = ? AND tick > ? AND tick <= ? ORDER BY tick",
                (device, base_tick, through),
            ).fetchall())
            return usage, gaps

        # Tail of the block holding the baseline sample.
        eat(db.execute(
            "SELECT tick, reading FROM meter_samples "
            "WHERE device = ? AND tick > ? AND tick < ? ORDER BY tick",
            (device, base_tick, (base_block + 1) * size),
        ).fetchall())
        # Whole blocks strictly between the two endpoint blocks.
        blocks = db.execute(
            "SELECT first_tick, last_tick, first_reading, last_reading, "
            "delta_sum, gaps FROM meter_blocks "
            "WHERE device = ? AND block > ? AND block < ? ORDER BY block",
            (device, base_block, through_block),
        ).fetchall()
        for first_tick, last_tick, first_reading, last_reading, delta_sum, \
                block_gaps in blocks:
            # The edge from the previous block's last sample into this block's
            # first sample is not part of either block's internal summary.
            if first_tick - prev_tick > max_gap:
                gaps += 1
            usage += (first_reading - prev_reading) % modulus
            usage += delta_sum
            gaps += block_gaps
            prev_tick, prev_reading = last_tick, last_reading
        # Head of the block holding ``through``, starting from its first sample.
        eat(db.execute(
            "SELECT tick, reading FROM meter_samples "
            "WHERE device = ? AND tick >= ? AND tick <= ? ORDER BY tick",
            (device, through_block * size, through),
        ).fetchall())
        return usage, gaps

    def register_meter(self, name, counter, modulus, max_gap, tick, reading):
        """Register a wrapping hardware register as a named settlement meter.

        The first ``(tick, reading)`` pair becomes the settlement baseline;
        registering never changes any counter. Returns ``None``.
        """
        _identifier(name)
        _identifier(counter)
        self._meter_int(
            modulus, minimum=_MIN_MODULUS, maximum=_MAX_MODULUS, name="modulus"
        )
        self._meter_int(
            max_gap, minimum=1, maximum=_MAX_METER_GAP, name="max_gap"
        )
        self._meter_int(tick, minimum=0, maximum=_MAX_TICK, name="tick")
        self._meter_int(
            reading, minimum=0, maximum=modulus - 1, name="reading"
        )
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if self._txn_hook is not None:
                self._txn_hook(db)
            count = db.execute(
                "SELECT COUNT(*) FROM meters"
            ).fetchone()[0]
            if count >= _MAX_METERS:
                raise ValueError(
                    f"at most {_MAX_METERS} meters may be registered per "
                    "database"
                )
            duplicate = db.execute(
                "SELECT 1 FROM meters WHERE name = ?", (name,)
            ).fetchone()
            if duplicate is not None:
                raise ValueError(f"meter {name!r} is already registered")
            db.execute(
                "INSERT INTO meters(name, counter, modulus, max_gap, "
                "base_tick, base_reading) VALUES (?, ?, ?, ?, ?, ?)",
                (name, counter, modulus, max_gap, tick, reading),
            )

    def record_meter_samples(self, name, samples):
        """Buffer raw register samples for later settlement.

        Every row of the batch is validated before anything is written, so a
        rejected batch leaves the buffer exactly as it was. Returns the number
        of newly stored points (identical retries are accepted but add none).
        """
        _identifier(name)
        if not isinstance(samples, (list, tuple)) or not (
            1 <= len(samples) <= _MAX_METER_BATCH
        ):
            raise ValueError(
                "samples must be a list or tuple of 1 to "
                f"{_MAX_METER_BATCH} (tick, reading) pairs"
            )
        parsed = []
        ticks = set()
        with closing(self._connect()) as probe:
            meter = self._get_meter(probe, name)
        modulus = meter[2]
        base_tick = meter[4]
        for sample in samples:
            if not isinstance(sample, (list, tuple)) or len(sample) != 2:
                raise ValueError("each sample must be a (tick, reading) pair")
            tick, reading = sample
            self._meter_int(
                tick, minimum=0, maximum=_MAX_TICK, name="tick"
            )
            self._meter_int(
                reading, minimum=0, maximum=modulus - 1, name="reading"
            )
            if tick in ticks:
                raise ValueError("duplicate tick within one batch")
            ticks.add(tick)
            if tick <= base_tick:
                # Baseline ticks are closed forever; the exact last-settlement
                # retry is handled only by settle_meter, never by this buffer.
                raise MeterSealed(
                    "tick is at or before the meter settlement baseline"
                )
            parsed.append((tick, reading))

        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if self._txn_hook is not None:
                self._txn_hook(db)
            meter = self._get_meter(db, name)
            modulus = meter[2]
            max_gap = meter[3]
            base_tick = meter[4]
            buffered = meter[9]
            # Recheck inside the lock: another connection may have advanced
            # the baseline while this batch was being prepared.
            for tick, _reading in parsed:
                if tick <= base_tick:
                    raise MeterSealed(
                        "tick is at or before the meter settlement baseline"
                    )
            # One primary-key lookup per row (at most 256) keeps the cost
            # independent of the buffer's total size.
            additions = []
            for tick, reading in parsed:
                row = db.execute(
                    "SELECT reading FROM meter_samples "
                    "WHERE device = ? AND tick = ?",
                    (name, tick),
                ).fetchone()
                if row is not None:
                    if row[0] != reading:
                        raise MeterSampleConflict(
                            "tick already stored with a different reading"
                        )
                    continue
                additions.append((tick, reading))
            if buffered + len(additions) > _MAX_METER_SAMPLES:
                raise MeterBufferFull(
                    f"a meter holds at most {_MAX_METER_SAMPLES} unsettled "
                    "samples"
                )
            if additions:
                db.executemany(
                    "INSERT INTO meter_samples(device, tick, reading) "
                    "VALUES (?, ?, ?)",
                    [(name, tick, reading) for tick, reading in additions],
                )
                db.execute(
                    "UPDATE meters SET buffered = buffered + ? WHERE name = ?",
                    (len(additions), name),
                )
                touched = {tick // _METER_BLOCK_SIZE for tick, _ in additions}
                # Recompute inside the write transaction; the per-block scan is
                # bounded by the block size, not by the buffer size.
                for block in touched:
                    self._recompute_block(
                        db, name, block, modulus, max_gap
                    )
            return len(additions)

    def meter_usage(self, name, through):
        """Preview the usage from the current baseline through ``through``."""
        _identifier(name)
        self._meter_int(
            through, minimum=0, maximum=_MAX_TICK, name="through"
        )
        with closing(self._connect()) as db:
            db.execute("BEGIN")
            try:
                meter = self._get_meter(db, name)
                modulus = meter[2]
                max_gap = meter[3]
                base_tick = meter[4]
                base_reading = meter[5]
                if through <= base_tick:
                    raise MeterSealed(
                        "through is at or before the settlement baseline"
                    )
                target = db.execute(
                    "SELECT reading FROM meter_samples "
                    "WHERE device = ? AND tick = ?",
                    (name, through),
                ).fetchone()
                if target is None:
                    raise ValueError(
                        "through does not match a received sample tick"
                    )
                usage, gaps = self._meter_window(
                    db, name, base_tick, base_reading, through,
                    modulus, max_gap,
                )
                if gaps:
                    raise MeterGap(
                        "a sample pair exceeds the meter's max gap"
                    )
                return usage
            finally:
                db.execute("COMMIT")

    def settle_meter(self, name, through, token):
        """Settle one meter segment into its registered counter.

        The usage from the baseline through ``through`` is applied as one
        ordinary counted write under the existing bounds, reservation, scope
        and feed rules, and the baseline only advances when that write
        commits. Every state change is one transaction, so interleaved
        connections can neither double-post nor lose samples.
        """
        _identifier(name)
        self._meter_int(
            through, minimum=0, maximum=_MAX_TICK, name="through"
        )
        self._validate_meter_token(token)
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if self._txn_hook is not None:
                self._txn_hook(db)
            meter = self._get_meter(db, name)
            (_meter_name, counter, modulus, max_gap, base_tick,
             base_reading, last_token, last_tick, last_value,
             _buffered) = meter

            # The most recent successful settlement's exact retry wins over
            # every other check, including the now-closed baseline tick.
            if (
                token == last_token
                and through == last_tick
            ):
                return Receipt(last_value)
            # Any other already-spent token is a conflict, including this
            # meter's older settlement tokens, which are not retained for
            # retry. Tokens share the database-wide receipt namespace.
            spent = db.execute(
                "SELECT 1 FROM receipts WHERE token = ?", (token,)
            ).fetchone()
            if spent is not None:
                raise KeyConflict(
                    "token already used for another request"
                )
            if through <= base_tick:
                raise MeterSealed(
                    "through is at or before the settlement baseline"
                )
            target = db.execute(
                "SELECT reading FROM meter_samples "
                "WHERE device = ? AND tick = ?",
                (name, through),
            ).fetchone()
            if target is None:
                raise ValueError(
                    "through does not match a received sample tick"
                )
            through_reading = target[0]
            usage, gaps = self._meter_window(
                db, name, base_tick, base_reading, through,
                modulus, max_gap,
            )
            if gaps:
                raise MeterGap(
                    "a sample pair exceeds the meter's max gap"
                )
            # A zero-usage segment is still a posted write with its own
            # receipt, sequence number and feed delivery.
            receipt = self._commit_new(db, token, counter, usage)

            # The write is durable inside this same transaction: advance the
            # baseline, drop the settled samples and refresh the maintained
            # buffer count. Samples later than ``through`` stay buffered.
            db.execute(
                "UPDATE meters SET base_tick = ?, base_reading = ?, "
                "last_token = ?, last_tick = ?, last_value = ? WHERE name = ?",
                (through, through_reading, token, through, receipt.value,
                 name),
            )
            cursor = db.execute(
                "DELETE FROM meter_samples WHERE device = ? AND tick <= ?",
                (name, through),
            )
            db.execute(
                "UPDATE meters SET buffered = MAX(buffered - ?, 0) "
                "WHERE name = ?",
                (cursor.rowcount, name),
            )
            # Every block strictly below ``through``'s block is now empty and
            # its summary can be dropped outright; the block holding through
            # may still contain later samples and is rebuilt from raw rows.
            # Blocks above it never lost a row.
            last_settled_block = through // _METER_BLOCK_SIZE
            db.execute(
                "DELETE FROM meter_blocks WHERE device = ? AND block < ?",
                (name, last_settled_block),
            )
            self._recompute_block(
                db, name, last_settled_block, modulus, max_gap
            )
            return receipt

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
