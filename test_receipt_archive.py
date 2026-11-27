"""Acceptance tests for local SQLite receipt archiving.

Covers ``Intake.archive_receipts`` and the routing of retired producers:
validation and caps, cold-archive replay / KeyConflict / ProducerRetired /
ArchiveUnavailable semantics, reservations and backfills against the cold
store, the non-blocking ``before_switch`` hook, ArchiveChanged recovery,
subprocess crash and final-switch fault injection, all without fixed sleeps.
"""
import os
import sqlite3
import subprocess
import sys
import threading
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from intake import (
    ArchiveChanged,
    ArchiveUnavailable,
    Intake,
    KeyConflict,
    ProducerRetired,
    Receipt,
)


CHILD_HOOK_EXIT = r"""
import sys
sys.path.insert(0, sys.argv[1])
from intake import Intake

hot, target, producer = sys.argv[2], sys.argv[3], sys.argv[4]
store = Intake(hot)
def die():
    os = __import__("os")
    os._exit(7)
store.archive_receipts(producer, target, before_switch=die)
raise SystemExit("archive should not have returned")
"""


class ArchiveValidationTest(TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.path = Path(self.tmp.name) / "hot.sqlite"
        self.store = Intake(self.path)

    def tearDown(self):
        self.tmp.cleanup()

    def test_producer_name_rules(self):
        target = Path(self.tmp.name) / "a.sqlite"
        for bad in ("", "a/b", "a" * 33, 1, None, b"ab", "a\0"):
            with self.assertRaises(ValueError):
                self.store.archive_receipts(bad, target)
        # The rejected calls never create their targets or route anything.
        self.assertEqual(
            list(Path(self.tmp.name).glob("a.sqlite*")), []
        )
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(
                db.execute("SELECT COUNT(*) FROM archive_registry")
                .fetchone()[0],
                0,
            )

    def test_target_must_be_a_missing_local_file(self):
        self.store.apply("old/z", "x", 1)
        for bad in (
            self.path,                       # the hot database itself
            "",                              # empty path
            b"bytes.sqlite",                 # bytes are not accepted
            42,
            None,
            Path(self.tmp.name) / "missing-dir" / "c.sqlite",
        ):
            with self.assertRaises(ValueError):
                self.store.archive_receipts("old", bad)
        existing = Path(self.tmp.name) / "exists.sqlite"
        existing.write_text("marker")
        with self.assertRaises(ValueError):
            self.store.archive_receipts("old", existing)
        # An existing target is never overwritten.
        self.assertEqual(existing.read_text(), "marker")

    def test_each_producer_archives_once(self):
        self.store.apply("p/t", "x", 1)
        first = Path(self.tmp.name) / "one.sqlite"
        second = Path(self.tmp.name) / "two.sqlite"
        self.assertEqual(self.store.archive_receipts("p", first), 1)
        with self.assertRaises(ValueError):
            self.store.archive_receipts("p", second)
        # The second target was not touched.
        self.assertFalse(second.exists())

    def test_sixteen_producer_cap(self):
        for index in range(16):
            producer = f"p{index:02d}"
            self.store.apply(f"{producer}/t", "x", 1)
            self.assertEqual(
                self.store.archive_receipts(
                    producer, Path(self.tmp.name) / f"{producer}.sqlite"
                ),
                1,
            )
        target = Path(self.tmp.name) / "overflow.sqlite"
        with self.assertRaises(ValueError):
            self.store.archive_receipts("overflow", target)
        self.assertFalse(target.exists())

    def test_sixteen_producer_cap_counts_rows_already_registered(self):
        # A registry with sixteen entries must reject even an empty archive.
        with closing(sqlite3.connect(self.path)) as db, db:
            db.executemany(
                "INSERT INTO archive_registry VALUES (?, ?, ?, ?)",
                [
                    (f"p{i}", f"/tmp/{i}.sqlite", "h", f"a{i}")
                    for i in range(16)
                ],
            )
        with self.assertRaises(ValueError):
            self.store.archive_receipts(
                "late", Path(self.tmp.name) / "late.sqlite"
            )

    def test_batch_limit_is_4096(self):
        for index in range(4097):
            self.store.apply(f"old/t{index}", "x", 1)
        target = Path(self.tmp.name) / "big.sqlite"
        with self.assertRaises(ValueError):
            self.store.archive_receipts("old", target)
        self.assertFalse(target.exists())
        # Nothing was routed or deleted by the rejected call.
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(
                db.execute(
                    "SELECT COUNT(*) FROM receipts WHERE token LIKE 'old/%'"
                ).fetchone()[0],
                4097,
            )

    def test_empty_archive_is_allowed_and_returns_zero(self):
        target = Path(self.tmp.name) / "empty.sqlite"
        self.assertEqual(self.store.archive_receipts("quiet", target), 0)
        self.assertTrue(target.exists())
        with closing(sqlite3.connect(target)) as cold:
            self.assertEqual(
                cold.execute("SELECT COUNT(*) FROM cold_receipts")
                .fetchone()[0],
                0,
            )
            self.assertEqual(
                dict(cold.execute("SELECT key, value FROM cold_meta"))[
                    "producer"
                ],
                "quiet",
            )
        # The empty archive still routes: unknown tokens are retired, not new.
        with self.assertRaises(ProducerRetired):
            self.store.apply("quiet/first", "x", 1)

    def test_before_switch_must_be_callable(self):
        with self.assertRaises(ValueError):
            self.store.archive_receipts(
                "old", Path(self.tmp.name) / "x.sqlite",
                before_switch="not callable",
            )


class ArchiveRoutingTest(TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.path = Path(self.tmp.name) / "hot.sqlite"
        self.cold_path = Path(self.tmp.name) / "old.sqlite"
        self.store = Intake(self.path)

    def tearDown(self):
        self.tmp.cleanup()

    def _archive(self, producer="old", target=None, hook=None):
        return self.store.archive_receipts(
            producer,
            target if target is not None else self.cold_path,
            before_switch=hook,
        )

    def test_archive_moves_rows_and_preserves_original_identity(self):
        self.store.apply("old/z", "x", 5)
        self.store.apply("old/y", "x", 2)
        self.store.apply("live/a", "x", 3)
        self.assertEqual(self._archive(), 2)

        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(
                db.execute(
                    "SELECT COUNT(*) FROM receipts WHERE token LIKE 'old/%'"
                ).fetchone()[0],
                0,
            )
            rows = db.execute(
                "SELECT token, counter, delta, value FROM receipts "
                "ORDER BY token"
            ).fetchall()
            self.assertEqual(rows, [("live/a", "x", 3, 10)])
            registry = db.execute(
                "SELECT producer, hot_id, archive_id FROM archive_registry"
            ).fetchone()
            self.assertEqual(registry[0], "old")
        with closing(sqlite3.connect(self.cold_path)) as cold:
            self.assertEqual(
                cold.execute(
                    "SELECT token, counter, delta, value FROM cold_receipts "
                    "ORDER BY token"
                ).fetchall(),
                [("old/y", "x", 2, 7), ("old/z", "x", 5, 5)],
            )
            meta = dict(cold.execute("SELECT key, value FROM cold_meta"))
            self.assertEqual(meta["producer"], "old")
            self.assertEqual(meta["count"], "2")
            # A cold archive stores only receipts, never counters or feed
            # state: it is not a counter backup.
            tables = {
                row[0]
                for row in cold.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                )
            }
            self.assertEqual(tables, {"cold_meta", "cold_receipts"})

    def test_reopen_keeps_routing_and_original_receipts(self):
        self.store.apply("old/z", "x", 5)
        self.assertEqual(self._archive(), 1)
        reopened = Intake(self.path)
        self.assertEqual(reopened.apply("old/z", "x", 5), Receipt(5))
        with self.assertRaises(KeyConflict):
            reopened.apply("old/z", "x", 6)
        with self.assertRaises(ProducerRetired):
            reopened.apply("old/never", "x", 1)
        # Other producers are completely unaffected.
        self.assertEqual(reopened.apply("live/a", "x", 2), Receipt(7))
        self.assertEqual(reopened.value("x"), 7)

    def test_exact_retry_conflict_unknown_and_missing_archive_differ(self):
        self.store.apply("old/z", "x", 5)
        self.store.apply("old/q", "x", -2)
        self.assertEqual(self._archive(), 2)

        self.assertEqual(self.store.apply("old/z", "x", 5), Receipt(5))
        with self.assertRaises(KeyConflict):
            self.store.apply("old/z", "y", 5)
        with self.assertRaises(KeyConflict):
            self.store.apply("old/q", "x", 5)
        with self.assertRaises(ProducerRetired):
            self.store.apply("old/unused", "x", 1)

        hidden = Path(self.tmp.name) / "moved-away"
        os.rename(self.cold_path, hidden)
        # A missing archive is an availability failure, never a "not found".
        with self.assertRaises(ArchiveUnavailable):
            self.store.apply("old/z", "x", 5)
        with self.assertRaises(ArchiveUnavailable):
            self.store.apply("old/unused", "x", 1)
        # Only the retired producer is blocked.
        self.assertEqual(self.store.apply("live/b", "x", 4), Receipt(7))
        # Restoring the file makes the original receipts readable again.
        os.rename(hidden, self.cold_path)
        self.assertEqual(self.store.apply("old/z", "x", 5), Receipt(5))
        with self.assertRaises(ProducerRetired):
            self.store.apply("old/unused", "x", 1)

    def test_corrupt_or_foreign_archives_raise_archive_unavailable(self):
        self.store.apply("old/z", "x", 5)
        self.assertEqual(self._archive(), 1)

        def replace_with(builder):
            self.cold_path.unlink()
            with closing(sqlite3.connect(self.cold_path)) as db, db:
                builder(db)

        # Wrong hot_id marker (e.g. a file copied from another hot database).
        def foreign_hot(db):
            db.executescript(
                "CREATE TABLE cold_meta(key TEXT PRIMARY KEY, value TEXT);"
                "CREATE TABLE cold_receipts(token TEXT PRIMARY KEY, "
                "counter TEXT, delta INTEGER, value INTEGER) WITHOUT ROWID;"
            )
            db.executemany(
                "INSERT INTO cold_meta VALUES (?, ?)",
                [
                    ("hot_id", "someone-else"),
                    ("archive_id", "a"),
                    ("producer", "old"),
                    ("count", "0"),
                ],
            )

        replace_with(foreign_hot)
        with self.assertRaises(ArchiveUnavailable):
            self.store.apply("old/z", "x", 5)

        # Swapped archive claiming another producer but replaying this hot
        # database's own identity markers.
        registry = self._registry_row()
        hot_id = registry[2]
        archive_id = registry[3]

        def swapped(db):
            db.executescript(
                "CREATE TABLE cold_meta(key TEXT PRIMARY KEY, value TEXT);"
                "CREATE TABLE cold_receipts(token TEXT PRIMARY KEY, "
                "counter TEXT, delta INTEGER, value INTEGER) WITHOUT ROWID;"
            )
            db.executemany(
                "INSERT INTO cold_meta VALUES (?, ?)",
                [
                    ("hot_id", hot_id),
                    ("archive_id", archive_id),
                    ("producer", "intruder"),
                    ("count", "0"),
                ],
            )

        replace_with(swapped)
        with self.assertRaises(ArchiveUnavailable):
            self.store.apply("old/z", "x", 5)

        # A file that is not a SQLite database at all.
        self.cold_path.write_text("definitely not sqlite")
        with self.assertRaises(ArchiveUnavailable):
            self.store.apply("old/z", "x", 5)

        # Live producers keep working through every cold failure.
        self.assertEqual(self.store.apply("live/c", "x", 1), Receipt(6))

    def _registry_row(self):
        with closing(sqlite3.connect(self.path)) as db:
            return db.execute(
                "SELECT producer, path, hot_id, archive_id "
                "FROM archive_registry WHERE producer = 'old'"
            ).fetchone()

    def test_archive_changes_no_counters_or_sequence_numbers(self):
        self.store.enable_feed(8)
        self.store.subscribe("audit")
        self.store.apply("old/z", "x", 2)
        self.store.apply("live/a", "x", 3)
        head_before = self._head()
        value_before = self.store.value("x")
        self.assertEqual(self._archive(), 1)
        self.assertEqual(self.store.value("x"), value_before)
        self.assertEqual(self._head(), head_before)
        # The next live write takes the very next sequence number.
        self.store.apply("live/b", "x", 1)
        self.assertEqual(self._head(), head_before + 1)

    def _head(self):
        with closing(sqlite3.connect(self.path)) as db:
            return db.execute(
                "SELECT value FROM feed_meta WHERE key = 'head'"
            ).fetchone()[0]

    def test_literal_prefix_is_not_sql_wildcard_matching(self):
        # "%" and "_" in a producer name are literal characters, and only the
        # exact name + "/" prefix belongs to the producer.
        self.store.apply("100%/t", "x", 1)
        self.store.apply("1000/t", "x", 1)
        self.store.apply("100x/t", "x", 1)
        target = Path(self.tmp.name) / "literal.sqlite"
        self.assertEqual(self.store.archive_receipts("100%", target), 1)
        with closing(sqlite3.connect(target)) as cold:
            self.assertEqual(
                cold.execute(
                    "SELECT token FROM cold_receipts"
                ).fetchall(),
                [("100%/t",)],
            )
        self.assertEqual(self.store.apply("100%/t", "x", 1), Receipt(1))
        with self.assertRaises(ProducerRetired):
            self.store.apply("100%/new", "x", 1)
        # Similarly named, but non-matching producers stay fully writable.
        self.assertEqual(self.store.apply("1000/t", "x", 1), Receipt(2))
        self.assertEqual(self.store.apply("100x/t", "x", 1), Receipt(3))

    def test_multiple_archived_producers_route_independently(self):
        self.store.apply("alpha/t", "x", 1)
        self.store.apply("beta/t", "x", 2)
        alpha = Path(self.tmp.name) / "alpha.sqlite"
        beta = Path(self.tmp.name) / "beta.sqlite"
        self.assertEqual(self.store.archive_receipts("alpha", alpha), 1)
        self.assertEqual(self.store.archive_receipts("beta", beta), 1)
        self.assertEqual(self.store.apply("alpha/t", "x", 1), Receipt(1))
        self.assertEqual(self.store.apply("beta/t", "x", 2), Receipt(3))
        with self.assertRaises(ProducerRetired):
            self.store.apply("alpha/n", "x", 1)
        with self.assertRaises(ProducerRetired):
            self.store.apply("beta/n", "x", 1)
        alpha.unlink()
        with self.assertRaises(ArchiveUnavailable):
            self.store.apply("alpha/t", "x", 1)
        # Beta's own archive still answers.
        self.assertEqual(self.store.apply("beta/t", "x", 2), Receipt(3))


class ReservationArchiveTest(TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.path = Path(self.tmp.name) / "hot.sqlite"
        self.cold_path = Path(self.tmp.name) / "old.sqlite"
        self.store = Intake(self.path)
        self.store.set_bounds("pool-a", 0, 4)
        self.store.set_bounds("pool-b", 0, 4)

    def tearDown(self):
        self.tmp.cleanup()

    def test_started_reservation_replays_from_cold_archive(self):
        rid = self.store.reserve_slots(["pool-a", "pool-b"])
        pool, receipt = self.store.start_reserved(rid, "old/task")
        self.assertEqual(receipt, Receipt(1))
        # A second reservation must keep working after the producer retires.
        rid_two = self.store.reserve_slots(["pool-b"])
        self.assertEqual(
            self.store.archive_receipts("old", self.cold_path), 1
        )

        reopened = Intake(self.path)
        # Exact retry: original reservation number, original pool, original
        # receipt, no new counter movement.
        again_pool, again = reopened.start_reserved(rid, "old/task")
        self.assertEqual(again_pool, pool)
        self.assertEqual(again, receipt)
        self.assertEqual(reopened.value(pool), 1)
        # The same token against another reservation number is a conflict,
        # not a retry.
        with self.assertRaises(KeyConflict):
            reopened.start_reserved(rid_two, "old/task")
        # A never-used token of the retired producer cannot start a slot.
        with self.assertRaises(ProducerRetired):
            reopened.start_reserved(rid_two, "old/brand-new")
        # The still-pending reservation remains usable by a live producer.
        live_pool, live_receipt = reopened.start_reserved(
            rid_two, "live/task"
        )
        self.assertEqual(live_pool, "pool-b")
        self.assertEqual(live_receipt, Receipt(1))

    def test_missing_archive_blocks_retired_start_without_writing(self):
        rid = self.store.reserve_slots(["pool-a"])
        self.store.start_reserved(rid, "old/task")
        self.store.archive_receipts("old", self.cold_path)
        self.cold_path.unlink()
        with self.assertRaises(ArchiveUnavailable):
            self.store.start_reserved(rid, "old/task")
        with self.assertRaises(ArchiveUnavailable):
            self.store.start_reserved(rid, "old/new")
        self.assertEqual(self.store.value("pool-a"), 1)


class BackfillArchiveTest(TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.path = Path(self.tmp.name) / "hot.sqlite"
        self.cold_path = Path(self.tmp.name) / "old.sqlite"
        self.store = Intake(self.path)

    def tearDown(self):
        self.tmp.cleanup()

    def test_mixed_backfill_reuses_cold_receipts_and_commits_live_rows(self):
        self.store.set_bounds("x", -10, 10)
        self.store.apply("old/one", "x", 2)
        self.store.apply("old/two", "x", 3)
        self.assertEqual(self.store.value("x"), 5)
        self.store.archive_receipts("old", self.cold_path)

        results = self.store.apply_backfill([
            [("old/one", "x", 2), ("live/new", "x", 4)],
            [("old/two", "x", 3)],
        ])
        self.assertEqual(
            dict(results),
            {
                "old/one": Receipt(2),
                "old/two": Receipt(5),
                "live/new": Receipt(9),
            },
        )
        # Cold replays did not recount; only the live row moved the counter.
        self.assertEqual(self.store.value("x"), 9)
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(
                db.execute(
                    "SELECT COUNT(*) FROM receipts WHERE token LIKE 'old/%'"
                ).fetchone()[0],
                0,
            )
            self.assertEqual(
                db.execute(
                    "SELECT value FROM receipts WHERE token = 'live/new'"
                ).fetchone()[0],
                9,
            )

    def test_backfill_conflict_against_cold_archive_commits_nothing(self):
        self.store.apply("old/one", "x", 2)
        self.store.archive_receipts("old", self.cold_path)
        with self.assertRaises(KeyConflict):
            self.store.apply_backfill(
                [[("old/one", "x", 99), ("live/new", "x", 1)]]
            )
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(
                db.execute("SELECT COUNT(*) FROM receipts").fetchone()[0], 0
            )
        self.assertEqual(self.store.value("x"), 2)

    def test_backfill_unknown_retired_token_and_missing_archive(self):
        self.store.apply("old/one", "x", 2)
        self.store.archive_receipts("old", self.cold_path)
        with self.assertRaises(ProducerRetired):
            self.store.apply_backfill([[("old/ghost", "x", 1)]])
        self.cold_path.unlink()
        with self.assertRaises(ArchiveUnavailable):
            self.store.apply_backfill(
                [[("old/one", "x", 2), ("live/new", "x", 1)]]
            )
        # The live row of the rejected batch was not committed.
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(
                db.execute(
                    "SELECT COUNT(*) FROM receipts WHERE token = 'live/new'"
                ).fetchone()[0],
                0,
            )


class ArchiveSwitchConcurrencyTest(TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.path = Path(self.tmp.name) / "hot.sqlite"
        self.cold_path = Path(self.tmp.name) / "old.sqlite"
        self.store = Intake(self.path)
        self.store.apply("old/z", "x", 5)

    def tearDown(self):
        self.tmp.cleanup()

    def _make_hook(self, actions):
        reached = threading.Event()
        calls = []

        def hook():
            calls.append(1)
            reached.set()
            actions()

        hook.reached = reached
        hook.calls = calls
        return hook

    def test_other_producers_write_freely_while_hook_parks(self):
        def write_live():
            other = Intake(self.path)
            self.assertEqual(other.apply("live/a", "x", 1), Receipt(6))

        hook = self._make_hook(write_live)
        moved = self.store.archive_receipts(
            "old", self.cold_path, before_switch=hook
        )
        self.assertTrue(hook.reached.is_set())
        self.assertEqual(hook.calls, [1])
        self.assertEqual(moved, 1)
        # Control outcome: no producer receipts changed, so the archive
        # succeeds on the first attempt and routes correctly after reopen.
        reopened = Intake(self.path)
        self.assertEqual(reopened.apply("old/z", "x", 5), Receipt(5))
        self.assertEqual(reopened.apply("live/a", "x", 1), Receipt(6))

    def test_producer_write_during_hook_allows_retry_with_new_target(self):
        def write_old():
            other = Intake(self.path)
            # "old/a" sorts before the snapshotted "old/z".
            self.assertEqual(other.apply("old/a", "x", 3), Receipt(8))

        hook = self._make_hook(write_old)
        # Either outcome is allowed by the contract; assert both branches.
        try:
            moved = self.store.archive_receipts(
                "old", self.cold_path, before_switch=hook
            )
        except ArchiveChanged:
            moved = None
        self.assertTrue(hook.reached.is_set())

        reopened = Intake(self.path)
        if moved is None:
            # Routing untouched: both receipts stay hot and the producer can
            # still submit new tokens.
            self.assertEqual(reopened.apply("old/z", "x", 5), Receipt(5))
            self.assertEqual(reopened.apply("old/a", "x", 3), Receipt(8))
            self.assertEqual(reopened.apply("old/more", "x", 1), Receipt(9))
            with closing(sqlite3.connect(self.path)) as db:
                self.assertEqual(
                    db.execute(
                        "SELECT COUNT(*) FROM archive_registry"
                    ).fetchone()[0],
                    0,
                )
            # The unregistered cold file from the failed attempt is not
            # authoritative and is simply abandoned; retry with a new target.
            second = Path(self.tmp.name) / "old-retry.sqlite"
            self.assertEqual(
                reopened.archive_receipts("old", second), 3
            )
        else:
            self.assertEqual(moved, 2)
            with closing(sqlite3.connect(self.path)) as db:
                self.assertEqual(
                    db.execute(
                        "SELECT COUNT(*) FROM receipts WHERE token LIKE 'old/%'"
                    ).fetchone()[0],
                    0,
                )
            self.assertEqual(reopened.apply("old/z", "x", 5), Receipt(5))
            self.assertEqual(reopened.apply("old/a", "x", 3), Receipt(8))
            with self.assertRaises(ProducerRetired):
                reopened.apply("old/again", "x", 1)

    def test_producer_and_live_writes_interleave_through_one_hook(self):
        def interleaved():
            other = Intake(self.path)
            self.assertEqual(other.apply("old/a", "x", 3), Receipt(8))
            self.assertEqual(other.apply("live/a", "x", 1), Receipt(9))

        hook = self._make_hook(interleaved)
        try:
            moved = self.store.archive_receipts(
                "old", self.cold_path, before_switch=hook
            )
        except ArchiveChanged:
            moved = None

        reopened = Intake(self.path)
        self.assertEqual(reopened.apply("live/a", "x", 1), Receipt(9))
        if moved is None:
            self.assertEqual(reopened.apply("old/z", "x", 5), Receipt(5))
            self.assertEqual(reopened.apply("old/a", "x", 3), Receipt(8))
            second = Path(self.tmp.name) / "old-retry.sqlite"
            self.assertEqual(
                reopened.archive_receipts("old", second), 2
            )
            self.assertEqual(reopened.apply("old/z", "x", 5), Receipt(5))
            self.assertEqual(reopened.apply("old/a", "x", 3), Receipt(8))
        else:
            self.assertEqual(moved, 2)
            self.assertEqual(reopened.apply("old/z", "x", 5), Receipt(5))
            self.assertEqual(reopened.apply("old/a", "x", 3), Receipt(8))

    def test_hook_failure_aborts_and_keeps_the_hot_database_authoritative(self):
        marker = Path(self.tmp.name) / "leftover.sqlite"

        def fail():
            raise RuntimeError("hook blew up")

        with self.assertRaises(RuntimeError):
            self.store.archive_receipts(
                "old", marker, before_switch=fail
            )
        # The cold file may remain, but it is unregistered and never trusted.
        self.assertTrue(marker.exists())
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(
                db.execute(
                    "SELECT COUNT(*) FROM archive_registry"
                ).fetchone()[0],
                0,
            )
            self.assertEqual(
                db.execute(
                    "SELECT token FROM receipts WHERE token = 'old/z'"
                ).fetchone(),
                ("old/z",),
            )
        # Retrying against a fresh empty target works.
        second = Path(self.tmp.name) / "retry.sqlite"
        self.assertEqual(self.store.archive_receipts("old", second), 1)
        self.assertEqual(self.store.apply("old/z", "x", 5), Receipt(5))


class ArchiveCrashAndFaultTest(TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.path = Path(self.tmp.name) / "hot.sqlite"
        self.cold_path = Path(self.tmp.name) / "old.sqlite"
        self.store = Intake(self.path)
        self.store.apply("old/z", "x", 5)
        self.store.apply("old/y", "x", 2)

    def tearDown(self):
        self.tmp.cleanup()

    def test_subprocess_exit_inside_hook_leaves_hot_database_intact(self):
        child = subprocess.run(
            [
                sys.executable,
                "-I",
                "-c",
                CHILD_HOOK_EXIT,
                str(Path(__file__).resolve().parent),
                str(self.path),
                str(self.cold_path),
                "old",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(child.returncode, 7, child.stderr)

        # The parent reopens: original receipts are still served hot and the
        # producer can accept new tokens.
        reopened = Intake(self.path)
        self.assertEqual(reopened.apply("old/z", "x", 5), Receipt(5))
        self.assertEqual(reopened.apply("old/y", "x", 2), Receipt(7))
        self.assertEqual(reopened.apply("old/new", "x", 1), Receipt(8))
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(
                db.execute(
                    "SELECT COUNT(*) FROM archive_registry"
                ).fetchone()[0],
                0,
            )
        # The abandoned cold file exists but is not authoritative; a fresh
        # target archives the full producer successfully.
        self.assertTrue(self.cold_path.exists())
        second = Path(self.tmp.name) / "retry.sqlite"
        self.assertEqual(reopened.archive_receipts("old", second), 3)
        again = Intake(self.path)
        self.assertEqual(again.apply("old/z", "x", 5), Receipt(5))
        self.assertEqual(again.apply("old/new", "x", 1), Receipt(8))
        with self.assertRaises(ProducerRetired):
            again.apply("old/ghost", "x", 1)

    def test_final_switch_failure_leaves_no_partial_routing_or_deletion(self):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("""
                CREATE TRIGGER reject_registry
                BEFORE INSERT ON archive_registry
                BEGIN SELECT RAISE(ABORT, 'injected switch failure'); END
            """)
        with self.assertRaises(sqlite3.IntegrityError):
            self.store.archive_receipts("old", self.cold_path)

        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(
                db.execute(
                    "SELECT COUNT(*) FROM archive_registry"
                ).fetchone()[0],
                0,
            )
            self.assertEqual(
                db.execute(
                    "SELECT COUNT(*) FROM receipts WHERE token LIKE 'old/%'"
                ).fetchone()[0],
                2,
            )
            self.assertEqual(
                db.execute(
                    "SELECT token, value FROM receipts "
                    "WHERE token = 'old/z'"
                ).fetchone(),
                ("old/z", 5),
            )
        # The hot database still answers the old requests and writes.
        self.assertEqual(self.store.apply("old/z", "x", 5), Receipt(5))
        self.assertEqual(self.store.apply("old/more", "x", 1), Receipt(8))
        # The failed attempt's target is never overwritten by the retry.
        self.assertTrue(self.cold_path.exists())
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("DROP TRIGGER reject_registry")
        second = Path(self.tmp.name) / "retry.sqlite"
        self.assertEqual(self.store.archive_receipts("old", second), 3)
        self.assertEqual(self.store.apply("old/z", "x", 5), Receipt(5))

    def test_delete_failure_also_rolls_back_the_routing_insert(self):
        # Failing the second half of the switch must not leave a registry row
        # pointing at receipts that were never removed.
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("""
                CREATE TRIGGER reject_delete
                BEFORE DELETE ON receipts
                BEGIN SELECT RAISE(ABORT, 'injected delete failure'); END
            """)
        with self.assertRaises(sqlite3.IntegrityError):
            self.store.archive_receipts("old", self.cold_path)
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(
                db.execute(
                    "SELECT COUNT(*) FROM archive_registry"
                ).fetchone()[0],
                0,
            )
            self.assertEqual(
                db.execute(
                    "SELECT COUNT(*) FROM receipts WHERE token LIKE 'old/%'"
                ).fetchone()[0],
                2,
            )

    def test_cold_file_vanishing_before_switch_aborts_without_routing(self):
        target = Path(self.tmp.name) / "vanish.sqlite"

        def remove_then_continue():
            target.unlink()

        with self.assertRaises(ArchiveUnavailable):
            self.store.archive_receipts(
                "old", target, before_switch=remove_then_continue
            )
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(
                db.execute(
                    "SELECT COUNT(*) FROM archive_registry"
                ).fetchone()[0],
                0,
            )
            self.assertEqual(
                db.execute(
                    "SELECT COUNT(*) FROM receipts WHERE token LIKE 'old/%'"
                ).fetchone()[0],
                2,
            )
        # A fresh target makes the retry succeed.
        second = Path(self.tmp.name) / "retry.sqlite"
        self.assertEqual(self.store.archive_receipts("old", second), 2)
        self.assertEqual(self.store.apply("old/z", "x", 5), Receipt(5))

    def test_existing_target_is_never_overwritten_after_failure(self):
        self.cold_path.write_text("keep me")
        with self.assertRaises(ValueError):
            self.store.archive_receipts("old", self.cold_path)
        self.assertEqual(self.cold_path.read_text(), "keep me")
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(
                db.execute(
                    "SELECT COUNT(*) FROM receipts WHERE token LIKE 'old/%'"
                ).fetchone()[0],
                2,
            )


class LegacyDatabaseTest(TestCase):
    def test_old_file_without_archive_tables_opens_and_archives(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "legacy.sqlite"
            with closing(sqlite3.connect(path)) as db, db:
                db.execute(
                    "CREATE TABLE counters(name TEXT PRIMARY KEY, "
                    "value INTEGER NOT NULL)"
                )
                db.execute(
                    "CREATE TABLE receipts(token TEXT PRIMARY KEY, "
                    "counter TEXT NOT NULL, delta INTEGER NOT NULL, "
                    "value INTEGER NOT NULL)"
                )
                db.execute(
                    "CREATE TABLE bounds(counter TEXT PRIMARY KEY, "
                    "low INTEGER NOT NULL, high INTEGER NOT NULL)"
                )
                db.execute(
                    "INSERT INTO receipts VALUES ('old/t', 'x', 4, 4)"
                )
                db.execute("INSERT INTO counters VALUES ('x', 4)")
            store = Intake(path)
            target = Path(tmp) / "cold.sqlite"
            self.assertEqual(store.archive_receipts("old", target), 1)
            self.assertEqual(store.apply("old/t", "x", 4), Receipt(4))
            self.assertEqual(store.value("x"), 4)
            with self.assertRaises(ProducerRetired):
                store.apply("old/n", "x", 1)
