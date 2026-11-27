"""Acceptance tests for interchangeable execution-slot reservations.

Covers ``reserve_slots`` / ``start_reserved`` / ``cancel_reservation`` and
the ``ReservationBlocked`` / ``UnknownReservation`` / ``KeyConflict``
contracts: global matching rather than summed free space, ordinary writes,
bounds changes and backfills honoring promised slots, feed/DB failure
rollback of a real start, retry semantics after reopen, and controlled
cross-connection interleaving without fixed sleeps.
"""
import sqlite3
import threading
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from intake import (
    FeedFull,
    Intake,
    KeyConflict,
    Receipt,
    ReservationBlocked,
    UnknownReservation,
)


class ReservationValidationTest(TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.store = Intake(Path(self.tmp.name) / "reserve.sqlite")
        for pool in ("a", "b", "c"):
            self.store.set_bounds(pool, 0, 1)

    def tearDown(self):
        self.tmp.cleanup()

    def test_pool_list_shape_and_identifiers(self):
        for bad in (
            [],
            (),
            "ab",
            42,
            [1],
            [None],
            ["a\0"],
            [""],
            ["a"] * 9,
            ["a", "a"],
            ("a", "b", "a"),
        ):
            with self.assertRaises(ValueError):
                self.store.reserve_slots(bad)

    def test_every_pool_needs_an_upper_bound(self):
        with self.assertRaises(ValueError):
            self.store.reserve_slots(["a", "unbounded"])
        # The failed reservation leaves no rows behind.
        with closing(sqlite3.connect(self.store._path)) as db:
            self.assertEqual(
                db.execute("SELECT COUNT(*) FROM reservations").fetchone()[0],
                0,
            )

    def test_ids_are_positive_unique_and_never_reissued(self):
        first = self.store.reserve_slots(["a"])
        self.assertIsInstance(first, int)
        self.assertGreaterEqual(first, 1)
        second = self.store.reserve_slots(["b"])
        self.assertEqual(second, first + 1)
        self.assertTrue(self.store.cancel_reservation(first))
        third = self.store.reserve_slots(["c"])
        self.assertGreater(third, second)
        self.assertNotIn(third, (first, second))

    def test_invalid_reservation_ids_and_tokens(self):
        rid = self.store.reserve_slots(["a"])
        for bad_id in (0, -1, "1", 1.0, True, False, None):
            with self.assertRaises(ValueError):
                self.store.start_reserved(bad_id, "tok")
            with self.assertRaises(ValueError):
                self.store.cancel_reservation(bad_id)
        for bad_token in ("", "tok\0", 9, True):
            with self.assertRaises(ValueError):
                self.store.start_reserved(rid, bad_token)

    def test_pending_cap_is_32(self):
        # Thirty-two distinct single-slot pools so the placement itself is
        # always feasible; the cap is the only thing that can reject.
        wide = Intake(Path(self.tmp.name) / "wide.sqlite")
        for index in range(32):
            wide.set_bounds(f"p{index}", 0, 1)
        ids = [wide.reserve_slots([f"p{index}"]) for index in range(32)]
        self.assertEqual(len(ids), 32)
        with self.assertRaises(ReservationBlocked):
            wide.reserve_slots(["p0"])
        # Cancelling one makes room again; the id is not recycled.
        self.assertTrue(wide.cancel_reservation(ids[0]))
        self.assertEqual(wide.reserve_slots(["p0"]), ids[-1] + 1)


class ReservationMatchingTest(TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.store = Intake(Path(self.tmp.name) / "match.sqlite")
        for pool in ("a", "b", "c"):
            self.store.set_bounds(pool, 0, 1)

    def tearDown(self):
        self.tmp.cleanup()

    def test_global_reassignment_not_summed_free_space(self):
        # A/B task first, A-only second: the matcher must reassign the first
        # task to B so the A-only one fits.
        ab = self.store.reserve_slots(["a", "b"])
        only_a = self.store.reserve_slots(["a"])
        # A third A/B task cannot fit even though C is completely idle.
        with self.assertRaises(ReservationBlocked):
            self.store.reserve_slots(["a", "b"])
        # The rejected third reservation consumed no id or pool rows.
        with closing(sqlite3.connect(self.store._path)) as db:
            rows = db.execute(
                "SELECT id, status FROM reservations ORDER BY id"
            ).fetchall()
        self.assertEqual(
            rows, [(ab, "pending"), (only_a, "pending")]
        )

    def test_ordinary_writes_and_bounds_changes_are_guarded(self):
        self.store.reserve_slots(["a", "b"])
        self.store.reserve_slots(["a"])
        # Taking B for a normal write breaks the A-only reservation's only
        # placement, so it must be refused with no side effects.
        with self.assertRaises(ReservationBlocked):
            self.store.apply("grab-b", "b", 1)
        self.assertEqual(self.store.value("b"), 0)
        with closing(sqlite3.connect(self.store._path)) as db:
            self.assertEqual(
                db.execute(
                    "SELECT COUNT(*) FROM receipts WHERE token = 'grab-b'"
                ).fetchone()[0],
                0,
            )
        # Shrinking B's upper bound to zero has the same effect.
        with self.assertRaises(ReservationBlocked):
            self.store.set_bounds("b", 0, 0)
        self.assertEqual(
            self.store.value("b"), 0
        )

    def test_start_forces_the_only_viable_pool(self):
        ab = self.store.reserve_slots(["a", "b"])
        only_a = self.store.reserve_slots(["a"])
        # The A/B task has to land on B so the A-only task still fits.
        chosen, receipt = self.store.start_reserved(ab, "ab-task")
        self.assertEqual(chosen, "b")
        self.assertEqual(receipt, Receipt(1))
        self.assertEqual(self.store.value("b"), 1)
        # The A-only task still starts; started occupancy is never moved.
        chosen_a, receipt_a = self.store.start_reserved(only_a, "a-task")
        self.assertEqual(chosen_a, "a")
        self.assertEqual(receipt_a, Receipt(1))
        self.assertEqual(self.store.value("a"), 1)
        # The ended task frees its slot through the ordinary apply path.
        self.store.apply("ab-task-end", "b", -1)
        self.assertEqual(self.store.value("b"), 0)


class AcceptanceScenarioOneTest(TestCase):
    """A, B, C with one slot each: matching, guarding and cancellation."""

    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.path = Path(self.tmp.name) / "one.sqlite"
        self.store = Intake(self.path)
        for pool in ("a", "b", "c"):
            self.store.set_bounds(pool, 0, 1)

    def tearDown(self):
        self.tmp.cleanup()

    def test_blocked_writes_become_legal_after_cancel(self):
        ab = self.store.reserve_slots(["a", "b"])
        only_a = self.store.reserve_slots(["a"])
        with self.assertRaises(ReservationBlocked):
            self.store.reserve_slots(["a", "b"])

        # On an identical database, cancelling the A-only reservation frees
        # the ordinary B write and pushes the A/B task onto A.
        mirror_path = Path(self.tmp.name) / "mirror.sqlite"
        mirror = Intake(mirror_path)
        for pool in ("a", "b", "c"):
            mirror.set_bounds(pool, 0, 1)
        m_ab = mirror.reserve_slots(["a", "b"])
        m_only_a = mirror.reserve_slots(["a"])
        self.assertTrue(mirror.cancel_reservation(m_only_a))
        self.assertFalse(mirror.cancel_reservation(m_only_a))
        # A cancelled id cannot be started anymore.
        with self.assertRaises(UnknownReservation):
            mirror.start_reserved(m_only_a, "late")
        # The normal write now occupies B without trouble.
        self.assertEqual(mirror.apply("grab-b", "b", 1), Receipt(1))
        # The remaining reservation must be redirected onto A.
        chosen, receipt = mirror.start_reserved(m_ab, "ab-task")
        self.assertEqual(chosen, "a")
        self.assertEqual(receipt, Receipt(1))

        # On the original database, start ordering forces B then A.
        chosen, _ = self.store.start_reserved(ab, "ab-task")
        self.assertEqual(chosen, "b")
        chosen, _ = self.store.start_reserved(only_a, "a-task")
        self.assertEqual(chosen, "a")


class AcceptanceScenarioTwoTest(TestCase):
    """Observed start pool decides whether a later A-only reservation fits."""

    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.path = Path(self.tmp.name) / "two.sqlite"
        self.store = Intake(self.path)
        self.store.set_bounds("a", 0, 1)
        self.store.set_bounds("b", 0, 1)

    def tearDown(self):
        self.tmp.cleanup()

    def test_start_choice_governs_next_reservation_and_retry_survives_reopen(self):
        rid = self.store.reserve_slots(["a", "b"])
        pool, receipt = self.store.start_reserved(rid, "task-1")
        self.assertIn(pool, ("a", "b"))
        self.assertEqual(receipt, Receipt(1))

        if pool == "a":
            # A is really occupied and the started task cannot be moved to B
            # to make room.
            with self.assertRaises(ReservationBlocked):
                self.store.reserve_slots(["a"])
            # Freeing A through the ordinary entry opens the slot again.
            self.store.apply("release-a", "a", -1)
            only_a = self.store.reserve_slots(["a"])
            chosen, second = self.store.start_reserved(only_a, "task-2")
            self.assertEqual(chosen, "a")
            self.assertEqual(second, Receipt(1))
        else:
            only_a = self.store.reserve_slots(["a"])
            chosen, second = self.store.start_reserved(only_a, "task-2")
            self.assertEqual(chosen, "a")
            self.assertEqual(second, Receipt(1))

        # Counter movement in between must not change the original receipt.
        self.store.apply("noise", "b", 1)
        self.store.apply("noise-down", "b", -1)
        # Reopening the file keeps the retry credential alive: same pool and
        # original receipt, with no additional counter change.
        reopened = Intake(self.path)
        again_pool, again_receipt = reopened.start_reserved(rid, "task-1")
        self.assertEqual(again_pool, pool)
        self.assertEqual(again_receipt, receipt)
        # A different token reusing the started id is unknown, while the
        # original token used with different inputs is a conflict.
        with self.assertRaises(UnknownReservation):
            reopened.start_reserved(rid, "brand-new-token")
        with self.assertRaises(KeyConflict):
            reopened.apply("task-1", "other", 3)

    def test_token_conflict_takes_priority_over_unknown_reservation(self):
        self.store.apply("used", "a", 1)
        for missing_id in (999, 123456):
            with self.assertRaises(KeyConflict):
                self.store.start_reserved(missing_id, "used")
        with self.assertRaises(UnknownReservation):
            self.store.start_reserved(999, "fresh-token")

    def test_cancel_is_idempotent_and_does_not_touch_counts(self):
        rid = self.store.reserve_slots(["a", "b"])
        self.assertTrue(self.store.cancel_reservation(rid))
        self.assertFalse(self.store.cancel_reservation(rid))
        with self.assertRaises(UnknownReservation):
            self.store.start_reserved(rid, "tok")
        self.assertEqual(self.store.value("a"), 0)
        self.assertEqual(self.store.value("b"), 0)


class BackfillReservationTest(TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.path = Path(self.tmp.name) / "backfill.sqlite"
        self.store = Intake(self.path)
        self.store.set_bounds("b", 0, 1)
        self.rid = self.store.reserve_slots(["b"])

    def tearDown(self):
        self.tmp.cleanup()

    def test_only_final_occupancy_is_constrained(self):
        # +1 then -1 ends at zero occupancy, so the promised slot survives.
        results = self.store.apply_backfill(
            [[("up", "b", 1), ("down", "b", -1)]]
        )
        self.assertEqual(
            [receipt for _token, receipt in results],
            [Receipt(1), Receipt(0)],
        )
        self.assertEqual(self.store.value("b"), 0)
        # A batch ending with the last slot consumed is blocked, even though
        # an interleaving step temporarily fits.
        with self.assertRaises(ReservationBlocked):
            self.store.apply_backfill([[("hold", "b", 1)]])
        self.assertEqual(self.store.value("b"), 0)
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(
                db.execute(
                    "SELECT COUNT(*) FROM receipts WHERE token = 'hold'"
                ).fetchone()[0],
                0,
            )
        # Once the reservation is cancelled, the same backfill commits.
        self.assertTrue(self.store.cancel_reservation(self.rid))
        self.assertEqual(
            self.store.apply_backfill([[("hold", "b", 1)]]),
            [("hold", Receipt(1))],
        )

    def test_no_backfill_order_still_outranks_the_reservation_guard(self):
        # Two increments on a capacity-1 counter have no legal interleaving;
        # the ordering failure must surface as NoBackfillOrder, not be hidden
        # behind the reservation guard.
        from intake import NoBackfillOrder

        with self.assertRaises(NoBackfillOrder):
            self.store.apply_backfill(
                [[("one", "b", 1), ("two", "b", 1)]]
            )

    def test_reservation_guard_outranks_a_full_feed_on_plain_writes(self):
        # The promised B slot and a full audit backlog both reject this write;
        # the reservation failure must be reported first, and nothing moves.
        self.store.enable_feed(1)
        self.store.subscribe("audit")
        self.store.apply("noise", "other", 1)  # sole audit slot taken
        with self.assertRaises(ReservationBlocked):
            self.store.apply("grab-b", "b", 1)
        self.assertEqual(self.store.value("b"), 0)
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(
                db.execute(
                    "SELECT COUNT(*) FROM receipts WHERE token = 'grab-b'"
                ).fetchone()[0],
                0,
            )
            self.assertEqual(
                db.execute(
                    "SELECT value FROM feed_meta WHERE key = 'head'"
                ).fetchone()[0],
                2,
            )


class StartFailureAtomicityTest(TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.path = Path(self.tmp.name) / "atomic.sqlite"
        self.store = Intake(self.path)
        self.store.set_bounds("b", 0, 1)

    def tearDown(self):
        self.tmp.cleanup()

    def test_feedfull_start_consumes_neither_reservation_nor_token(self):
        self.store.enable_feed(1)
        self.store.subscribe("audit")
        # Fill the single audit slot with an ordinary committed change.
        self.store.apply("noise", "other", 1)
        rid = self.store.reserve_slots(["b"])

        with self.assertRaises(FeedFull):
            self.store.start_reserved(rid, "start-token")
        # Occupancy, reservation and token are all untouched.
        self.assertEqual(self.store.value("b"), 0)
        with closing(sqlite3.connect(self.path)) as db:
            status = db.execute(
                "SELECT status FROM reservations WHERE id = ?", (rid,)
            ).fetchone()[0]
            self.assertEqual(status, "pending")
            self.assertEqual(
                db.execute(
                    "SELECT COUNT(*) FROM receipts WHERE token = 'start-token'"
                ).fetchone()[0],
                0,
            )
            self.assertEqual(
                db.execute(
                    "SELECT value FROM feed_meta WHERE key = 'head'"
                ).fetchone()[0],
                2,
            )

        # Drain the backlog, then the same id and token start exactly once:
        # the audit receives precisely that single +1 change.
        batch = self.store.pull("audit")
        self.assertTrue(
            self.store.ack("audit", batch["epoch"], batch["through"])
        )
        pool, receipt = self.store.start_reserved(rid, "start-token")
        self.assertEqual(pool, "b")
        self.assertEqual(receipt, Receipt(1))
        self.assertEqual(self.store.value("b"), 1)
        audit = self.store.pull("audit")
        self.assertEqual(
            audit["events"], [(2, "b", 1, 1)]
        )
        # Retrying the start replays without another audit change.
        again_pool, again = self.store.start_reserved(rid, "start-token")
        self.assertEqual((again_pool, again), ("b", Receipt(1)))
        self.assertEqual(self.store.pull("audit"), audit)

    def test_database_write_failure_rolls_the_start_back(self):
        rid = self.store.reserve_slots(["b"])
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("""
                CREATE TRIGGER reject_receipt BEFORE INSERT ON receipts
                BEGIN SELECT RAISE(ABORT, 'fixture failure'); END
            """)
        with self.assertRaises(sqlite3.IntegrityError):
            self.store.start_reserved(rid, "start-token")
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("DROP TRIGGER reject_receipt")
        self.assertEqual(self.store.value("b"), 0)
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(
                db.execute(
                    "SELECT status FROM reservations WHERE id = ?", (rid,)
                ).fetchone()[0],
                "pending",
            )
        # The untouched reservation then starts successfully.
        pool, receipt = self.store.start_reserved(rid, "start-token")
        self.assertEqual((pool, receipt), ("b", Receipt(1)))
        self.assertEqual(self.store.value("b"), 1)


class SyncedIntake(Intake):
    """Intake whose write transactions park at a gate after BEGIN IMMEDIATE.

    Releasing the event is the single ordering signal for cross-connection
    tests; no fixed sleep decides which operation serializes first.
    """

    def __init__(self, path, gate):
        self._gate = gate
        self._entered = threading.Event()
        self._release = threading.Event()
        super().__init__(path)
        self._txn_hook = self._hook

    def _connect(self):
        db = super()._connect()

        def gate():
            self._entered.set()
            if not self._release.wait(5):
                raise RuntimeError("test gate timed out")
            return 1

        db.create_function(f"gate_{self._gate}", 0, gate)
        return db

    def _hook(self, db):
        db.execute(f"SELECT gate_{self._gate}()")

    def wait_for_gate(self, timeout):
        if not self._entered.wait(timeout):
            raise RuntimeError("gate never reached")

    def release_gate(self):
        self._release.set()


class ReservationConcurrencyTest(TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.path = Path(self.tmp.name) / "concurrent.sqlite"
        self.store = Intake(self.path)
        self.store.set_bounds("b", 0, 1)

    def tearDown(self):
        self.tmp.cleanup()

    def _run_interleaving(self, gated_operation, waiting_operation):
        gated = SyncedIntake(self.path, "b_slot")
        outcomes = {}

        holder = threading.Thread(
            target=lambda: outcomes.setdefault(
                "gated", self._capture(gated_operation, gated)
            )
        )
        holder.start()
        gated.wait_for_gate(5)

        waiter = threading.Thread(
            target=lambda: outcomes.setdefault(
                "waiting", self._capture(waiting_operation, Intake(self.path))
            )
        )
        waiter.start()
        gated.release_gate()
        holder.join(5)
        waiter.join(5)
        self.assertFalse(holder.is_alive() or waiter.is_alive())
        return outcomes

    @staticmethod
    def _capture(operation, store):
        try:
            return ("ok", operation(store))
        except ReservationBlocked:
            return ("blocked", None)
        except Exception as exc:  # pragma: no cover - surfaces unexpected races
            return ("error", repr(exc))

    def test_reservation_first_then_write_takes_the_last_slot(self):
        outcomes = self._run_interleaving(
            gated_operation=lambda s: s.reserve_slots(["b"]),
            waiting_operation=lambda s: s.apply("grab-b", "b", 1),
        )
        self.assertEqual(outcomes["gated"][0], "ok")
        self.assertEqual(outcomes["waiting"][0], "blocked")
        self.assertEqual(self.store.value("b"), 0)
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(
                db.execute(
                    "SELECT COUNT(*) FROM reservations WHERE status='pending'"
                ).fetchone()[0],
                1,
            )

    def test_write_first_then_reservation_finds_no_room(self):
        outcomes = self._run_interleaving(
            gated_operation=lambda s: s.apply("grab-b", "b", 1),
            waiting_operation=lambda s: s.reserve_slots(["b"]),
        )
        self.assertEqual(outcomes["gated"], ("ok", Receipt(1)))
        self.assertEqual(outcomes["waiting"][0], "blocked")
        self.assertEqual(self.store.value("b"), 1)
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(
                db.execute(
                    "SELECT COUNT(*) FROM reservations WHERE status='pending'"
                ).fetchone()[0],
                0,
            )

    def test_two_starts_and_cancels_also_serialize(self):
        rid = self.store.reserve_slots(["b"])
        gated = SyncedIntake(self.path, "start")
        outcomes = {}

        def start_first():
            outcomes["start"] = self._capture(
                lambda s: s.start_reserved(rid, "start-token"), gated
            )

        holder = threading.Thread(target=start_first)
        holder.start()
        gated.wait_for_gate(5)

        def cancel_waiting():
            outcomes["cancel"] = self._capture(
                lambda s: s.cancel_reservation(rid), Intake(self.path)
            )

        waiter = threading.Thread(target=cancel_waiting)
        waiter.start()
        gated.release_gate()
        holder.join(5)
        waiter.join(5)
        self.assertFalse(holder.is_alive() or waiter.is_alive())
        # The start committed first, so the cancel sees nothing pending;
        # exactly one serial explanation covers both connections.
        self.assertEqual(outcomes["start"][0], "ok")
        self.assertEqual(outcomes["cancel"], ("ok", False))
        self.assertEqual(self.store.value("b"), 1)


class OldDatabaseCompatibilityTest(TestCase):
    def test_legacy_file_opens_without_migration_and_old_api_is_unchanged(self):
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
            store = Intake(path)
            self.assertEqual(store.apply("t", "x", 5), Receipt(5))
            self.assertEqual(store.value("x"), 5)
            store.set_bounds("x", 0, 10)
            with closing(sqlite3.connect(path)) as db:
                names = {
                    row[0]
                    for row in db.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    )
                }
            self.assertIn("reservations", names)
            self.assertIn("reservation_pools", names)
            rid = store.reserve_slots(["x"])
            pool, receipt = store.start_reserved(rid, "start")
            self.assertEqual((pool, receipt), ("x", Receipt(6)))
