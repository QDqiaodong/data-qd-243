"""Acceptance tests for persistent counter bounds and multi-lane backfill.

Covers ``set_bounds`` / ``BoundsExceeded``, ``apply_backfill`` lane
interleaving (``NoBackfillOrder``), feed interaction (``FeedFull`` versus
no-order), replay/conflict handling, all-or-nothing rollback and controlled
cross-connection interleaving without fixed sleeps.
"""
import sqlite3
import threading
import time
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from intake import (
    BoundsExceeded,
    FeedFull,
    Intake,
    KeyConflict,
    NoBackfillOrder,
    Receipt,
)


SCENARIO_LANES = [
    [("a1", "x", 2), ("a2", "x", 1)],
    [("b1", "x", 1), ("b2", "x", -3), ("b3", "x", 1)],
]
SCENARIO_DELTAS = {
    token: delta
    for lane in SCENARIO_LANES
    for token, _counter, delta in lane
}


class SetBoundsContractTest(TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.path = Path(self.tmp.name) / "bounds.sqlite"
        self.store = Intake(self.path)

    def tearDown(self):
        self.tmp.cleanup()

    def test_validation_and_persistence(self):
        for bad_low, bad_high in ((1, 0), ("0", 1), (0, "1"), (0, 1.0)):
            with self.assertRaises(ValueError):
                self.store.set_bounds("x", bad_low, bad_high)
        with self.assertRaises(ValueError):
            self.store.set_bounds("x", True, 1)
        with self.assertRaises(ValueError):
            self.store.set_bounds("x\0", 0, 1)
        with self.assertRaises(ValueError):
            self.store.set_bounds("x", 1 << 63, 1 << 63)
        # A missing counter reads as 0: bounds not containing 0 are refused.
        with self.assertRaises(ValueError):
            self.store.set_bounds("x", 1, 5)
        self.store.set_bounds("x", 0, 4)
        # The interval is persistent and visible to another connection.
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(
                db.execute(
                    "SELECT low, high FROM bounds WHERE counter = 'x'"
                ).fetchone(),
                (0, 4),
            )
        # No bounds row means the original signed 64-bit behaviour survives.
        self.store.apply("free", "open", (1 << 63) - 1)
        self.assertEqual(self.store.value("open"), (1 << 63) - 1)

    def test_rejected_bounds_keep_previous_settings(self):
        self.store.set_bounds("x", 0, 4)
        self.store.apply("seed", "x", 3)
        with self.assertRaises(ValueError):
            self.store.set_bounds("x", 0, 2)  # current value 3 excluded
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(
                db.execute(
                    "SELECT low, high FROM bounds WHERE counter = 'x'"
                ).fetchone(),
                (0, 4),
            )
        # The old bounds still govern: 3 + 2 would leave [0, 4].
        with self.assertRaises(BoundsExceeded):
            self.store.apply("up", "x", 2)

    def test_apply_bounds_exceeded_does_not_consume_token_or_change_count(self):
        self.store.apply("seed", "x", 2)
        self.store.set_bounds("x", 0, 4)
        with self.assertRaises(BoundsExceeded):
            self.store.apply("up", "x", 3)  # 2 + 3 > 4
        self.assertEqual(self.store.value("x"), 2)
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(
                db.execute(
                    "SELECT COUNT(*) FROM receipts WHERE token = 'up'"
                ).fetchone()[0],
                0,
            )
        # Widen, then the same token retries successfully.
        self.store.set_bounds("x", 0, 5)
        self.assertEqual(self.store.apply("up", "x", 3), Receipt(5))

    def test_overflow_is_still_value_error_and_conflict_takes_priority(self):
        high = (1 << 63) - 1
        self.store.apply("top", "m", high)
        with self.assertRaises(ValueError):
            self.store.apply("over", "m", 1)
        self.store.set_bounds("m", 0, high)
        # A changed replay is a KeyConflict even though the bounds would also
        # be violated; exact replays return the stored receipt unchanged.
        with self.assertRaises(KeyConflict):
            self.store.apply("top", "m", 1)
        self.assertEqual(self.store.apply("top", "m", high), Receipt(high))
        # Narrowing below the stored receipt does not damage an exact replay.
        self.store.set_bounds("m", high, high)
        self.assertEqual(self.store.apply("top", "m", high), Receipt(high))


class BackfillValidationTest(TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.path = Path(self.tmp.name) / "validation.sqlite"
        self.store = Intake(self.path)

    def tearDown(self):
        self.tmp.cleanup()

    def test_empty_lanes_return_empty_list(self):
        self.assertEqual(self.store.apply_backfill([[]]), [])
        self.assertEqual(self.store.apply_backfill([[], [], ()]), [])

    def test_bad_shapes_and_values(self):
        four_lanes = [
            [("t1", "c", 1)], [("t2", "c", 1)],
            [("t3", "c", 1)], [("t4", "c", 1)],
        ]
        for bad in (
            [],                  # no lanes
            [[]] * 4,            # four empty lanes
            four_lanes,          # four lanes, one row each
            "not-a-lane-list",
            [["not-a-row"]],
            [[("t", "c")]],      # pair, not triple
            [[("t", "c", 1, 9)]],  # quadruple
            [[("t", "c", "1")]],  # non-integer delta
            [[("t", "c", 1 << 63)]],  # out of int64
            [[("t", "c\0", 1)]],
            [[("", "c", 1)]],
        ):
            with self.assertRaises(ValueError):
                self.store.apply_backfill(bad)

    def test_lane_size_counter_and_token_limits(self):
        with self.assertRaises(ValueError):
            self.store.apply_backfill(
                [[(f"t{i}", "c", 1) for i in range(41)]]
            )
        # Nine distinct counters across the batch (each lane <= 40 rows).
        lanes = [
            [(f"t-{i}", f"c{i}", 1)]
            for i in range(9)
        ]
        with self.assertRaises(ValueError):
            self.store.apply_backfill(lanes)
        # Duplicate token, even across lanes.
        with self.assertRaises(ValueError):
            self.store.apply_backfill(
                [[("dup", "c", 1)], [("dup", "d", 1)]]
            )

    def test_validation_failure_changes_nothing(self):
        with self.assertRaises(ValueError):
            self.store.apply_backfill([[("t", "c", "1")]])
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(
                db.execute("SELECT COUNT(*) FROM counters").fetchone()[0], 0
            )
            self.assertEqual(
                db.execute("SELECT COUNT(*) FROM receipts").fetchone()[0], 0
            )


class ScenarioOneBoundsInterleavingTest(TestCase):
    """x=2 with bounds [0,4]; lane A +2,+1 and lane B +1,-3,+1."""

    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.path = Path(self.tmp.name) / "one.sqlite"
        self.store = Intake(self.path)
        self.store.apply("seed", "x", 2)

    def tearDown(self):
        self.tmp.cleanup()

    def test_solution_order_receipts_and_persistence(self):
        self.store.set_bounds("x", 0, 4)
        results = self.store.apply_backfill(SCENARIO_LANES)
        order = [token for token, _receipt in results]

        # Starting with lane A's first row dead-ends; the first two committed
        # rows have to come from lane B.
        self.assertEqual(order[:2], ["b1", "b2"])
        # Every lane keeps its own internal order.
        position = {token: i for i, token in enumerate(order)}
        self.assertLess(position["a1"], position["a2"])
        self.assertLess(position["b1"], position["b2"])
        self.assertLess(position["b2"], position["b3"])

        # Walk the returned interleaving independently: each receipt must be
        # the occupancy at that row's completion, not just the batch tail.
        occupancy = 2
        for token, receipt in results:
            occupancy += SCENARIO_DELTAS[token]
            self.assertGreaterEqual(occupancy, 0)
            self.assertLessEqual(occupancy, 4)
            self.assertEqual(receipt, Receipt(occupancy))
        self.assertEqual(occupancy, 4)
        self.assertEqual(self.store.value("x"), 4)

        # A separate connection sees the persisted bounds and the original
        # receipts of every new row.
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(
                db.execute(
                    "SELECT low, high FROM bounds WHERE counter = 'x'"
                ).fetchone(),
                (0, 4),
            )
            stored = dict(
                db.execute("SELECT token, value FROM receipts")
            )
        for token, receipt in results:
            self.assertEqual(stored[token], receipt.value)

        # Narrowing the bounds (still containing the current value) must not
        # rewrite any previously committed receipt.
        self.store.set_bounds("x", 4, 4)
        with closing(sqlite3.connect(self.path)) as db:
            narrowed = dict(db.execute("SELECT token, value FROM receipts"))
            self.assertEqual(
                db.execute(
                    "SELECT low, high FROM bounds WHERE counter = 'x'"
                ).fetchone(),
                (4, 4),
            )
        self.assertEqual(narrowed, stored)
        self.store.set_bounds("x", 0, 4)

    def test_bounds_0_3_have_no_order_apply_blocked_then_retry(self):
        # Fresh interval on the same seeded value 2.
        self.store.set_bounds("x", 0, 3)
        with self.assertRaises(NoBackfillOrder):
            self.store.apply_backfill(SCENARIO_LANES)
        # The failed batch leaves nothing behind.
        self.assertEqual(self.store.value("x"), 2)
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(
                db.execute(
                    "SELECT COUNT(*) FROM receipts WHERE token IN "
                    "('a1', 'a2', 'b1', 'b2', 'b3')"
                ).fetchone()[0],
                0,
            )
        # A standalone apply is governed by the same bounds: 2 + 2 = 4 is out.
        with self.assertRaises(BoundsExceeded):
            self.store.apply("solo", "x", 2)
        self.assertEqual(self.store.value("x"), 2)
        # Widen again and the identical batch is retriable.
        self.store.set_bounds("x", 0, 4)
        results = self.store.apply_backfill(SCENARIO_LANES)
        self.assertEqual(self.store.value("x"), 4)
        self.assertEqual(len(results), 5)


class ScenarioTwoFeedInteractionTest(TestCase):
    """Audit feed (capacity 5), one unacked unrelated change, one replay."""

    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.path = Path(self.tmp.name) / "two.sqlite"
        self.store = Intake(self.path)
        self.store.apply("seed", "x", 2)
        # Committed before the feed exists: its replay carries this receipt.
        self.store.apply("rep", "x", 0)
        self.store.enable_feed(5)
        self.store.subscribe("audit")
        self.store.apply("noise", "other", 1)  # one unacked audit slot
        self.lanes = [
            [("a1", "x", 2), ("rep", "x", 0), ("a2", "x", 1)],
            [("b1", "x", 1), ("b2", "x", -3), ("b3", "x", 1)],
        ]

    def tearDown(self):
        self.tmp.cleanup()

    def test_feedfull_then_drain_and_retry_then_replay_and_conflict(self):
        original_batch = self.store.pull("audit")
        self.assertEqual(
            [event[0] for event in original_batch["events"]], [1]
        )
        # Five new rows plus the one unacked audit change exceed capacity 5.
        with self.assertRaises(FeedFull):
            self.store.apply_backfill(self.lanes)
        # Occupancy, receipts and the outstanding audit batch are untouched.
        self.assertEqual(self.store.value("x"), 2)
        self.assertEqual(self.store.pull("audit"), original_batch)
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(
                db.execute(
                    "SELECT COUNT(*) FROM receipts WHERE token IN "
                    "('a1', 'a2', 'b1', 'b2', 'b3')"
                ).fetchone()[0],
                0,
            )
            self.assertEqual(
                db.execute(
                    "SELECT value FROM feed_meta WHERE key = 'head'"
                ).fetchone()[0],
                2,
            )

        self.assertTrue(
            self.store.ack(
                "audit",
                original_batch["epoch"],
                original_batch["through"],
            )
        )
        results = self.store.apply_backfill(self.lanes)
        self.assertEqual(len(results), 6)
        receipts = dict(results)
        # The replay row reports its original receipt, not a recomputed value.
        self.assertEqual(receipts["rep"], Receipt(2))

        batch = self.store.pull("audit")
        events = batch["events"]
        # Exactly five consecutive new changes.
        self.assertEqual([event[0] for event in events], [2, 3, 4, 5, 6])
        new_tokens = [token for token, _ in results if token != "rep"]
        self.assertEqual(len(new_tokens), 5)
        inputs = {
            token: (counter, delta)
            for lane in self.lanes
            for token, counter, delta in lane
        }
        for token, event in zip(new_tokens, events):
            seq, counter, delta, value = event
            self.assertEqual((counter, delta), inputs[token])
            self.assertEqual(receipts[token], Receipt(value))
        # Lane order among the delivered new changes is preserved.
        delivered = {token: i for i, token in enumerate(new_tokens)}
        self.assertLess(delivered["a1"], delivered["a2"])
        self.assertLess(delivered["b1"], delivered["b2"])
        self.assertLess(delivered["b2"], delivered["b3"])

        # Replaying the whole batch creates no new changes or sequences. The
        # outstanding audit batch is still unacked, so a repeated pull
        # redelivers exactly the same five events.
        replay_results = self.store.apply_backfill(self.lanes)
        self.assertEqual(
            dict(replay_results), receipts
        )
        self.assertEqual(self.store.pull("audit"), batch)

        # Altering any old token's input is a conflict and changes nothing.
        bad_lanes = [
            [
                ("a1", "x", 3) if token == "a1" else (token, counter, delta)
                for token, counter, delta in lane
            ]
            for lane in self.lanes
        ]
        with self.assertRaises(KeyConflict):
            self.store.apply_backfill(bad_lanes)
        # The conflict commits nothing, so the same audit batch redelivers.
        self.assertEqual(self.store.pull("audit"), batch)
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(
                db.execute(
                    "SELECT value FROM feed_meta WHERE key = 'head'"
                ).fetchone()[0],
                7,
            )


def _prefix_lane(counter):
    rows = []
    for i in range(16):
        rows.append((f"{counter}-{i}-up", counter, 1))
        rows.append((f"{counter}-{i}-down", counter, -1))
    return rows


def quota_lanes():
    lane_a = _prefix_lane("a") + [("lx", "x", -1), ("ly", "y", 1)]
    lane_b = _prefix_lane("b") + [("my", "y", -1), ("mx", "x", 1)]
    lane_c = _prefix_lane("c")
    return [lane_a, lane_b, lane_c]


class ScenarioThreeQuotaDeadlockTest(TestCase):
    """Three lanes, private prefixes, mutually waiting x/y tails."""

    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.path = Path(self.tmp.name) / "three.sqlite"
        self.store = Intake(self.path)
        self.store.set_bounds("x", 0, 1)
        self.store.set_bounds("y", 0, 1)

    def tearDown(self):
        self.tmp.cleanup()

    def test_no_order_is_fast_and_commits_no_prefix(self):
        lanes = quota_lanes()
        start = time.monotonic()
        with self.assertRaises(NoBackfillOrder):
            self.store.apply_backfill(lanes)
        self.assertLess(time.monotonic() - start, 10.0)
        # The common prefix must not be partially committed.
        for counter in ("a", "b", "c", "x", "y"):
            self.assertEqual(self.store.value(counter), 0)
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(
                db.execute("SELECT COUNT(*) FROM receipts").fetchone()[0], 0
            )

    def test_seeding_x_makes_the_same_batch_committable_quickly(self):
        self.store.apply("seed-x", "x", 1)
        lanes = quota_lanes()
        start = time.monotonic()
        results = self.store.apply_backfill(lanes)
        self.assertLess(time.monotonic() - start, 10.0)

        order = [token for token, _ in results]
        position = {token: i for i, token in enumerate(order)}
        # Lane-internal order, and the only viable tail handshake.
        self.assertLess(position["lx"], position["ly"])
        self.assertLess(position["my"], position["mx"])
        self.assertLess(position["ly"], position["my"])

        deltas = {
            token: delta
            for lane in lanes
            for token, _counter, delta in lane
        }
        occupancy = {"a": 0, "b": 0, "c": 0, "x": 1, "y": 0}
        for token, receipt in results:
            counter = next(
                counter
                for lane in lanes
                for t, counter, _d in lane
                if t == token
            )
            occupancy[counter] += deltas[token]
            self.assertEqual(receipt, Receipt(occupancy[counter]))
        self.assertEqual(
            (occupancy["x"], occupancy["y"]), (1, 0)
        )
        self.assertEqual(
            (occupancy["a"], occupancy["b"], occupancy["c"]), (0, 0, 0)
        )


class BackfillAtomicityAndFeedMechanicsTest(TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.path = Path(self.tmp.name) / "atomic.sqlite"
        self.store = Intake(self.path)

    def tearDown(self):
        self.tmp.cleanup()

    def test_receipt_is_row_completion_not_batch_tail(self):
        self.store.set_bounds("c", 0, 16)
        results = self.store.apply_backfill(
            [[("p", "c", 1), ("q", "c", 1)], [("r", "c", 5)]]
        )
        receipts = dict(results)
        self.assertEqual(receipts["p"], Receipt(1))
        self.assertEqual(receipts["q"], Receipt(2))
        self.assertEqual(receipts["r"], Receipt(7))

    def test_int64_overflow_step_makes_the_batch_impossible(self):
        self.store.apply("top", "m", (1 << 63) - 1)
        with self.assertRaises(NoBackfillOrder):
            self.store.apply_backfill([[("over", "m", 1)]])
        self.assertEqual(self.store.value("m"), (1 << 63) - 1)
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(
                db.execute(
                    "SELECT COUNT(*) FROM receipts WHERE token = 'over'"
                ).fetchone()[0],
                0,
            )

    def test_key_conflict_rolls_everything_back(self):
        self.store.apply("taken", "c", 5)  # original receipt on counter c
        with self.assertRaises(KeyConflict):
            self.store.apply_backfill(
                [
                    [("new1", "c", 1), ("taken", "d", 1)],
                    [("new2", "c", 1)],
                ]
            )
        self.assertEqual(self.store.value("c"), 5)
        self.assertEqual(self.store.value("d"), 0)
        with closing(sqlite3.connect(self.path)) as db:
            rows = [
                row[0]
                for row in db.execute("SELECT token FROM receipts")
            ]
        self.assertEqual(rows, ["taken"])

    def test_mirror_generation_rollover_inside_a_backfill(self):
        self.store.enable_feed(1)
        self.store.subscribe("mirror")
        baseline = self.store.pull("mirror")
        self.assertTrue(
            self.store.ack(
                "mirror", baseline["epoch"], baseline["through"]
            )
        )
        results = self.store.apply_backfill(
            [[("one", "c", 1)], [("two", "c", 1)]]
        )
        self.assertEqual(
            [receipt for _token, receipt in results],
            [Receipt(1), Receipt(2)],
        )
        # The second row overflowed the capacity-1 backlog and rolled the
        # mirror over, using the same rules as standalone applies.
        snap = self.store.pull("mirror")
        self.assertEqual(snap["snapshot"], {"c": 2})
        self.assertEqual(snap["through"], 2)

    def test_replay_rows_occupy_lane_positions_without_changes(self):
        self.store.apply("old", "c", 4)
        results = self.store.apply_backfill(
            [
                [("n1", "c", 1), ("old", "c", 4), ("n2", "c", 1)],
            ]
        )
        self.assertEqual(
            [token for token, _ in results], ["n1", "old", "n2"]
        )
        self.assertEqual(dict(results)["old"], Receipt(4))
        self.assertEqual(self.store.value("c"), 6)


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


class BackfillConcurrencyTest(TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.path = Path(self.tmp.name) / "concurrent.sqlite"

    def tearDown(self):
        self.tmp.cleanup()

    def test_write_committed_before_backfill_is_counted(self):
        store = Intake(self.path)
        store.set_bounds("x", 0, 5)
        gated = SyncedIntake(self.path, "writer")
        outcome = {}

        def write_first():
            outcome["write"] = gated.apply("w", "x", 3)

        writer = threading.Thread(target=write_first)
        writer.start()
        gated.wait_for_gate(5)  # writer holds the write lock

        def backfill_waiting():
            outcome["backfill"] = Intake(self.path).apply_backfill(
                [[("b", "x", 2)]]
            )

        waiter = threading.Thread(target=backfill_waiting)
        waiter.start()
        gated.release_gate()
        writer.join(5)
        waiter.join(5)
        self.assertFalse(writer.is_alive() or waiter.is_alive())
        self.assertEqual(outcome["write"], Receipt(3))
        # The backfill serialized after the committed write, so its receipt
        # is the post-write occupancy 5, not 2.
        self.assertEqual(
            outcome["backfill"], [("b", Receipt(5))]
        )
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(
                dict(
                    db.execute("SELECT token, value FROM receipts")
                ),
                {"w": 3, "b": 5},
            )

    def test_overlapping_write_and_backfill_have_one_serial_explanation(self):
        store = Intake(self.path)
        store.enable_feed(5)
        store.subscribe("audit")
        gated = SyncedIntake(self.path, "backfill")
        outcome = {}
        lanes = [[("a1", "x", 1), ("a2", "x", 1)], [("b1", "x", 1)]]

        def backfill_first():
            outcome["backfill"] = gated.apply_backfill(lanes)

        worker = threading.Thread(target=backfill_first)
        worker.start()
        gated.wait_for_gate(5)

        def concurrent_write():
            outcome["write"] = Intake(self.path).apply("w", "x", 1)

        writer = threading.Thread(target=concurrent_write)
        writer.start()
        gated.release_gate()
        worker.join(5)
        writer.join(5)
        self.assertFalse(worker.is_alive() or writer.is_alive())

        with closing(sqlite3.connect(self.path)) as db:
            events = db.execute(
                "SELECT seq, counter, delta, value FROM changes ORDER BY seq"
            ).fetchall()
            stored_receipts = dict(
                db.execute("SELECT token, value FROM receipts")
            )
        # Four contiguous sequences, and every receipt matches exactly one
        # delivered change: a single serial order explains everything.
        self.assertEqual([event[0] for event in events], [1, 2, 3, 4])
        self.assertEqual(
            sorted(stored_receipts.values()),
            sorted(event[3] for event in events),
        )
        order = [token for token, _ in outcome["backfill"]]
        self.assertEqual(order, ["a1", "a2", "b1"])
        for token, _receipt in outcome["backfill"]:
            self.assertIn(stored_receipts[token],
                          [event[3] for event in events])

    def test_bounds_change_serializes_with_backfill(self):
        # Narrowing committed first: the waiting backfill must honor it.
        store = Intake(self.path)
        store.apply("seed", "x", 2)
        store.set_bounds("x", 0, 4)
        gated = SyncedIntake(self.path, "narrow")
        outcome = {}

        def narrow_first():
            gated.set_bounds("x", 0, 3)

        writer = threading.Thread(target=narrow_first)
        writer.start()
        gated.wait_for_gate(5)

        def waiting_backfill():
            try:
                Intake(self.path).apply_backfill(SCENARIO_LANES)
            except NoBackfillOrder:
                outcome["result"] = "no-order"

        waiter = threading.Thread(target=waiting_backfill)
        waiter.start()
        gated.release_gate()
        writer.join(5)
        waiter.join(5)
        self.assertFalse(writer.is_alive() or waiter.is_alive())
        self.assertEqual(outcome["result"], "no-order")
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(
                db.execute(
                    "SELECT low, high FROM bounds WHERE counter = 'x'"
                ).fetchone(),
                (0, 3),
            )
            self.assertEqual(
                db.execute("SELECT COUNT(*) FROM receipts").fetchone()[0], 1
            )

        # Reverse ordering: the backfill commits first, a widening bounds
        # change lands afterwards; both effects are present with no conflict.
        path2 = Path(self.tmp.name) / "reverse.sqlite"
        other = Intake(path2)
        other.apply("seed", "x", 2)
        other.set_bounds("x", 0, 4)
        gated2 = SyncedIntake(path2, "backfill2")
        result = {}

        def backfill_first():
            result["backfill"] = gated2.apply_backfill(SCENARIO_LANES)

        worker = threading.Thread(target=backfill_first)
        worker.start()
        gated2.wait_for_gate(5)

        def widen():
            Intake(path2).set_bounds("x", 0, 5)

        wider = threading.Thread(target=widen)
        wider.start()
        gated2.release_gate()
        worker.join(5)
        wider.join(5)
        self.assertFalse(worker.is_alive() or wider.is_alive())
        self.assertEqual(other.value("x"), 4)
        with closing(sqlite3.connect(path2)) as db:
            self.assertEqual(
                db.execute(
                    "SELECT low, high FROM bounds WHERE counter = 'x'"
                ).fetchone(),
                (0, 5),
            )
            self.assertEqual(
                db.execute("SELECT COUNT(*) FROM receipts").fetchone()[0], 6
            )
