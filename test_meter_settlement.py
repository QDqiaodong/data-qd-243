"""Acceptance tests for wrapping-register meter settlement.

Covers meter registration, gap-tolerant sample buffering, modulus-aware
preview/settlement, idempotent settlement retries, persistence, cross-
connection atomicity, integration with the existing counter/feed/bounds/
scope rules and the per-process SQLite virtual-machine instruction budget.
"""
import json
import sqlite3
import subprocess
import sys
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
    MeterBufferFull,
    MeterGap,
    MeterSampleConflict,
    MeterSealed,
    Receipt,
    ReservationBlocked,
    ScopeLimitExceeded,
)

MAX_TICK = (1 << 31) - 1


class MeterRegistrationTest(TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.store = Intake(Path(self.tmp.name) / "m.sqlite")

    def tearDown(self):
        self.tmp.cleanup()

    def test_registration_keeps_counter_unchanged_and_returns_none(self):
        self.store.apply("seed", "pulses", 7)
        self.assertIsNone(
            self.store.register_meter("dev", "pulses", 100, 3, 0, 90)
        )
        self.assertEqual(self.store.value("pulses"), 7)

    def test_separate_devices_may_share_one_counter(self):
        self.store.register_meter("a", "shared", 100, 3, 0, 0)
        self.store.register_meter("b", "shared", 100, 3, 0, 0)

    def test_duplicate_name_rejected(self):
        self.store.register_meter("dev", "pulses", 100, 3, 0, 0)
        with self.assertRaises(ValueError):
            self.store.register_meter("dev", "other", 100, 3, 0, 0)

    def test_at_most_16_meters_per_database(self):
        for i in range(16):
            self.store.register_meter(f"d{i}", "c", 100, 3, 0, 0)
        with self.assertRaises(ValueError):
            self.store.register_meter("d16", "c", 100, 3, 0, 0)

    def test_names_follow_identifier_rules(self):
        for bad in ("", "x" * 97, "bad\0name"):
            with self.assertRaises(ValueError):
                self.store.register_meter(bad, "c", 100, 3, 0, 0)
        with self.assertRaises(ValueError):
            self.store.register_meter("dev", "bad\0c", 100, 3, 0, 0)

    def test_numeric_field_validation_and_booleans_rejected(self):
        base = dict(counter="c", modulus=100, max_gap=3, tick=0, reading=0)
        bad_calls = [
            dict(name="m1", modulus=1),
            dict(name="m2", modulus=1 << 31),
            dict(name="m3", max_gap=0),
            dict(name="m4", max_gap=1025),
            dict(name="m5", tick=-1),
            dict(name="m6", tick=1 << 31),
            dict(name="m7", reading=100),
            dict(name="m8", reading=-1),
        ]
        for overrides in bad_calls:
            kwargs = dict(base)
            kwargs.update(overrides)
            with self.assertRaises(ValueError):
                self.store.register_meter(**kwargs)
        for boolean_field in ("modulus", "max_gap", "tick", "reading"):
            kwargs = dict(base, name=f"bool-{boolean_field}")
            kwargs[boolean_field] = True
            with self.assertRaises(ValueError):
                self.store.register_meter(**kwargs)
        for bad in (2.0, "100"):
            with self.assertRaises(ValueError):
                self.store.register_meter("x", "c", bad, 3, 0, 0)
        with self.assertRaises((TypeError, ValueError)):
            self.store.register_meter("n", "c", None, 3, 0, 0)

    def test_extreme_but_valid_fields_accepted(self):
        self.store.register_meter(
            "lo", "c", 2, 1, 0, 1
        )
        self.store.register_meter(
            "hi", "c", (1 << 31) - 1, 1024, MAX_TICK, (1 << 31) - 2
        )

    def test_unknown_meter_is_value_error(self):
        with self.assertRaises(ValueError):
            self.store.record_meter_samples("ghost", [(1, 1)])
        with self.assertRaises(ValueError):
            self.store.meter_usage("ghost", 1)
        with self.assertRaises(ValueError):
            self.store.settle_meter("ghost", 1, "t")


class SampleRecordingTest(TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.store = Intake(Path(self.tmp.name) / "m.sqlite")
        self.store.register_meter("dev", "pulses", 100, 9, 0, 90)

    def tearDown(self):
        self.tmp.cleanup()

    def test_unordered_batch_deduplicates_and_counts_new_points(self):
        added = self.store.record_meter_samples(
            "dev", [(9, 20), (6, 10), (2, 5), (8, 15)]
        )
        self.assertEqual(added, 4)
        # Identical retry of a subset adds nothing but is accepted.
        self.assertEqual(
            self.store.record_meter_samples('dev', [(6, 10), (2, 5)]), 0
        )

    def test_tuple_inputs_accepted(self):
        self.assertEqual(
            self.store.record_meter_samples(
                "dev", tuple([(7, 1), (8, 2)])
            ),
            2,
        )

    def test_batch_shape_bounds(self):
        with self.assertRaises(ValueError):
            self.store.record_meter_samples("dev", [])
        with self.assertRaises(ValueError):
            self.store.record_meter_samples("dev", [(1, 1)] * 257)
        with self.assertRaises(ValueError):
            self.store.record_meter_samples("dev", [(1, 1, 2)])
        with self.assertRaises(ValueError):
            self.store.record_meter_samples("dev", "not-a-list")
        with self.assertRaises(ValueError):
            self.store.record_meter_samples("dev", [("7", 1)])

    def test_duplicate_tick_inside_batch_rejected(self):
        with self.assertRaises(ValueError):
            self.store.record_meter_samples('dev', [(7, 1), (7, 2)])

    def test_conflicting_reading_for_known_tick_rejects_whole_batch(self):
        self.store.record_meter_samples('dev', [(7, 1), (8, 2)])
        with self.assertRaises(MeterSampleConflict):
            self.store.record_meter_samples('dev', [(7, 9), (9, 3)])
        # The otherwise-new point from the rejected batch must not exist.
        with self.assertRaises(ValueError):
            self.store.meter_usage("dev", 9)

    def test_sealed_tick_rejects_and_precedence_over_conflict(self):
        # The baseline tick itself is closed.
        with self.assertRaises(MeterSealed):
            self.store.record_meter_samples('dev', [(0, 90)])
        # Even when the same batch carries an otherwise-valid new point.
        with self.assertRaises(MeterSealed):
            self.store.record_meter_samples('dev', [(0, 90), (9, 20)])
        self.assertEqual(
            self.store.record_meter_samples('dev', [(9, 20)]), 1
        )

    def test_sealed_after_settlement_and_late_sample_cannot_rewrite(self):
        # max_gap is 3 so the tick-6 to tick-9 pair is allowed.
        self.store.record_meter_samples('dev', [(6, 95), (9, 5)])
        self.store.settle_meter("dev", 6, "seg")
        with self.assertRaises(MeterSealed):
            self.store.record_meter_samples('dev', [(6, 95)])
        with self.assertRaises(MeterSealed):
            self.store.record_meter_samples('dev', [(0, 90)])
        # The later sample survived: 95 -> 5 modulo 100 is 10.
        self.assertEqual(self.store.meter_usage("dev", 9), 10)

    def test_buffer_cap_8192_excluding_baseline(self):
        # Baseline tick is 0; fill exactly 8192 unsettled points.
        batch = 256
        total = 8192
        ticks = list(range(1, 1 + total))
        for i in range(0, total, batch):
            chunk = [(t, t % 100) for t in ticks[i:i + batch]]
            self.assertEqual(
                self.store.record_meter_samples("dev", chunk), len(chunk)
            )
        with self.assertRaises(MeterBufferFull):
            self.store.record_meter_samples(
                "dev", [(1 + total, (1 + total) % 100)]
            )
        # Settling one point frees exactly one slot.
        self.store.settle_meter("dev", 1, "seg-0")
        self.assertEqual(
            self.store.record_meter_samples(
                "dev", [(1 + total, (1 + total) % 100)]
            ),
            1,
        )

    def test_invalid_reading_for_modulus(self):
        with self.assertRaises(ValueError):
            self.store.record_meter_samples('dev', [(6, 100)])
        with self.assertRaises(ValueError):
            self.store.record_meter_samples('dev', [(6, True)])


class PreviewContractTest(TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.store = Intake(Path(self.tmp.name) / "m.sqlite")
        self.store.register_meter("dev", "pulses", 100, 3, 0, 90)

    def tearDown(self):
        self.tmp.cleanup()

    def test_pairwise_modular_usage_including_wraparound(self):
        self.store.record_meter_samples(
            "dev", [(9, 20), (6, 10), (2, 5), (4, 95)]
        )
        # Pairs from baseline (0,90): 90->5=15, 5->95=90, 95->10=15 = 120.
        self.assertEqual(self.store.meter_usage("dev", 6), 120)

    def test_gap_detected_between_any_adjacent_pair(self):
        self.store.record_meter_samples('dev', [(2, 5), (6, 10), (9, 20)])
        with self.assertRaises(MeterGap):
            self.store.meter_usage("dev", 9)
        # The prefix ending before the gap previews fine.
        self.assertEqual(self.store.meter_usage("dev", 2), 15)

    def test_endpoint_difference_alone_is_never_used(self):
        # Endpoints alone would give (20-90)%100 = 30, which must be wrong.
        self.store.record_meter_samples('dev', [(2, 5), (4, 95), (6, 10)])
        self.assertEqual(self.store.meter_usage("dev", 6), 120)

    def test_preview_does_not_change_counter_or_buffer(self):
        self.store.apply("seed", "pulses", 7)
        self.store.record_meter_samples('dev', [(2, 5), (4, 95), (6, 10)])
        self.assertEqual(self.store.meter_usage("dev", 6), 120)
        self.assertEqual(self.store.meter_usage("dev", 6), 120)
        self.assertEqual(self.store.value("pulses"), 7)

    def test_preview_validation(self):
        self.store.record_meter_samples('dev', [(2, 5)])
        with self.assertRaises(MeterSealed):
            self.store.meter_usage("dev", 0)
        with self.assertRaises(ValueError):
            self.store.meter_usage("dev", 3)
        with self.assertRaises(ValueError):
            self.store.meter_usage("dev", "2")
        with self.assertRaises(ValueError):
            self.store.meter_usage("dev", True)

    def test_zero_usage_segment_previews_zero(self):
        self.store.register_meter("flat", "pulses", 100, 3, 0, 40)
        self.store.record_meter_samples("flat", [(1, 40), (2, 40)])
        self.assertEqual(self.store.meter_usage("flat", 2), 0)


class SettleAcceptanceTest(TestCase):
    """The end-to-end scenario from the specification."""

    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.path = Path(self.tmp.name) / "m.sqlite"
        self.store = Intake(self.path)

    def tearDown(self):
        self.tmp.cleanup()

    def test_full_settlement_lifecycle(self):
        store = self.store
        store.apply("seed", "pulses", 7)
        store.register_meter("dev", "pulses", 100, 3, 0, 90)
        store.record_meter_samples('dev', [(9, 20), (6, 10), (2, 5)])

        with self.assertRaises(MeterGap):
            store.settle_meter("dev", 6, "tok-1")
        self.assertEqual(store.value("pulses"), 7)

        store.record_meter_samples('dev', [(4, 95)])
        self.assertEqual(store.meter_usage("dev", 6), 120)

        store.set_bounds("pulses", -(1 << 63), 126)
        with self.assertRaises(BoundsExceeded):
            store.settle_meter("dev", 6, "tok-1")
        # Bounds rejection consumes neither token nor baseline.
        self.assertEqual(store.meter_usage("dev", 6), 120)
        store.set_bounds("pulses", -(1 << 63), 1000)

        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                "CREATE TRIGGER reject_receipt BEFORE INSERT ON receipts "
                "BEGIN SELECT RAISE(ABORT, 'fixture failure'); END"
            )
        with self.assertRaises(sqlite3.IntegrityError):
            store.settle_meter("dev", 6, "tok-1")
        self.assertEqual(store.value("pulses"), 7)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("DROP TRIGGER reject_receipt")

        receipt = store.settle_meter("dev", 6, "tok-1")
        self.assertEqual(receipt, Receipt(127))
        self.assertEqual(store.value("pulses"), 127)

        # A late sample at a settled tick can never rewrite the segment.
        with self.assertRaises(MeterSealed):
            store.record_meter_samples('dev', [(4, 1)])

        # Reopen: the last successful settlement still replays exactly.
        reopened = Intake(self.path)
        self.assertEqual(
            reopened.settle_meter("dev", 6, "tok-1"), Receipt(127)
        )
        # Its token cannot start a new settlement, even at another tick.
        with self.assertRaises(KeyConflict):
            reopened.settle_meter("dev", 9, "tok-1")
        # Normal writes keep working and do not touch settlement state.
        reopened.apply("extra", "pulses", 5)
        self.assertEqual(reopened.meter_usage("dev", 9), 10)
        self.assertEqual(
            reopened.settle_meter("dev", 9, "tok-2"), Receipt(142)
        )
        self.assertEqual(reopened.value("pulses"), 142)

    def test_receipt_retry_via_apply_replays_without_resettlement(self):
        store = self.store
        store.register_meter("dev", "pulses", 100, 3, 0, 0)
        store.record_meter_samples('dev', [(1, 5), (2, 8)])
        receipt = store.settle_meter("dev", 2, "mtok")
        self.assertEqual(receipt, Receipt(8))
        # The ordinary entry replays the stored receipt for the same inputs.
        self.assertEqual(store.apply("mtok", "pulses", 8), Receipt(8))
        self.assertEqual(store.value("pulses"), 8)
        with self.assertRaises(KeyConflict):
            store.apply("mtok", "pulses", 9)

    def test_last_retry_takes_priority_over_sealed_baseline(self):
        store = self.store
        store.register_meter("dev", "pulses", 100, 3, 0, 0)
        store.record_meter_samples('dev', [(1, 5)])
        store.settle_meter("dev", 1, "seg")
        # Tick 1 is now sealed, yet the exact last-settlement retry still
        # returns the original receipt rather than raising MeterSealed.
        self.assertEqual(
            store.settle_meter("dev", 1, "seg"), Receipt(5)
        )

    def test_older_settlement_token_is_not_a_valid_retry(self):
        store = self.store
        store.register_meter("dev", "pulses", 100, 3, 0, 0)
        store.record_meter_samples('dev', [(1, 5), (2, 8), (3, 10)])
        store.settle_meter("dev", 1, "old")
        store.settle_meter("dev", 2, "new")
        with self.assertRaises(KeyConflict):
            store.settle_meter("dev", 3, "old")
        with self.assertRaises(KeyConflict):
            store.settle_meter("dev", 2, "old")

    def test_token_used_by_ordinary_apply_conflicts_with_settlement(self):
        store = self.store
        store.register_meter("dev", "pulses", 100, 3, 0, 0)
        store.record_meter_samples('dev', [(1, 5)])
        store.apply("shared", "other", 1)
        with self.assertRaises(KeyConflict):
            store.settle_meter("dev", 1, "shared")
        self.assertEqual(store.value("pulses"), 0)

    def test_zero_usage_still_posts_a_receipt(self):
        store = self.store
        store.register_meter("flat", "pulses", 100, 3, 0, 40)
        store.record_meter_samples("flat", [(1, 40), (2, 40)])
        receipt = store.settle_meter("flat", 2, "z")
        self.assertEqual(receipt, Receipt(0))
        # The token was consumed even though the delta was zero.
        with self.assertRaises(KeyConflict):
            store.apply("z", "pulses", 1)

    def test_token_charset_is_ascii_alnum_underscore_hyphen(self):
        store = self.store
        for index, good in enumerate(("a", "A1_b-2", "x" * 96)):
            name = f"ok-{index}"
            counter = f"counter-{index}"
            store.register_meter(name, counter, 100, 3, 0, 0)
            store.record_meter_samples(name, [(1, 5)])
            self.assertEqual(
                store.settle_meter(name, 1, good), Receipt(5)
            )
        for index, bad in enumerate(
            ("", "x" * 97, "producer/x", "a.b", "a b", "a\0b")
        ):
            name = f"bad-{index}"
            store.register_meter(name, "pulses", 100, 3, 0, 0)
            store.record_meter_samples(name, [(1, 5)])
            with self.assertRaises(ValueError):
                store.settle_meter(name, 1, bad)

    def test_settlement_advances_baseline_and_releases_capacity(self):
        store = self.store
        store.register_meter("dev", "pulses", 100, 1, 0, 0)
        ticks = list(range(1, 8193))
        for i in range(0, len(ticks), 256):
            store.record_meter_samples(
                "dev", [(t, t % 100) for t in ticks[i:i + 256]]
            )
        with self.assertRaises(MeterBufferFull):
            store.record_meter_samples("dev", [(8193, 93)])
        store.settle_meter("dev", 8191, "seg")
        # Tick 8192 stayed buffered and still participates in preview.
        self.assertEqual(store.meter_usage("dev", 8192), 1)
        self.assertEqual(
            store.record_meter_samples("dev", [(8193, 93)]), 1
        )


class MeterPersistenceTest(TestCase):
    def test_state_survives_reopen(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.sqlite"
            store = Intake(path)
            store.register_meter("dev", "pulses", 100, 3, 0, 90)
            store.record_meter_samples('dev', [(2, 5), (4, 95), (6, 10)])
            store.settle_meter("dev", 4, "seg")
            # 90 -> 5 = 15, 5 -> 95 = 90; the first segment totals 105.
            reopened = Intake(path)
            self.assertEqual(reopened.meter_usage("dev", 6), 15)
            self.assertEqual(
                reopened.settle_meter("dev", 4, "seg"), Receipt(105)
            )
            with self.assertRaises(MeterSealed):
                reopened.record_meter_samples("dev", [(4, 95)])
            with self.assertRaises(MeterSealed):
                reopened.meter_usage("dev", 4)
            self.assertEqual(
                reopened.settle_meter("dev", 6, "seg-2"), Receipt(120)
            )

    def test_legacy_database_opens_and_meter_tables_are_added(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "legacy.sqlite"
            # Build a database with the pre-meter layout only.
            with closing(sqlite3.connect(path)) as db:
                db.executescript("""
                    CREATE TABLE counters(name TEXT PRIMARY KEY, value INTEGER NOT NULL);
                    CREATE TABLE receipts(token TEXT PRIMARY KEY, counter TEXT NOT NULL,
                        delta INTEGER NOT NULL, value INTEGER NOT NULL);
                    INSERT INTO counters VALUES ('pulses', 3);
                """)
            store = Intake(path)
            self.assertEqual(store.value("pulses"), 3)
            store.register_meter("dev", "pulses", 100, 3, 0, 0)
            store.record_meter_samples('dev', [(1, 4)])
            self.assertEqual(store.meter_usage("dev", 1), 4)
            self.assertEqual(store.settle_meter("dev", 1, "t"), Receipt(7))


class MeterBudgetAcceptanceTest(TestCase):
    """Scenario 2: restart-safe local query budget of 24,000 VM instructions."""

    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.path = Path(self.tmp.name) / "budget.sqlite"
        store = Intake(self.path)
        store.register_meter("dev", "pulses", 100, 1, 0, 0)
        samples = [
            (tick, tick % 100)
            for tick in range(1, 8192)
            if tick != 4096
        ]
        for i in range(0, len(samples), 256):
            store.record_meter_samples("dev", samples[i:i + 256])

    def tearDown(self):
        self.tmp.cleanup()

    def _run_driver(self, phase):
        env = dict(__import__("os").environ)
        env["PYTHONPATH"] = str(Path(__file__).resolve().parent)
        result = subprocess.run(
            [sys.executable, "-I",
             str(Path(__file__).resolve().parent / "meter_budget_driver.py"),
             str(self.path), phase],
            capture_output=True, text=True, env=env, check=True,
        )
        return json.loads(result.stdout.strip())

    def test_gap_preview_in_fresh_process_within_budget(self):
        info = self._run_driver("gap")
        self.assertLessEqual(info["vms"], 24000)

    def test_fill_missing_tick_and_preview_in_fresh_process(self):
        info = self._run_driver("fill")
        self.assertLessEqual(info["vms"], 24000)
        # And the resulting database now previews the full 8,191 usage.
        self.assertEqual(Intake(self.path).meter_usage("dev", 8191), 8191)


class SyncedMeterIntake(Intake):
    """Intake whose write transactions park at a named gate.

    Construction's own write transaction runs before the hook attribute is
    assigned, so it never reaches the gate; every later write parks exactly
    once until the test releases it.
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
            # Poll instead of blocking: an idle wait inside a progress-style
            # callback can be treated as an interrupt on some SQLite builds.
            deadline = time.monotonic() + 30
            while not self._release.is_set():
                if time.monotonic() > deadline:
                    raise RuntimeError("test gate timed out")
                time.sleep(0.01)
            return 1

        db.create_function(f"gate_{self._gate}", 0, gate)
        return db

    def _hook(self, db):
        db.execute(f"SELECT gate_{self._gate}()")

    def wait_for_gate(self, timeout=5):
        if not self._entered.wait(timeout):
            raise RuntimeError("gate never reached")

    def release_gate(self):
        self._release.set()


class MeterConcurrencyTest(TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.path = Path(self.tmp.name) / "concurrent.sqlite"
        # Constructed before any gated transaction, so using it later never
        # contends with a parked write lock.
        self._recorder_store = Intake(self.path)

    def tearDown(self):
        self.tmp.cleanup()

    def _populate(self):
        store = Intake(self.path)
        store.register_meter("dev", "pulses", 100, 100, 0, 0)
        store.record_meter_samples(
            "dev", [(1, 5), (2, 8), (3, 10), (4, 12)]
        )
        return store

    def test_two_settlements_serialize_without_double_posting(self):
        self._populate()
        first = SyncedMeterIntake(self.path, 1)
        second = SyncedMeterIntake(self.path, 2)
        outcome = {}

        def run(store, kwargs, key):
            try:
                outcome[key] = store.settle_meter(**kwargs)
            except BaseException as exc:  # noqa: BLE001
                outcome[key] = exc

        t1 = threading.Thread(
            target=run,
            args=(first, dict(name="dev", through=2, token="a"), "first"),
        )
        t1.start()
        first.wait_for_gate()
        t2 = threading.Thread(
            target=run,
            args=(second, dict(name="dev", through=4, token="b"), "second"),
        )
        t2.start()
        # Give the second connection time to block on the write lock rather
        # than racing to acquire it before the first transaction parked.
        deadline = threading.Event()
        deadline.wait(0.2)
        first.release_gate()
        t1.join(5)
        second.wait_for_gate()
        second.release_gate()
        t2.join(5)
        self.assertEqual(outcome["first"], Receipt(8))
        self.assertEqual(outcome["second"], Receipt(12))
        self.assertEqual(Intake(self.path).value("pulses"), 12)

    def test_same_segment_same_token_concurrent_settlement_posts_once(self):
        self._populate()
        first = SyncedMeterIntake(self.path, 3)
        second = SyncedMeterIntake(self.path, 4)
        outcome = {}

        def run(store, key):
            try:
                outcome[key] = store.settle_meter("dev", 2, "same")
            except BaseException as exc:  # noqa: BLE001
                outcome[key] = exc

        t1 = threading.Thread(target=run, args=(first, "first"))
        t1.start()
        first.wait_for_gate()
        t2 = threading.Thread(target=run, args=(second, "second"))
        t2.start()
        deadline = threading.Event()
        deadline.wait(0.2)
        first.release_gate()
        t1.join(5)
        second.wait_for_gate()
        second.release_gate()
        t2.join(5)
        self.assertEqual(outcome, {"first": Receipt(8), "second": Receipt(8)})
        self.assertEqual(Intake(self.path).value("pulses"), 8)

    def test_recording_and_settlement_interleave_without_losing_samples(self):
        self._populate()
        settle_store = SyncedMeterIntake(self.path, 5)
        outcome = {}

        def settle():
            try:
                outcome["settle"] = settle_store.settle_meter(
                    "dev", 2, "seg"
                )
            except BaseException as exc:  # noqa: BLE001
                outcome["settle"] = exc

        t = threading.Thread(target=settle)
        t.start()
        settle_store.wait_for_gate()
        # Reuse an already-constructed store: building a fresh Intake here
        # would itself take the write lock that the parked settlement holds.
        recorder = self._recorder_store
        recorder_thread = threading.Thread(
            target=lambda: outcome.setdefault(
                "recorded", recorder.record_meter_samples("dev", [(5, 15)])
            )
        )
        recorder_thread.start()
        deadline = threading.Event()
        deadline.wait(0.2)
        settle_store.release_gate()
        t.join(5)
        recorder_thread.join(5)
        self.assertEqual(outcome["settle"], Receipt(8))
        self.assertEqual(outcome["recorded"], 1)
        self.assertEqual(Intake(self.path).meter_usage("dev", 5), 7)


class MeterRuleIntegrationTest(TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.path = Path(self.tmp.name) / "m.sqlite"
        self.store = Intake(self.path)

    def tearDown(self):
        self.tmp.cleanup()

    def _register(self, max_gap=3):
        self.store.register_meter(
            "dev", "pulses", 100, max_gap, 0, 0
        )
        # Every adjacent pair is one real pulse with no gaps.
        self.store.record_meter_samples(
            "dev", [(1, 1), (2, 2), (3, 3), (4, 4)]
        )

    def test_feed_full_rolls_back_settlement(self):
        self.store.enable_feed(2)
        self.store.subscribe("audit")
        self.store.apply("x1", "other", 1)
        self.store.apply("x2", "other", 1)
        self._register()
        with self.assertRaises(FeedFull):
            self.store.settle_meter("dev", 4, "seg")
        self.assertEqual(self.store.value("pulses"), 0)
        # Baseline did not move and the same token still works later.
        self.assertEqual(self.store.meter_usage("dev", 4), 4)

    def test_successful_settlement_is_delivered_to_subscribers(self):
        self.store.enable_feed(16)
        self.store.subscribe("audit")
        self._register()
        self.store.settle_meter("dev", 4, "seg")
        batch = self.store.pull("audit")
        self.assertEqual(
            batch["events"], [(1, "pulses", 4, 4)]
        )

    def test_scope_ceiling_blocks_settlement_atomically(self):
        self.store.replace_scopes(
            {"fleet": [("counter", "pulses")]}, {"fleet": 3}
        )
        self._register()
        with self.assertRaises(ScopeLimitExceeded):
            self.store.settle_meter("dev", 4, "seg")
        self.assertEqual(self.store.value("pulses"), 0)
        self.assertEqual(self.store.meter_usage("dev", 4), 4)

    def test_reservation_guard_blocks_settlement(self):
        # The registered counter is the reservation pool; its free capacity
        # is promised to a pending task and the settlement usage would leave
        # no feasible placement for that reservation.
        self.store.set_bounds("pulses", 0, 4)
        self.store.reserve_slots(["pulses"])
        self._register()
        with self.assertRaises(ReservationBlocked):
            self.store.settle_meter("dev", 4, "seg")
        self.assertEqual(self.store.value("pulses"), 0)

    def test_failed_settlement_keeps_buffer_and_token_usable(self):
        self._register()
        self.store.set_bounds("pulses", -(1 << 63), 3)
        with self.assertRaises(BoundsExceeded):
            self.store.settle_meter("dev", 4, "seg")
        self.store.set_bounds("pulses", -(1 << 63), 100)
        self.assertEqual(
            self.store.settle_meter("dev", 4, "seg"), Receipt(4)
        )

    def test_block_boundary_stitching_matches_pairwise_calculation(self):
        # Force samples across many 64-tick blocks, with gaps and wraparound.
        self.store.register_meter("wide", "pulses", 100, 5, 0, 0)
        samples = [(tick, (tick * 7) % 100) for tick in range(1, 300)]
        # Leave a deliberate hole between ticks 120 and 130.
        samples = [(t, r) for (t, r) in samples if not (121 <= t <= 129)]
        for i in range(0, len(samples), 256):
            self.store.record_meter_samples("wide", samples[i:i + 256])
        expected = 0
        prev_tick, prev_read = 0, 0
        gap_found = False
        for tick, reading in samples:
            if tick - prev_tick > 5:
                gap_found = True
            expected += (reading - prev_read) % 100
            prev_tick, prev_read = tick, reading
        self.assertTrue(gap_found)
        with self.assertRaises(MeterGap):
            self.store.meter_usage("wide", samples[-1][0])
        # Preview ending before the hole must equal the pairwise total.
        before_hole = [(t, r) for t, r in samples if t <= 120]
        prefix_usage = 0
        prev_tick, prev_read = 0, 0
        for tick, reading in before_hole:
            prefix_usage += (reading - prev_read) % 100
            prev_tick, prev_read = tick, reading
        self.assertEqual(
            self.store.meter_usage("wide", 120), prefix_usage
        )
        # Fill the hole; the full preview now equals the pairwise total.
        fill = [(tick, (tick * 7) % 100) for tick in range(121, 130)]
        self.store.record_meter_samples("wide", fill)
        full = 0
        prev_tick, prev_read = 0, 0
        for tick in range(1, 300):
            reading = (tick * 7) % 100
            full += (reading - prev_read) % 100
            prev_tick, prev_read = tick, reading
        self.assertEqual(
            self.store.meter_usage("wide", 299), full
        )
