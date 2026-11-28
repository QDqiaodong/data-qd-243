"""Acceptance tests for overlapping metering groups and group ceilings.

Covers ``replace_scopes`` / ``scope_value`` and ``ScopeLimitExceeded``:
deduplicating counters reachable along several group paths, reading any
configured group, immediate re-parenting without stopping intake, commit-time
ceilings for single writes, backfills and reservation starts, all-or-nothing
rollback, cross-connection visibility, and the large overlapping layout
without per-pair storage or whole-group rescans per write.
"""
import sqlite3
import threading
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from intake import Intake, Receipt, ScopeLimitExceeded


def scopes_of(**members):
    return {name: list(edges) for name, edges in members.items()}


BASE_SCOPES = {
    "left": [("counter", "x")],
    "right": [("counter", "x"), ("counter", "y")],
    "fleet": [("scope", "left"), ("scope", "right")],
}
BASE_CEILINGS = {"fleet": 5}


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


class ScopeConfigTest(TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.path = Path(self.tmp.name) / "scopes.sqlite"
        self.store = Intake(self.path)

    def tearDown(self):
        self.tmp.cleanup()

    def test_validation_leaves_previous_configuration(self):
        self.store.apply("seed", "x", 1)
        self.store.replace_scopes(BASE_SCOPES, BASE_CEILINGS)
        good = self.store.scope_value("fleet")
        self.assertEqual(good, 1)

        bad_requests = [
            ("not a dict", {}),
            ({}, "not a dict"),
            ({"a": "xx"}, {}),
            ({"a": [("counter",)]}, {}),
            ({"a": [("bad", "x")]}, {}),
            ({"a": [("counter", "x"), ("counter", "x")]}, {}),
            ({"a": [("scope", "missing")]}, {}),
            ({"a": [("scope", "b")], "b": [("scope", "a")]}, {}),
            ({"a": [("counter", "x")]}, {"missing": 1}),
            ({"a": [("counter", "x")]}, {"a": True}),
            ({"a": [("counter", "x")]}, {"a": 1.5}),
            ({"a": [("counter", "x")]}, {"a": 1 << 63}),
            ({f"a{i}": [("counter", "x")] for i in range(9)},
             {f"a{i}": 100 for i in range(9)}),
            ({f"s{i}": [] for i in range(1025)}, {}),
            ({"a": [("counter", f"c{i}") for i in range(8193)]}, {}),
            ({1: []}, {}),
            ({"a": [["counter", "x\0"]]}, {}),
        ]
        for scopes, ceilings in bad_requests:
            with self.assertRaises(ValueError):
                self.store.replace_scopes(scopes, ceilings)
        # The earlier configuration still serves queries unchanged.
        self.assertEqual(self.store.scope_value("fleet"), 1)
        self.assertEqual(self.store.scope_value("left"), 1)

    def test_empty_configuration_and_empty_groups(self):
        self.assertIsNone(self.store.replace_scopes({}, {}))
        self.assertIsNone(self.store.replace_scopes({"empty": []}, {}))
        self.store.apply("seed", "x", 2)
        self.assertEqual(self.store.scope_value("empty"), 0)
        self.assertIsNone(self.store.replace_scopes({"empty": []}, {}))
        self.assertEqual(self.store.scope_value("empty"), 0)
        with self.assertRaises(ValueError):
            self.store.scope_value("absent")

    def test_deep_chain_and_cycles(self):
        # A 1,024-scope chain is legal and its wiring is bounded by the
        # direct memberships, not by the closure size.
        chain = {
            f"s{i}": [("scope", f"s{i + 1}")] for i in range(1023)
        }
        chain["s1023"] = [("counter", "x")]
        self.store.apply("deep", "x", 2)
        self.store.replace_scopes(chain, {"s0": 2})
        self.assertEqual(self.store.scope_value("s0"), 2)
        self.assertEqual(self.store.scope_value("s512"), 2)
        with self.assertRaises(ScopeLimitExceeded):
            self.store.apply("more", "x", 1)
        for cyclic in (
            {"a": [("scope", "b")], "b": [("scope", "a")]},
            {"a": [("scope", "a")]},
            {"a": [("scope", "b")], "b": [("scope", "c")],
             "c": [("scope", "a")]},
        ):
            with self.assertRaises(ValueError):
                self.store.replace_scopes(cyclic, {})
        self.assertEqual(self.store.scope_value("s0"), 2)

    def test_unknown_scope_raises_and_missing_counters_are_zero(self):
        self.store.replace_scopes({"g": [("counter", "never")]}, {})
        self.assertEqual(self.store.scope_value("g"), 0)
        with self.assertRaises(ValueError):
            self.store.scope_value("nope")
        with self.assertRaises(ValueError):
            self.store.scope_value("bad\0name")

    def test_overlapping_paths_count_a_counter_once(self):
        self.store.apply("a", "x", 3)
        self.store.apply("b", "y", 1)
        self.store.replace_scopes(
            {
                "left": [("counter", "x")],
                "right": [("counter", "x"), ("counter", "y")],
                "fleet": [("scope", "left"), ("scope", "right")],
                "deep": [("scope", "fleet"), ("counter", "x")],
            },
            {},
        )
        self.assertEqual(self.store.scope_value("fleet"), 4)
        self.assertEqual(self.store.scope_value("right"), 4)
        self.assertEqual(self.store.scope_value("deep"), 4)
        # Negative counters are added exactly, and the sum is not clamped.
        self.store.apply("neg", "y", -10)
        self.assertEqual(self.store.scope_value("fleet"), -6)

    def test_sums_are_exact_beyond_64_bits(self):
        big = (1 << 63) - 1
        for token, counter, delta in (
            ("a", "x", big), ("b", "y", big), ("c", "z", big)
        ):
            self.store.apply(token, counter, delta)
        self.store.replace_scopes(
            {"g": [("counter", "x"), ("counter", "y"), ("counter", "z")]},
            {},
        )
        self.assertEqual(self.store.scope_value("g"), 3 * big)

    def test_configuration_and_values_survive_reopen(self):
        self.store.apply("a", "x", 3)
        self.store.apply("b", "y", 1)
        self.store.replace_scopes(BASE_SCOPES, BASE_CEILINGS)
        reopened = Intake(self.path)
        self.assertEqual(reopened.scope_value("fleet"), 4)
        with self.assertRaises(ScopeLimitExceeded):
            reopened.apply("c", "x", 2)  # 3 + 1 + 2 > 5


class ScopeAcceptanceScenarioTest(TestCase):
    """The written acceptance walk-through for query and re-parenting."""

    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.path = Path(self.tmp.name) / "acceptance.sqlite"
        self.store = Intake(self.path)
        self.store.apply("sx", "x", 3)
        self.store.apply("sy", "y", 1)
        self.store.replace_scopes(BASE_SCOPES, BASE_CEILINGS)

    def tearDown(self):
        self.tmp.cleanup()

    def test_reparenting_switch_and_restore(self):
        store = self.store
        self.assertEqual(store.scope_value("fleet"), 4)
        self.assertEqual(store.apply("first", "x", 1), Receipt(4))

        # Remove fleet -> left over another connection: fleet -> right still
        # sums x and y, exactly 5, so the switch itself is allowed.
        other = Intake(self.path)
        other.replace_scopes(
            {
                "left": [("counter", "x")],
                "right": [("counter", "x"), ("counter", "y")],
                "fleet": [("scope", "right")],
            },
            BASE_CEILINGS,
        )
        self.assertEqual(store.scope_value("fleet"), 5)
        with self.assertRaises(ScopeLimitExceeded):
            store.apply("next", "x", 1)

        # Point fleet straight at y: the same rejected token now commits.
        other.replace_scopes(
            {
                "left": [("counter", "x")],
                "right": [("counter", "x"), ("counter", "y")],
                "fleet": [("counter", "y")],
            },
            BASE_CEILINGS,
        )
        self.assertEqual(store.apply("next", "x", 1), Receipt(5))

        reopened = Intake(self.path)
        self.assertEqual(reopened.scope_value("fleet"), 1)
        self.assertEqual(reopened.scope_value("right"), 6)
        self.assertEqual(reopened.apply("first", "x", 1), Receipt(4))

        # Restoring the original layout (which reaches x) is over the ceiling.
        with self.assertRaises(ScopeLimitExceeded):
            reopened.replace_scopes(BASE_SCOPES, BASE_CEILINGS)
        # The old layout keeps serving: +5 to y is refused (fleet=1, ceiling
        # 5, so 1 + 5 > 5), while +1 to x commits because fleet no longer
        # reaches x.
        with self.assertRaises(ScopeLimitExceeded):
            reopened.apply("y5", "y", 5)
        self.assertEqual(reopened.apply("xmore", "x", 1), Receipt(6))
        self.assertEqual(reopened.scope_value("fleet"), 1)
        # No single-counter bound was ever configured in this scenario.
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(
                db.execute("SELECT COUNT(*) FROM bounds").fetchone()[0], 0
            )

    def test_rejected_switch_keeps_old_configuration_and_no_receipts(self):
        before = self.store.value("x")
        with self.assertRaises(ScopeLimitExceeded):
            self.store.replace_scopes(
                {"fleet": [("counter", "x"), ("counter", "y")]}, {"fleet": 3}
            )
        self.assertEqual(self.store.scope_value("fleet"), 4)
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(
                db.execute("SELECT COUNT(*) FROM receipts").fetchone()[0], 2
            )
        self.assertEqual(self.store.value("x"), before)

    def test_configuration_change_is_not_a_counter_change(self):
        self.store.enable_feed(10)
        self.store.subscribe("audit")
        before = self.store.retained_changes()
        self.store.replace_scopes(
            {"other": [("counter", "x")]}, {"other": 100}
        )
        self.assertEqual(self.store.retained_changes(), before)
        self.assertEqual(self.store.pull("audit"), None)


class ScopeCommitRulesTest(TestCase):
    """Commit-time ceilings: single writes, backfill end state, reservation
    starts, replay identity and multi-connection atomicity."""

    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.path = Path(self.tmp.name) / "commit.sqlite"
        self.store = Intake(self.path)
        self.store.apply("sx", "x", 3)
        self.store.apply("sy", "y", 1)
        self.store.replace_scopes(BASE_SCOPES, BASE_CEILINGS)

    def tearDown(self):
        self.tmp.cleanup()

    def test_backfill_uses_committed_end_state_not_intermediates(self):
        self.store.apply("first", "x", 1)
        # y: 1 -> 3 -> 1. The intermediate 3 is not constrained; fleet ends
        # at 4 <= 5 and the batch commits.
        results = self.store.apply_backfill(
            [[("up", "y", 2), ("down", "y", -2)]]
        )
        self.assertEqual(
            results, [("up", Receipt(3)), ("down", Receipt(1))]
        )
        self.assertEqual(self.store.scope_value("fleet"), 5)
        # Without the compensating decrement the end state is over the limit.
        before = self.store.value("y")
        with self.assertRaises(ScopeLimitExceeded):
            self.store.apply_backfill([[("only", "y", 2)]])
        self.assertEqual(self.store.value("y"), before)
        self.assertEqual(self.store.scope_value("fleet"), 5)
        # The rejected batch left no receipt behind.
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(
                db.execute(
                    "SELECT COUNT(*) FROM receipts WHERE token = 'only'"
                ).fetchone()[0],
                0,
            )

    def test_backfill_over_ceiling_but_other_errors_keep_precedence(self):
        self.store.apply("first", "x", 1)
        # A single-counter bound still produces its own NoBackfillOrder /
        # BoundsExceeded behaviour rather than a group-ceiling error.
        self.store.set_bounds("q", 0, 1)
        with self.assertRaises(Exception) as caught:
            self.store.apply_backfill([[("q1", "q", 5)]])
        self.assertEqual(type(caught.exception).__name__, "NoBackfillOrder")
        with self.assertRaises(ScopeLimitExceeded):
            self.store.apply("late", "x", 2)

    def test_replay_is_not_a_new_count(self):
        self.store.apply("first", "x", 1)
        self.assertEqual(self.store.scope_value("fleet"), 5)
        with self.assertRaises(ValueError):
            self.store.apply("first", "x", 5)
        # A brand-new token that would overflow the group is refused and does
        # not consume itself.
        with self.assertRaises(ScopeLimitExceeded):
            self.store.apply("blocked", "x", 1)
        self.store.replace_scopes(BASE_SCOPES, {"fleet": 6})
        self.assertEqual(self.store.apply("blocked", "x", 1), Receipt(5))
        self.assertEqual(self.store.scope_value("fleet"), 6)

    def test_reservation_start_respects_group_ceiling(self):
        self.store.apply("first", "x", 1)  # x = 4, fleet = 5
        self.store.set_bounds("x", 0, 10)
        rid = self.store.reserve_slots(["x"])
        with self.assertRaises(ScopeLimitExceeded):
            self.store.start_reserved(rid, "start-x")
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(
                db.execute(
                    "SELECT status FROM reservations WHERE id = ?", (rid,)
                ).fetchone()[0],
                "pending",
            )
        # Removing x's last path to fleet frees the same reservation id/token.
        self.store.replace_scopes(
            {
                "left": [("counter", "x")],
                "right": [("counter", "x"), ("counter", "y")],
                "fleet": [("counter", "y")],
            },
            BASE_CEILINGS,
        )
        pool, receipt = self.store.start_reserved(rid, "start-x")
        self.assertEqual((pool, receipt), ("x", Receipt(5)))
        self.assertEqual(self.store.value("x"), 5)

    def test_group_ceiling_does_not_apply_to_reservation_application(self):
        # The ceiling is a metering rule at real commit time; a pending
        # reservation only needs a feasible pool and is not blocked by it.
        self.store.set_bounds("x", 0, 10)
        rid = self.store.reserve_slots(["x"])
        self.assertIsInstance(rid, int)

    def test_failed_receipt_insert_rolls_back_counters_and_totals(self):
        # Even with a group total maintained incrementally, a failure later in
        # the transaction must leave both the counter and the group reading
        # the old value, seen from a separate connection.
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("""
                CREATE TRIGGER reject_receipt BEFORE INSERT ON receipts
                BEGIN SELECT RAISE(ABORT, 'fixture failure'); END
            """)
        with self.assertRaises(sqlite3.IntegrityError):
            self.store.apply("faulty", "x", -1)
        other = Intake(self.path)
        self.assertEqual(other.scope_value("fleet"), 4)
        self.assertEqual(other.value("x"), 3)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("DROP TRIGGER reject_receipt")
        self.assertEqual(other.apply("faulty", "x", -1), Receipt(2))
        self.assertEqual(other.scope_value("fleet"), 3)

    def test_group_ceiling_does_not_replace_single_counter_bounds(self):
        self.store.apply("first", "x", 1)
        self.store.set_bounds("x", 0, 4)
        with self.assertRaises(Exception) as caught:
            self.store.apply("bound", "x", 1)  # x would be 5 > 4
        self.assertEqual(type(caught.exception).__name__, "BoundsExceeded")
        # Group 5 is fine at x=4; the counter bound is the one that bites.
        self.assertEqual(self.store.value("x"), 4)


class ScopeConcurrencyTest(TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.path = Path(self.tmp.name) / "concurrent.sqlite"
        self.store = Intake(self.path)

    def tearDown(self):
        self.tmp.cleanup()

    def test_config_switch_serializes_with_a_write(self):
        self.store.apply("sx", "x", 3)
        self.store.apply("sy", "y", 1)
        self.store.replace_scopes(BASE_SCOPES, {"fleet": 10})
        gated = SyncedIntake(self.path, "switch")
        outcome = {}

        def write_first():
            outcome["write"] = gated.apply("w", "x", 4)  # x = 7

        writer = threading.Thread(target=write_first)
        writer.start()
        gated.wait_for_gate(5)

        def swap():
            try:
                outcome["swap"] = Intake(self.path).replace_scopes(
                    BASE_SCOPES, BASE_CEILINGS  # fleet = 8 > 5 now
                )
            except Exception as exc:  # noqa: BLE001 - recorded for assertion
                outcome["swap_error"] = exc

        swapper = threading.Thread(target=swap)
        swapper.start()
        gated.release_gate()
        writer.join(5)
        swapper.join(5)
        self.assertEqual(outcome["write"], Receipt(7))
        self.assertIsInstance(outcome["swap_error"], ScopeLimitExceeded)
        self.assertEqual(Intake(self.path).scope_value("fleet"), 8)

    def test_reparenting_is_visible_to_query_and_write_immediately(self):
        self.store.apply("a", "x", 4)
        self.store.apply("b", "y", 1)
        self.store.replace_scopes(BASE_SCOPES, BASE_CEILINGS)
        reader = Intake(self.path)
        self.assertEqual(reader.scope_value("fleet"), 5)
        writer = Intake(self.path)
        holder = SyncedIntake(self.path, "hold")
        state = {}

        def hold():
            try:
                state["result"] = holder.apply("blocked", "x", 1)
            except Exception as exc:  # noqa: BLE001 - recorded for assertion
                state["error"] = exc

        def swap():
            try:
                Intake(self.path).replace_scopes(
                    {"left": [("counter", "x")], "right": [("counter", "x"),
                     ("counter", "y")], "fleet": [("counter", "y")]},
                    BASE_CEILINGS,
                )
            except Exception as exc:  # noqa: BLE001 - recorded for assertion
                state["swap_error"] = exc

        worker = threading.Thread(target=hold)
        worker.start()
        holder.wait_for_gate(5)
        swapper = threading.Thread(target=swap)
        swapper.start()
        holder.release_gate()
        worker.join(5)
        swapper.join(5)
        self.assertNotIn("swap_error", state)
        # The write started under the old layout, so it keeps the old limit.
        self.assertIn("error", state)
        self.assertIsInstance(state["error"], ScopeLimitExceeded)
        self.assertEqual(reader.scope_value("fleet"), 1)
        self.assertEqual(reader.scope_value("right"), 5)
        self.assertEqual(writer.apply("now", "x", 1), Receipt(5))
        self.assertEqual(reader.scope_value("right"), 6)


class LargeOverlappingScopeTest(TestCase):
    """4,096 counters behind one shared base, two middle scopes and 1,000
    metered-capable top scopes. Writes must be cheap and storage bounded."""

    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.path = Path(self.tmp.name) / "large.sqlite"
        self.store = Intake(self.path)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.executemany(
                "INSERT INTO counters(name, value) VALUES (?, 1)",
                [(f"m{i}",) for i in range(4096)],
            )
        self.scopes = {"base": [("counter", f"m{i}") for i in range(4096)],
                       "mid1": [("scope", "base")],
                       "mid2": [("scope", "base")]}
        for k in range(1000):
            self.scopes[f"top{k}"] = [("scope", "mid1"), ("scope", "mid2")]

    def tearDown(self):
        self.tmp.cleanup()

    def _used_pages_bytes(self):
        with closing(sqlite3.connect(self.path)) as db:
            page_size = db.execute("PRAGMA page_size").fetchone()[0]
            page_count = db.execute("PRAGMA page_count").fetchone()[0]
            freelist = db.execute("PRAGMA freelist_count").fetchone()[0]
            return page_size * (page_count - freelist)

    def test_large_layout_write_cost_and_reparenting(self):
        reader = Intake(self.path)
        writer = Intake(self.path)
        before = self._used_pages_bytes()
        reader.replace_scopes(self.scopes, {"top0": 4224})
        after_config = self._used_pages_bytes()
        # Storing the direct layout is tiny; no per-(scope, counter) closure.
        self.assertLess(after_config - before, 2 * 1024 * 1024)
        self.assertEqual(reader.scope_value("top1"), 4096)

        callbacks = [0]

        def count_progress():
            callbacks[0] += 1
            return 0

        original = writer._connect

        def connect():
            db = original()
            db.set_progress_handler(count_progress, 100)
            return db

        writer._connect = connect
        try:
            for i in range(128):
                writer.apply(f"w{i}", "m0", 1)
            self.assertLessEqual(callbacks[0], 10000)
            with self.assertRaises(ScopeLimitExceeded):
                writer.apply("w128", "m0", 1)
        finally:
            writer._connect = original
        self.assertEqual(reader.scope_value("top999"), 4224)
        self.assertLess(
            self._used_pages_bytes() - before, 2 * 1024 * 1024
        )

        # Reparent only the metered top scope; the rejected token succeeds and
        # other top scopes still include m0 live.
        reparented = dict(self.scopes)
        reparented["top0"] = [("counter", "m4095")]
        reader.replace_scopes(reparented, {"top0": 4224})
        self.assertEqual(writer.apply("w128", "m0", 1), Receipt(130))
        self.assertEqual(reader.scope_value("top999"), 4225)
        self.assertEqual(reader.scope_value("top0"), 1)  # only m4095
        self.assertLess(
            self._used_pages_bytes() - before, 2 * 1024 * 1024
        )
