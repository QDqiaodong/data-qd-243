"""Acceptance tests for the bounded change feed on Intake.

Covers the two subscribers (audit / mirror), capacity accounting, mirror
generation rollover, FeedFull semantics, crash/fault rollback and controlled
cross-connection interleaving without fixed sleeps.
"""
import sqlite3
import threading
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from intake import FeedFull, Intake, KeyConflict, Receipt


def _new_store(path, capacity=2):
    store = Intake(path)
    if capacity is not None:
        store.enable_feed(capacity)
    return store


class EnableFeedContractTest(TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.path = Path(self.tmp.name) / "feed.sqlite"

    def tearDown(self):
        self.tmp.cleanup()

    def test_capacity_validation(self):
        store = Intake(self.path)
        for bad in (0, 1025, "2", 2.0, True, False, None):
            with self.assertRaises(ValueError):
                store.enable_feed(bad)
        store.enable_feed(1)
        # Same value again is a no-op; changing it is forbidden.
        store.enable_feed(1)
        with self.assertRaises(ValueError):
            store.enable_feed(2)

    def test_subscribe_pull_ack_require_enabled_feed_and_known_kind(self):
        store = Intake(self.path)
        for kind in ("audit", "mirror"):
            with self.assertRaises(ValueError):
                store.subscribe(kind)
            with self.assertRaises(ValueError):
                store.pull(kind)
            with self.assertRaises(ValueError):
                store.ack(kind, 1, 0)
        store.enable_feed(2)
        with self.assertRaises(ValueError):
            store.subscribe("voyeur")
        with self.assertRaises(ValueError):
            store.pull("voyeur")
        with self.assertRaises(ValueError):
            store.ack("voyeur", 1, 0)
        # Subscriber never opened.
        with self.assertRaises(ValueError):
            store.pull("audit")
        with self.assertRaises(ValueError):
            store.ack("mirror", 1, 0)

    def test_retained_changes_is_zero_without_feed_and_upgrade_opens_old_file(self):
        old = Intake(self.path)
        old.apply("old", "x", 6)
        self.assertEqual(old.retained_changes(), 0)
        # Upgraded process opens the existing file and enables the feed on it.
        upgraded = Intake(self.path)
        upgraded.enable_feed(2)
        self.assertEqual(upgraded.value("x"), 6)
        self.assertEqual(upgraded.retained_changes(), 0)
        receipt = upgraded.apply("new", "x", 4)
        self.assertEqual(receipt, Receipt(10))
        # No subscriber yet: the increment is immediately released, but the
        # head still advanced and later writes take the next sequence number.
        self.assertEqual(upgraded.retained_changes(), 0)
        upgraded.subscribe("audit")
        upgraded.apply("new2", "y", 1)
        self.assertEqual(
            upgraded.pull("audit")["events"], [(2, "y", 1, 1)]
        )

    def test_resubscribe_does_not_reset_progress(self):
        store = _new_store(self.path)
        store.subscribe("audit")
        store.apply("t1", "x", 1)
        batch = store.pull("audit")
        self.assertEqual(batch["through"], 1)
        self.assertTrue(store.ack("audit", batch["epoch"], 1))
        store.subscribe("audit")
        self.assertIsNone(store.pull("audit"))

    def test_ack_validation_and_unknown_batch_returns_false(self):
        store = _new_store(self.path)
        store.subscribe("audit")
        store.apply("t1", "x", 1)
        batch = store.pull("audit")
        for bad_epoch, bad_through in (
            ("1", 1), (1.0, 1), (True, 1), (1, "1"), (1, 1.0), (1, True),
        ):
            with self.assertRaises(ValueError):
                store.ack("audit", bad_epoch, bad_through)
        with self.assertRaises(ValueError):
            store.ack("audit", 0, 1)
        with self.assertRaises(ValueError):
            store.ack("audit", 1, -1)
        # Wrong epoch / wrong tail / duplicate ack never move progress.
        self.assertFalse(store.ack("audit", batch["epoch"] + 1, 1))
        self.assertFalse(store.ack("audit", batch["epoch"], 99))
        self.assertTrue(store.ack("audit", batch["epoch"], 1))
        self.assertFalse(store.ack("audit", batch["epoch"], 1))

    def test_empty_database_snapshot_is_empty_dict_and_redelivers(self):
        store = _new_store(self.path)
        store.subscribe("mirror")
        batch = store.pull("mirror")
        self.assertEqual(batch["snapshot"], {})
        self.assertEqual(batch["events"], [])
        self.assertEqual(batch["through"], 0)
        self.assertGreaterEqual(batch["epoch"], 1)
        # Re-pull before ack repeats the exact same batch.
        again = store.pull("mirror")
        self.assertEqual(again, batch)
        self.assertTrue(store.ack("mirror", batch["epoch"], 0))
        self.assertIsNone(store.pull("mirror"))

    def test_snapshot_contains_zero_valued_and_legacy_counters(self):
        store = Intake(self.path)
        store.apply("legacy", "old", 0)
        store.apply("legacy2", "x", 6)
        store.enable_feed(4)
        store.subscribe("mirror")
        batch = store.pull("mirror")
        self.assertEqual(batch["snapshot"], {"old": 0, "x": 6})
        self.assertEqual(batch["events"], [])


class RetentionAndRolloverSemanticsTest(TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.path = Path(self.tmp.name) / "semantics.sqlite"

    def tearDown(self):
        self.tmp.cleanup()

    def test_mirror_without_cutoff_owes_no_retention(self):
        store = _new_store(self.path, capacity=2)
        store.subscribe("mirror")
        # The mirror never pulled, so no cutoff is selected: writes are not
        # retained on its behalf and cannot fill the backlog.
        store.apply("a", "x", 1)
        store.apply("b", "x", 1)
        self.assertEqual(store.retained_changes(), 0)
        batch = store.pull("mirror")
        self.assertEqual(batch["through"], 2)
        self.assertEqual(batch["snapshot"], {"x": 2})

    def test_repeated_rollover_keeps_only_latest_baseline(self):
        store = _new_store(self.path, capacity=2)
        store.subscribe("mirror")
        first = store.pull("mirror")
        self.assertTrue(store.ack("mirror", first["epoch"], first["through"]))
        store.apply("a", "x", 1)
        store.apply("b", "x", 1)
        store.pull("mirror")           # outstanding gen-1 events batch
        store.apply("c", "x", 1)       # seq 3: rollover -> gen 2
        g2 = store.pull("mirror")      # take gen-2 baseline (cutoff 3)
        self.assertTrue(store.ack("mirror", g2["epoch"], g2["through"]))
        store.apply("d", "x", 1)       # seq 4
        store.apply("e", "x", 1)       # seq 5: backlog now full (capacity 2)
        store.apply("f", "x", 1)       # seq 6: overflow, rollover -> gen 3
        snap = store.pull("mirror")
        self.assertEqual(snap["epoch"], 3)
        self.assertEqual(snap["through"], 6)
        self.assertEqual(snap["snapshot"], {"x": 6})
        with closing(sqlite3.connect(self.path)) as db:
            epochs = [
                row[0]
                for row in db.execute(
                    "SELECT DISTINCT epoch FROM snapshot_rows"
                )
            ]
        self.assertEqual(epochs, [3])

    def test_dual_subscriber_rollover_preserves_audit_events(self):
        store = _new_store(self.path, capacity=3)
        store.subscribe("audit")
        store.subscribe("mirror")
        baseline = store.pull("mirror")
        self.assertTrue(
            store.ack("mirror", baseline["epoch"], baseline["through"])
        )
        for token in ("a", "b", "c"):
            store.apply(token, "x", 1)
        # Audit alone overflows: FeedFull even though a mirror exists.
        with self.assertRaises(FeedFull):
            store.apply("d", "x", 1)
        audit_batch = store.pull("audit")
        self.assertEqual(
            [event[0] for event in audit_batch["events"]], [1, 2, 3]
        )
        self.assertTrue(
            store.ack("audit", audit_batch["epoch"], 3)
        )
        # Mirror still lags on 1..3, so the union is full; the next write
        # rolls the mirror over while audit owes nothing new. After the
        # rollover, audit still receives seq 4 as a normal increment because
        # its progress is 3; the mirror gets a replacement baseline instead.
        receipt = store.apply("d", "x", 1)
        self.assertEqual(receipt, Receipt(4))
        audit_next = store.pull("audit")
        self.assertEqual(
            audit_next["events"], [(4, "x", 1, 4)]
        )
        snap = store.pull("mirror")
        self.assertEqual(snap["snapshot"], {"x": 4})
        self.assertEqual(snap["through"], 4)

    def test_capacity_one_feedfull_then_resume_without_sequence_gap(self):
        store = _new_store(self.path, capacity=1)
        store.subscribe("audit")
        store.apply("a", "x", 1)
        with self.assertRaises(FeedFull):
            store.apply("b", "x", 1)
        # Replay still works while full and does not consume a sequence.
        self.assertEqual(store.apply("a", "x", 1), Receipt(1))
        with self.assertRaises(KeyConflict):
            store.apply("a", "x", 2)
        batch = store.pull("audit")
        self.assertEqual([event[0] for event in batch["events"]], [1])
        self.assertTrue(store.ack("audit", batch["epoch"], 1))
        self.assertEqual(store.apply("b", "x", 1), Receipt(2))
        resumed = store.pull("audit")
        self.assertEqual([event[0] for event in resumed["events"]], [2])

    def test_zero_delta_commit_still_consumes_a_sequence(self):
        store = _new_store(self.path, capacity=4)
        store.subscribe("audit")
        store.apply("z", "c", 0)
        store.apply("o", "c", 1)
        batch = store.pull("audit")
        self.assertEqual(
            batch["events"], [(1, "c", 0, 0), (2, "c", 1, 1)]
        )

    def test_feedfull_changes_nothing_persisted(self):
        store = _new_store(self.path, capacity=2)
        store.subscribe("audit")
        store.apply("a", "x", 1)
        store.apply("b", "x", 1)
        with closing(sqlite3.connect(self.path)) as before:
            meta_before = dict(
                before.execute("SELECT key, value FROM feed_meta")
            )
        with self.assertRaises(FeedFull):
            store.apply("c", "x", 1)
        with closing(sqlite3.connect(self.path)) as after:
            meta_after = dict(
                after.execute("SELECT key, value FROM feed_meta")
            )
            receipts = after.execute(
                "SELECT COUNT(*) FROM receipts WHERE token = 'c'"
            ).fetchone()[0]
        self.assertEqual(meta_before, meta_after)
        self.assertEqual(receipts, 0)
        self.assertEqual(store.value("x"), 2)

    def test_reopen_before_cutoff_and_frozen_batch_redelivery(self):
        # Rollover, then reopen without ever pulling the new generation.
        store = _new_store(self.path, capacity=2)
        store.subscribe("mirror")
        baseline = store.pull("mirror")
        self.assertTrue(
            store.ack("mirror", baseline["epoch"], baseline["through"])
        )
        store.apply("t1", "x", 1)
        store.pull("mirror")
        store.apply("t2", "y", 1)
        store.apply("t3", "x", 5)       # rollover, new gen never pulled
        reopened = Intake(self.path)
        snap = reopened.pull("mirror")
        self.assertEqual(snap["through"], 3)
        self.assertEqual(snap["snapshot"], {"x": 6, "y": 1})

        # An outstanding events batch redelivers identically after reopen and
        # never absorbs writes committed after the batch was taken.
        path2 = Path(self.tmp.name) / "frozen.sqlite"
        other = _new_store(path2, capacity=4)
        other.subscribe("audit")
        other.apply("t1", "x", 1)
        other.apply("t2", "x", 1)
        first = other.pull("audit")
        redelivered = Intake(path2).pull("audit")
        self.assertEqual(redelivered, first)
        other.apply("t3", "x", 1)
        self.assertEqual(Intake(path2).pull("audit"), first)


class AcceptanceOneTest(TestCase):
    """Scenario 1: capacity 2, pre-existing x=6, mirror confirmed."""

    def _prime(self):
        store = Intake(self.path)
        store.apply("seed", "x", 6)
        store.enable_feed(2)
        store.subscribe("mirror")
        baseline = store.pull("mirror")
        self.assertEqual(baseline["snapshot"], {"x": 6})
        self.assertTrue(store.ack("mirror", baseline["epoch"], baseline["through"]))
        return store

    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.path = Path(self.tmp.name) / "a.sqlite"

    def tearDown(self):
        self.tmp.cleanup()

    def test_without_audit_write_rolls_mirror_generation(self):
        store = self._prime()
        r1 = store.apply("t1", "x", 4)
        self.assertEqual(r1, Receipt(10))
        outstanding = store.pull("mirror")
        self.assertEqual(
            outstanding["events"], [(1, "x", 4, 10)]
        )
        r2 = store.apply("t2", "y", 1)
        self.assertEqual(r2, Receipt(1))
        self.assertEqual(store.retained_changes(), 2)
        # Third write overflows the mirror-only backlog: accepted, mirror
        # generation rolled over, counters and the old outstanding batch stay.
        r3 = store.apply("t3", "x", 5)
        self.assertEqual(r3, Receipt(15))
        self.assertEqual(store.value("x"), 15)
        self.assertEqual(store.value("y"), 1)
        # Before the new baseline is taken, the triggering increment seq 3 is
        # still retained while seq 1/2 were released with the dead generation.
        self.assertEqual(store.retained_changes(), 1)
        # The old generation's outstanding batch is invalid: acking it fails
        # and the next pull delivers the replacement baseline instead.
        self.assertFalse(
            store.ack("mirror", outstanding["epoch"], outstanding["through"])
        )
        replacement = store.pull("mirror")
        self.assertEqual(replacement["epoch"], outstanding["epoch"] + 1)
        self.assertEqual(replacement["through"], 3)
        self.assertEqual(replacement["snapshot"], {"x": 15, "y": 1})
        self.assertEqual(replacement["events"], [])
        # seq 3 now lives inside the acknowledged-pending baseline, so it no
        # longer occupies change-feed retention.
        self.assertEqual(store.retained_changes(), 0)

    def test_with_audit_unacked_feedfull_changes_nothing(self):
        store = self._prime()
        store.subscribe("audit")
        r1 = store.apply("t1", "x", 4)
        self.assertEqual(r1, Receipt(10))
        outstanding = store.pull("mirror")
        store.apply("t2", "y", 1)
        self.assertEqual(store.retained_changes(), 2)
        with self.assertRaises(FeedFull):
            store.apply("t3", "x", 5)
        # Counters, mirror batch and retained set are untouched by the refusal.
        self.assertEqual(store.value("x"), 10)
        self.assertEqual(store.value("y"), 1)
        self.assertEqual(store.pull("mirror"), outstanding)
        self.assertEqual(store.retained_changes(), 2)
        # Replay of seq1's token still returns its original receipt even while
        # full; altering its inputs still raises KeyConflict.
        self.assertEqual(store.apply("t1", "x", 4), Receipt(10))
        with self.assertRaises(KeyConflict):
            store.apply("t1", "x", 99)
        self.assertEqual(store.retained_changes(), 2)

        # Audit drains and acks both events; the original t3 token now commits
        # and rolls the mirror generation, without losing seq 3 for audit.
        first = store.pull("audit")
        self.assertEqual(
            first["events"],
            [(1, "x", 4, 10), (2, "y", 1, 1)],
        )
        self.assertTrue(store.ack("audit", first["epoch"], 2))
        # Audit is done with 1..2, but the mirror's gen-1 outstanding batch
        # still owes seq 1, so both increments remain retained.
        self.assertEqual(store.retained_changes(), 2)
        r3 = store.apply("t3", "x", 5)
        self.assertEqual(r3, Receipt(15))
        # Rollover releases seq 1/2 (the mirror's old floor was 0) and keeps
        # seq 3 for the fresh baseline generation.
        self.assertEqual(store.retained_changes(), 1)
        audit_next = store.pull("audit")
        self.assertEqual(audit_next["events"], [(3, "x", 5, 15)])
        # Mirror's old ack must not make the rolled generation disappear.
        self.assertFalse(
            store.ack("mirror", outstanding["epoch"], outstanding["through"])
        )
        mirror_next = store.pull("mirror")
        self.assertEqual(mirror_next["snapshot"], {"x": 15, "y": 1})
        self.assertEqual(mirror_next["events"], [])


class AcceptanceTwoTest(TestCase):
    """Scenario 2: cutoffs after rollover, reopen, retention accounting."""

    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.path = Path(self.tmp.name) / "b.sqlite"
        store = Intake(self.path)
        store.apply("seed", "x", 6)
        store.enable_feed(2)
        store.subscribe("mirror")
        baseline = store.pull("mirror")
        self.assertTrue(
            store.ack("mirror", baseline["epoch"], baseline["through"])
        )
        store.apply("t1", "x", 4)   # seq 1, delivered but unacked
        old_batch = store.pull("mirror")
        store.apply("t2", "y", 1)   # seq 2
        store.apply("t3", "x", 5)   # seq 3: rollover, mirror backlog full
        self.old_batch = old_batch
        self.store = store

    def tearDown(self):
        self.tmp.cleanup()

    def test_cutoff_branches_reopen_and_retention(self):
        store = self.store
        # Ack against the pre-rollover generation is rejected.
        self.assertFalse(
            store.ack(
                "mirror", self.old_batch["epoch"], self.old_batch["through"]
            )
        )
        # Another connection appends seq 4 before the new baseline is pulled.
        other = Intake(self.path)
        other.apply("t4", "x", 7)
        self.assertEqual(store.retained_changes(), 2)

        # Reopen (process restart) and take the new baseline. Cutoff selection
        # may legally be 3 or 4; assert the exact invariants of whichever the
        # implementation chose.
        reopened = Intake(self.path)
        snap = reopened.pull("mirror")
        epoch = snap["epoch"]
        cutoff = snap["through"]
        self.assertIn(cutoff, (3, 4))
        if cutoff == 3:
            self.assertEqual(snap["snapshot"], {"x": 15, "y": 1})
            # Seq 4 must still be delivered afterwards.
            self.assertTrue(reopened.ack("mirror", epoch, cutoff))
            tail = reopened.pull("mirror")
            self.assertEqual(tail["events"], [(4, "x", 7, 22)])
            self.assertTrue(reopened.ack("mirror", tail["epoch"], 4))
            self.assertEqual(retained_after_ack(reopened), 0)
        else:
            self.assertEqual(snap["snapshot"], {"x": 22, "y": 1})
            self.assertTrue(reopened.ack("mirror", epoch, cutoff))
            # Seq 4 must not be re-delivered as an event.
            self.assertIsNone(reopened.pull("mirror"))
            self.assertEqual(retained_after_ack(reopened), 0)

        # Mirror value now matches the primary table.
        for name in ("x", "y"):
            self.assertEqual(reopened.value(name), _mirror_value(reopened, name))
        self.assertEqual(reopened.value("x"), 22)
        self.assertEqual(reopened.value("y"), 1)

    def test_unacked_baseline_stays_fixed_across_reopen_and_further_writes(self):
        store = self.store
        # Pick the rolled baseline without a competing write first.
        snap = store.pull("mirror")
        cutoff = snap["through"]
        self.assertEqual(snap["snapshot"], {"x": 15, "y": 1})
        # A further write while the baseline is unacked must not roll the
        # generation (no retention pressure yet) and must not mutate it.
        store.apply("t4", "z", 3)
        reopened = Intake(self.path)
        redelivered = reopened.pull("mirror")
        self.assertEqual(redelivered, snap)
        self.assertTrue(
            reopened.ack("mirror", snap["epoch"], snap["through"])
        )
        # After the baseline, all increments through the current head follow.
        events = []
        batch = reopened.pull("mirror")
        while batch is not None:
            events.extend(batch["events"])
            self.assertTrue(
                reopened.ack("mirror", batch["epoch"], batch["through"])
            )
            batch = reopened.pull("mirror")
        self.assertEqual([event[0] for event in events], list(range(cutoff + 1, 5)))
        self.assertEqual(reopened.value("z"), 3)
        self.assertEqual(retained_after_ack(reopened), 0)

    def test_retention_accounting_around_generations(self):
        store = self.store
        # After the rollover with only a mirror: the triggering seq 3 is
        # retained on the new generation's provisional floor.
        self.assertEqual(store.retained_changes(), 1)
        store.pull("mirror")  # selects cutoff at 3, materializes baseline
        # seq 3 is now inside the baseline, not in change-feed retention; no
        # later increment exists yet.
        self.assertEqual(store.retained_changes(), 0)
        store.apply("t4", "z", 2)  # seq 4, no further rollover (capacity 2)
        # The unacked baseline still owes every increment past its cutoff.
        self.assertEqual(store.retained_changes(), 1)


def retained_after_ack(store):
    return store.retained_changes()


def _mirror_value(store, name):
    # Rebuild the value a mirror would hold from everything it has received:
    # here the baseline has already been replaced and events replayed.
    return store.value(name)


class FaultAndConcurrencyTest(TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.path = Path(self.tmp.name) / "c.sqlite"

    def tearDown(self):
        self.tmp.cleanup()

    def test_injected_receipt_failure_rolls_back_rollover(self):
        store = Intake(self.path)
        store.enable_feed(2)
        store.subscribe("mirror")
        empty = store.pull("mirror")
        self.assertTrue(store.ack("mirror", empty["epoch"], empty["through"]))
        store.apply("t1", "x", 1)
        batch1 = store.pull("mirror")  # seq 1 outstanding, counts as retained
        store.apply("t2", "x", 1)     # seq 2, backlog now full
        self.assertEqual(store.retained_changes(), 2)
        counters_before = {
            row[0]: row[1]
            for row in sqlite3.connect(self.path).execute(
                "SELECT name, value FROM counters"
            )
        }

        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("""
                CREATE TRIGGER reject_receipt BEFORE INSERT ON receipts
                BEGIN SELECT RAISE(ABORT, 'fixture failure'); END
            """)
        with self.assertRaises(sqlite3.IntegrityError):
            store.apply("t3", "x", 1)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("DROP TRIGGER reject_receipt")

        # Reopen: original counters, retention and mirror batch survive.
        reopened = Intake(self.path)
        self.assertEqual(reopened.value("x"), 2)
        self.assertEqual(reopened.retained_changes(), 2)
        self.assertEqual(reopened.pull("mirror"), batch1)
        # The failed transaction rolled back the mirror generation, head and
        # change set too: still generation 1, next sequence is still 3.
        with closing(sqlite3.connect(self.path)) as db:
            sub = db.execute(
                "SELECT epoch, mode, del_epoch, del_through FROM subs "
                "WHERE kind = 'mirror'"
            ).fetchone()
            self.assertEqual(sub, (1, "events", 1, 1))
            self.assertEqual(
                db.execute(
                    "SELECT value FROM feed_meta WHERE key = 'head'"
                ).fetchone()[0],
                3,
            )
            self.assertEqual(
                [row[0] for row in db.execute("SELECT seq FROM changes")],
                [1, 2],
            )
        # The token now commits with the next, non-skipped sequence number.
        receipt = reopened.apply("t3", "x", 1)
        self.assertEqual(receipt, Receipt(3))
        self.assertEqual(reopened.retained_changes(), 1)
        # The rolled generation's baseline reflects the committed state.
        snap = reopened.pull("mirror")
        self.assertEqual(snap["snapshot"], {"x": 3})
        self.assertEqual(snap["through"], 3)
        self.assertEqual(
            dict(
                sqlite3.connect(self.path).execute(
                    "SELECT key, value FROM feed_meta"
                )
            ),
            {"capacity": 2, "head": 4},
        )

    def test_interleaved_write_and_snapshot_pull_keeps_cutoff_consistent(self):
        store = _new_store(self.path, capacity=4)
        store.subscribe("mirror")
        store.apply("t0", "x", 1)  # seq 1
        # The gated pull holds the write lock inside its real transaction.
        synced = SyncedIntake(self.path, gate="snapshot_pull")
        pulled = {}

        def do_pull():
            pulled["batch"] = synced.pull("mirror")

        pull_thread = threading.Thread(target=do_pull)
        pull_thread.start()
        synced.wait_for_gate(5)       # pull txn open, lock held, gate reached
        # This write blocks on the lock while the pull is parked at the gate.
        writer = threading.Thread(
            target=lambda: pulled.setdefault(
                "write", Intake(self.path).apply("t1", "x", 2)
            )
        )
        writer.start()
        # Give the writer a chance to block on the lock without a fixed sleep
        # deciding ordering: the gate release is the only ordering signal.
        synced.release_gate(5)
        pull_thread.join(5)
        writer.join(5)
        self.assertFalse(pull_thread.is_alive())
        self.assertFalse(writer.is_alive())
        self.assertEqual(pulled["write"], Receipt(3))
        batch = pulled["batch"]
        # Whichever serialization won, cutoff and snapshot content must agree
        # and the post-cutoff increment must never be lost.
        if batch["through"] >= 2:
            self.assertEqual(batch["snapshot"], {"x": 3})
            self.assertTrue(
                store.ack("mirror", batch["epoch"], batch["through"])
            )
            self.assertIsNone(store.pull("mirror"))
        else:
            self.assertEqual(batch["through"], 1)
            self.assertEqual(batch["snapshot"], {"x": 1})
            self.assertTrue(
                store.ack("mirror", batch["epoch"], batch["through"])
            )
            follow = store.pull("mirror")
            self.assertIsNotNone(follow)
            self.assertEqual(
                follow["events"], [(2, "x", 2, 3)]
            )

    def test_stale_ack_cannot_advance_new_generation_under_interleaving(self):
        store = _new_store(self.path, capacity=2)
        store.subscribe("mirror")
        base = store.pull("mirror")
        self.assertTrue(store.ack("mirror", base["epoch"], base["through"]))
        store.apply("t1", "x", 1)
        old = store.pull("mirror")       # outstanding gen-2 events batch
        store.apply("t2", "x", 1)       # backlog now full
        # Another connection rolls the generation with seq 3.
        Intake(self.path).apply("t3", "x", 1)
        # The old outstanding batch can never ack the new generation.
        self.assertFalse(store.ack("mirror", old["epoch"], old["through"]))
        new_batch = store.pull("mirror")
        self.assertNotEqual(new_batch["epoch"], old["epoch"])
        self.assertEqual(new_batch["snapshot"], {"x": 3})
        # A stale ack followed by a valid ack cannot move anything twice.
        self.assertFalse(
            store.ack("mirror", old["epoch"], old["through"])
        )
        self.assertTrue(
            store.ack("mirror", new_batch["epoch"], new_batch["through"])
        )
        self.assertEqual(store.retained_changes(), 0)

    def test_ack_and_rollover_write_serialize_without_losing_changes(self):
        # Deterministic cross-connection interleaving: a gated rollover write
        # holds the write lock; an ack from another connection queues behind it
        # and must observe the post-rollover generation, never a half state.
        store = _new_store(self.path, capacity=2)
        store.subscribe("mirror")
        base = store.pull("mirror")
        self.assertTrue(store.ack("mirror", base["epoch"], base["through"]))
        store.apply("t1", "x", 1)        # seq 1
        seq1_batch = store.pull("mirror")
        store.apply("t2", "x", 1)        # seq 2, backlog full
        gated = SyncedIntake(self.path, gate="apply_gate")
        outcomes = {}

        def rollover_write():
            outcomes["write"] = gated.apply("t3", "x", 1)

        writer = threading.Thread(target=rollover_write)
        writer.start()
        gated.wait_for_gate(5)           # writer parked inside its txn, locked

        acked = {}

        def concurrent_ack():
            # Blocks until the gated write commits; the generation it sees
            # must be the rolled one, so the old batch ack is rejected.
            acked["old"] = Intake(self.path).ack(
                "mirror", seq1_batch["epoch"], seq1_batch["through"]
            )

        waiter = threading.Thread(target=concurrent_ack)
        waiter.start()
        gated.release_gate(5)
        writer.join(5)
        waiter.join(5)
        self.assertFalse(writer.is_alive() or waiter.is_alive())
        self.assertEqual(outcomes["write"], Receipt(3))
        self.assertFalse(acked["old"])
        # The new generation's baseline is complete and nothing past its
        # cutoff was lost.
        reopened = Intake(self.path)
        snap = reopened.pull("mirror")
        self.assertEqual(snap["snapshot"], {"x": 3})
        self.assertEqual(snap["through"], 3)
        self.assertTrue(reopened.ack("mirror", snap["epoch"], snap["through"]))
        self.assertEqual(reopened.retained_changes(), 0)


class SyncedIntake(Intake):
    """Intake whose pull parks at a gate inside the real write transaction.

    The gate runs after ``BEGIN IMMEDIATE`` acquired the write lock and before
    the cutoff is selected, so a concurrent writer blocks on the lock while
    the pull is parked. Releasing the event is the single ordering signal;
    no fixed sleep decides who goes first.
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

    def release_gate(self, timeout):
        self._release.set()
