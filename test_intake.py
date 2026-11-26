from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from unittest import TestCase
import sqlite3

from demo import run
from intake import Intake, Receipt


class IntakeTest(TestCase):
    def test_retry_uses_original_receipt_after_reopen(self):
        self.assertEqual(run(), (7, 12))

    def test_same_key_concurrent_connections_apply_once(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "race.sqlite"
            stores = [Intake(path), Intake(path)]
            gate = Barrier(2)

            def submit(store):
                gate.wait(5)
                return store.apply("same", "items", 4)

            with ThreadPoolExecutor(max_workers=2) as pool:
                self.assertEqual(list(pool.map(submit, stores)), [Receipt(4), Receipt(4)])
            self.assertEqual(stores[0].value("items"), 4)

    def test_receipt_failure_rolls_back_counter(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "rollback.sqlite"
            store = Intake(path)
            with closing(sqlite3.connect(path)) as db, db:
                db.execute("""
                    CREATE TRIGGER reject_receipt BEFORE INSERT ON receipts
                    BEGIN SELECT RAISE(ABORT, 'fixture failure'); END
                """)
            with self.assertRaises(sqlite3.IntegrityError):
                store.apply("a", "items", 7)
            self.assertEqual(store.value("items"), 0)
            with closing(sqlite3.connect(path)) as db, db:
                db.execute("DROP TRIGGER reject_receipt")
            self.assertEqual(store.apply("a", "items", 7), Receipt(7))

    def test_overflow_does_not_consume_key(self):
        with TemporaryDirectory() as tmp:
            store = Intake(Path(tmp) / "intake.sqlite")
            high = (1 << 63) - 1
            store.apply("a", "items", high)
            with self.assertRaises(ValueError):
                store.apply("b", "items", 1)
            self.assertEqual(store.value("items"), high)
            self.assertEqual(store.apply("b", "items", -1), Receipt(high - 1))
