"""Fresh-process driver for the meter VM-instruction budget acceptance.

Each phase constructs its own ``Intake`` (so every SQLite connection the
construction opens is covered) and counts one virtual machine instruction per
progress-handler invocation across all of that process's connections. The
initial bulk sample load is deliberately done outside these phases.

Usage:
    python -I meter_budget_driver.py <database> gap
    python -I meter_budget_driver.py <database> fill
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from intake import Intake, MeterGap  # noqa: E402

N = 8191
LIMIT = 24000


class TrackedIntake(Intake):
    def __init__(self, path, counter):
        self._counter = counter
        super().__init__(path)

    def _connect(self):
        db = super()._connect()

        def on_progress():
            self._counter["n"] += 1
            return 0

        db.set_progress_handler(on_progress, 1)
        return db


def main():
    path, phase = sys.argv[1], sys.argv[2]
    counter = {"n": 0}
    store = TrackedIntake(path, counter)
    if phase == "gap":
        try:
            store.meter_usage("dev", N)
        except MeterGap:
            pass
        else:
            raise AssertionError("expected MeterGap")
    elif phase == "fill":
        added = store.record_meter_samples("dev", [(4096, 96)])
        assert added == 1
        usage = store.meter_usage("dev", N)
        assert usage == N, usage
    else:
        raise SystemExit(f"unknown phase {phase}")
    print(json.dumps({"vms": counter["n"]}))
    if counter["n"] > LIMIT:
        raise AssertionError(f"VM budget exceeded: {counter['n']} > {LIMIT}")


if __name__ == "__main__":
    main()
