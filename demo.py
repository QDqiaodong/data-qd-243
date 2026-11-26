from pathlib import Path
from tempfile import TemporaryDirectory

from intake import Intake, KeyConflict


def run():
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "intake.sqlite"
        first = Intake(path)
        original = first.apply("upload-a", "bytes", 7)
        first.apply("upload-b", "bytes", 5)
        restarted = Intake(path)
        retry = restarted.apply("upload-a", "bytes", 7)
        try:
            restarted.apply("upload-a", "bytes", 99)
        except KeyConflict:
            pass
        else:
            raise AssertionError("changed retry accepted")
        total = restarted.value("bytes")
        assert original == retry and total == 12
        return retry.value, total


if __name__ == "__main__":
    receipt, total = run()
    print(f"replayed receipt={receipt}; current total={total}; changed retry rejected")
