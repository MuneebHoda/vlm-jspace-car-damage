"""CPU-only guard checks for the separately booked Nov. 26 reruns."""

import importlib.util
import unittest
from datetime import timedelta
from pathlib import Path

PATH = Path(__file__).resolve().parents[1] / "scripts/chameleon_nov26_rerun.py"
SPEC = importlib.util.spec_from_file_location("nov26_rerun_trigger", PATH)
assert SPEC and SPEC.loader
trigger = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(trigger)


class RerunWindowTests(unittest.TestCase):
    def test_fixed_windows_are_separate_and_capped(self):
        a10, a11 = trigger.RUNS["a10"], trigger.RUNS["a11"]
        a10_end = a10["start"] + timedelta(hours=a10["hours"])
        self.assertLess(a10_end, a11["start"])
        self.assertEqual(a10["hours"], 4)
        self.assertEqual(a11["hours"], 1)

    def test_window_boundaries_and_preflight(self):
        for study, run in trigger.RUNS.items():
            preflight = run["start"] - timedelta(minutes=run["preflight_minutes"])
            deadline = run["start"] + timedelta(hours=run["hours"], minutes=10)
            self.assertEqual(
                trigger.state(study, preflight - timedelta(microseconds=1))["status"], "waiting"
            )
            self.assertEqual(trigger.state(study, preflight)["status"], "eligible")
            self.assertEqual(trigger.state(study, deadline)["status"], "expired")


if __name__ == "__main__":
    unittest.main()
