"""CPU-only runtime adapter checks. All cloud actions are forbidden or mocked."""

import importlib.util
import json
import hashlib
import plistlib
import sys
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import Mock, patch

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("friday_runtime", HERE / "friday_runtime.py")
runtime = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runtime)


class FridayRuntimeTests(unittest.TestCase):
    def test_import_has_no_operator_import_side_effect(self):
        code = (HERE / "friday_runtime.py").read_text()
        self.assertNotIn("import chameleon_a10", code)

    def test_all_frozen_files_match(self):
        self.assertEqual(
            runtime.verify_frozen(), {"source-freeze.json": 82, "execution-source-freeze.json": 21}
        )

    def test_tampered_file_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory)
            evidence = repo / "results/experiment-a10-remainder-v1"
            evidence.mkdir(parents=True)
            (repo / "file.py").write_text("changed")
            (evidence / "source-freeze.json").write_text(
                json.dumps({"files": {"file.py": "0" * 64}})
            )
            with self.assertRaisesRegex(ValueError, "frozen file differs"):
                runtime.verify_frozen(repo)

    def test_runtime_bindings_and_limits(self):
        operator, supervisor, auth = runtime.configure()
        self.assertEqual(operator.ROOT, runtime.PRIVATE)
        self.assertEqual(operator.NAME, "vlm-a10-20261120-friday")
        self.assertEqual(operator.SUNDAY_START, runtime.START)
        self.assertEqual(operator.SUNDAY_END, runtime.END)
        self.assertEqual(
            (operator.date(runtime.END) - operator.date(runtime.START)).total_seconds(), 14400
        )
        self.assertEqual(supervisor.STATE, "friday-supervisor.json")
        self.assertEqual(auth.DEADLINE, runtime.AUTH_DEADLINE)
        self.assertEqual(auth.LABEL, runtime.AUTH_LABEL)
        self.assertEqual(auth.cleanup_owned_auth_job, runtime.cleanup_owned_auth_job)

    def test_before_preflight_never_connects_or_provisions(self):
        operator, supervisor, _ = runtime.configure()
        with (
            patch.object(supervisor, "now", return_value=datetime(2026, 11, 20, 17, tzinfo=UTC)),
            patch.object(operator, "connect", side_effect=AssertionError("network forbidden")),
            patch.object(operator, "launch", side_effect=AssertionError("launch forbidden")),
            patch.object(operator, "reserve", side_effect=AssertionError("reserve forbidden")),
        ):
            self.assertEqual(supervisor.run(runtime.OUTPUT)["event"], "waiting")

    def test_exact_plists(self):
        supervisor = runtime.launch_agent("supervise")
        auth = runtime.launch_agent("auth")
        self.assertEqual(
            supervisor["StartCalendarInterval"], {"Month": 11, "Day": 20, "Hour": 15, "Minute": 52}
        )
        self.assertEqual(supervisor["ProgramArguments"][:2], ["/usr/bin/caffeinate", "-i"])
        self.assertEqual(
            auth["ProgramArguments"], [str(runtime.PYTHON), str(runtime.RUNTIME), "auth"]
        )
        self.assertEqual(auth["StartInterval"], 3600)
        self.assertNotEqual(supervisor["Label"], auth["Label"])

    def test_auth_deadline_does_not_contact_cloud(self):
        operator, _, auth = runtime.configure()
        with (
            patch.object(auth, "now", return_value=runtime.AUTH_DEADLINE),
            patch.object(auth, "cleanup_owned_auth_job", return_value={"test_cleanup": True}),
            patch.object(operator, "connect", side_effect=AssertionError("network forbidden")),
        ):
            result = auth.run()
            self.assertFalse(result["authentication_attempted"])
            self.assertEqual(result["status"], "deadline_reached")

    def test_awake_has_finite_exact_deadline(self):
        with patch.object(runtime.os, "execv") as execute:
            runtime.keep_awake(datetime(2026, 11, 21, 4, 16, tzinfo=UTC))
            execute.assert_called_once_with(
                "/usr/bin/caffeinate", ["/usr/bin/caffeinate", "-i", "-s", "-t", "60"]
            )

    def test_awake_after_deadline_never_executes(self):
        with patch.object(runtime.os, "execv", side_effect=AssertionError("exec forbidden")):
            self.assertEqual(runtime.keep_awake(runtime.AUTH_DEADLINE), 0)

    def test_foreign_auth_plist_is_never_removed_or_booted_out(self):
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            path = home / "Library/LaunchAgents" / (runtime.AUTH_LABEL + ".plist")
            path.parent.mkdir(parents=True)
            data = plistlib.dumps(
                {
                    "Label": runtime.AUTH_LABEL,
                    "WorkingDirectory": str(runtime.REPO),
                    "ProgramArguments": ["foreign", "job"],
                }
            )
            path.write_bytes(data)
            with (
                patch.object(Path, "home", return_value=home),
                patch.object(
                    runtime.subprocess, "run", side_effect=AssertionError("bootout forbidden")
                ),
            ):
                result = runtime.cleanup_owned_auth_job()
            self.assertFalse(result["auth_job_plist_removed"])
            self.assertEqual(path.read_bytes(), data)

    def test_preflight_requires_exact_friday_endpoints_and_flavor_binding(self):
        operator, supervisor, _ = runtime.configure()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            worker = root / "worker.py"
            worker.write_bytes(b"frozen worker")
            (root / "ready.json").write_text("{}")
            saved = {
                "id": "owned-lease",
                "name": operator.NAME,
                "start_date": runtime.START,
                "end_date": runtime.END,
                "status": "PENDING",
            }
            live = dict(saved)
            staged = {
                "producer_source_sha256": operator.SOURCE,
                "config_sha256": operator.CONFIG,
                "worker_path": str(worker),
                "worker_sha256": hashlib.sha256(worker.read_bytes()).hexdigest(),
                "code": {"id": "code"},
                "archives": {"a8": {"id": "a8"}},
            }
            conn = Mock()
            conn.compute.servers.return_value = []
            with (
                patch.object(operator, "ROOT", root),
                patch.object(operator, "approval"),
                patch.object(operator, "schedule_approval"),
                patch.object(
                    operator,
                    "read",
                    side_effect=lambda name: {"lease.json": saved, "staged.json": staged}[name],
                ),
                patch.object(operator, "connect", return_value=(conn, "image", "reservation")),
                patch.object(operator, "token") as token,
                patch.object(operator, "lease_api", return_value={"lease": live}),
                patch.object(operator, "reserved_flavor") as reserved,
                patch.object(operator, "verify_image") as image,
                patch.object(operator, "verify_ready") as ready,
            ):
                self.assertEqual(supervisor.preflight(), live)
                token.assert_called_once_with(conn, operator.date(runtime.END))
                reserved.assert_called_once_with(live, saved)
                ready.assert_called_once_with(conn)
                self.assertEqual(image.call_count, 2)
                live["start_date"] = "2026-11-21T00:08:00+00:00"
                with self.assertRaisesRegex(ValueError, "approved lease is not ready"):
                    supervisor.preflight()


if __name__ == "__main__":
    unittest.main()
