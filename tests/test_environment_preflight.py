"""CPU-only synthetic tests; no model, torch, GPU, or dataset is needed."""
import importlib.util
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

PATH = Path(__file__).resolve().parents[1] / "scripts" / "environment_preflight.py"
SPEC = importlib.util.spec_from_file_location("environment_preflight", PATH)
assert SPEC and SPEC.loader
preflight = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(preflight)


class PreflightTests(unittest.TestCase):
    def report_with_torch(self, torch):
        with patch.object(preflight, "package_versions", return_value={}), \
             patch.object(preflight.importlib, "import_module", return_value=torch):
            return preflight.collect_report()

    def test_missing_torch_is_reported_without_private_message(self):
        with patch.object(preflight, "package_versions", return_value={}), \
             patch.object(preflight.importlib, "import_module",
                          side_effect=ImportError("private/local/path")):
            report = preflight.collect_report()
        self.assertFalse(report["torch_import_ok"])
        self.assertEqual(report["errors"], [{"stage": "import_torch", "type": "ImportError"}])
        self.assertEqual(preflight.exit_code(report, True), 2)
        self.assertEqual(preflight.exit_code(report, False), 0)

    def test_cpu_only_is_not_cuda_ready(self):
        torch = MagicMock()
        torch.version.cuda = None
        torch.cuda.is_available.return_value = False
        torch.tensor.return_value.grad.item.return_value = 4.0
        report = self.report_with_torch(torch)
        self.assertTrue(report["cpu_autograd_ok"])
        self.assertEqual(preflight.exit_code(report, True), 2)
        torch.cuda.get_device_properties.assert_not_called()

    def test_visible_cuda_does_not_claim_model_validation(self):
        torch = MagicMock()
        torch.version.cuda = "synthetic"
        torch.cuda.is_available.return_value = True
        torch.cuda.device_count.return_value = 1
        device = MagicMock()
        device.name = "synthetic-test-device"
        device.total_memory = 1024
        torch.cuda.get_device_properties.return_value = device
        torch.tensor.return_value.grad.item.return_value = 4.0
        report = self.report_with_torch(torch)
        self.assertEqual(preflight.exit_code(report, True), 0)
        self.assertFalse(report["baseline_validated"])
        self.assertFalse(report["jlens_validated"])
        self.assertEqual(report["cuda_devices"][0]["total_memory_bytes"], 1024)

    def test_cuda_inspection_failure_is_not_silent_success(self):
        torch = MagicMock()
        torch.cuda.is_available.side_effect = RuntimeError("private detail")
        torch.tensor.return_value.grad.item.return_value = 4.0
        report = self.report_with_torch(torch)
        self.assertEqual(report["errors"][0]["stage"], "inspect_cuda")
        self.assertEqual(preflight.exit_code(report, True), 2)

    def test_autograd_failure_is_explicit(self):
        torch = MagicMock()
        torch.cuda.is_available.return_value = False
        torch.tensor.side_effect = RuntimeError("private detail")
        report = self.report_with_torch(torch)
        self.assertFalse(report["cpu_autograd_ok"])
        self.assertEqual(report["errors"][0]["stage"], "cpu_autograd")

    def test_absent_distribution_metadata_is_null(self):
        with patch.object(preflight.metadata, "version",
                          side_effect=preflight.metadata.PackageNotFoundError):
            versions = preflight.package_versions()
        self.assertEqual(set(versions), set(preflight.PACKAGES))
        self.assertTrue(all(value is None for value in versions.values()))


if __name__ == "__main__":
    unittest.main()
