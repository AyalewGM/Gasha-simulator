import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from gasha_simulator.generate import Config, generate
from gasha_simulator.replay import Faults, delivery_order, exercise, load_events


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.directory = Path(self.tmp.name) / "fixture"
        generate(Config(customers=20, events=100), self.directory)

    def test_clean_delivery_without_truth_or_profiles(self):
        (self.directory / "truth.jsonl").unlink()
        (self.directory / "profiles.jsonl").unlink()
        result = exercise(self.directory)
        self.assertEqual(result["simulated_bank_accepted"], 100)
        self.assertEqual(result["stub_unique_acknowledged"], 100)
        self.assertEqual(result["stub_pending_unique"], 0)
        self.assertEqual(result["stub_delivery_attempts"], 100)

    def test_repeatable_reorder_duplicate_and_retry(self):
        faults = Faults(duplicate_every=10, reorder_every=3, fail_once_every=5)
        result = exercise(self.directory, faults)
        self.assertEqual(result, exercise(self.directory, faults))
        self.assertEqual(result["simulated_bank_accepted"], 100)
        self.assertEqual(result["stub_unique_acknowledged"], 100)
        self.assertEqual(result["stub_pending_unique"], 0)
        self.assertEqual(result["stub_delivery_attempts"], 130)
        self.assertEqual(result["stub_failed_attempts"], 20)
        self.assertEqual(result["stub_retry_attempts"], 20)
        self.assertEqual(result["injected_duplicate_deliveries"], 10)
        self.assertEqual(result["stub_duplicate_acknowledgments"], 10)
        self.assertGreater(result["reordered_positions"], 0)
        order = delivery_order(100, 3)
        self.assertEqual(sorted(order), list(range(100)))
        self.assertEqual(order[:5], [0, 1, 3, 2, 4])

    def test_total_stub_outage_does_not_change_bank_acceptance(self):
        result = exercise(self.directory, Faults(duplicate_every=10, outage=True))
        self.assertEqual(result["simulated_bank_accepted"], 100)
        self.assertEqual(result["stub_unique_acknowledged"], 0)
        self.assertEqual(result["stub_pending_unique"], 100)
        self.assertEqual(result["stub_delivery_attempts"], 220)
        self.assertEqual(result["stub_failed_attempts"], 220)
        self.assertEqual(result["stub_retry_attempts"], 110)
        self.assertEqual(result["stub_duplicate_acknowledgments"], 0)
        self.assertEqual(exercise(self.directory)["stub_unique_acknowledged"], 100)

    def test_missing_manifest_and_corrupted_events_rejected(self):
        manifest = self.directory / "manifest.json"
        original = manifest.read_bytes()
        manifest.unlink()
        with self.assertRaises(FileNotFoundError):
            load_events(self.directory)
        manifest.write_bytes(original)
        with (self.directory / "events.jsonl").open("ab") as f:
            f.write(b"tamper")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            load_events(self.directory)

    def test_rehashed_truth_field_or_mode_still_rejected(self):
        path = self.directory / "events.jsonl"
        original = path.read_bytes()
        manifest_path = self.directory / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        for key, value in (("label", "fraud"), ("operating_mode", "inline")):
            with self.subTest(key=key):
                lines = original.splitlines()
                event = json.loads(lines[0])
                event["payload"][key] = value
                lines[0] = json.dumps(event).encode("ascii")
                raw = b"\n".join(lines) + b"\n"
                path.write_bytes(raw)
                manifest["files"]["events.jsonl"]["sha256"] = hashlib.sha256(raw).hexdigest()
                manifest_path.write_text(json.dumps(manifest))
                with self.assertRaises(ValueError):
                    load_events(self.directory)

    def test_full_10k_outage_and_recovery_exercises(self):
        directory = Path(self.tmp.name) / "large"
        generate(Config(), directory)
        result = exercise(directory, Faults(outage=True))
        self.assertEqual(result["simulated_bank_accepted"], 10000)
        self.assertEqual(result["stub_pending_unique"], 10000)
        self.assertEqual(result["stub_delivery_attempts"], 20000)
        recovered = exercise(directory, Faults(duplicate_every=100, fail_once_every=50))
        self.assertEqual(recovered["stub_unique_acknowledged"], 10000)
        self.assertEqual(recovered["stub_pending_unique"], 0)

    def test_invalid_fault_interval(self):
        with self.assertRaises(ValueError):
            Faults(duplicate_every=-1)


if __name__ == "__main__":
    unittest.main()
