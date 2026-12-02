import hashlib
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

from gasha_simulator.generate import encoded
from gasha_simulator.mixed import generate_suite
from gasha_simulator.mixed_replay import exercise, load_payments
from gasha_simulator.replay import Faults


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


@unittest.skipUnless(os.name == "posix", "POSIX no-follow contract")
class MixedReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.root = Path(cls.tmp.name)
        cls.suite = generate_suite(cls.root / "suite", (11, 22, 33), "1" * 40)

    def projection_only(self, split="test"):
        temp = tempfile.TemporaryDirectory(dir=self.root)
        self.addCleanup(temp.cleanup)
        out = Path(temp.name)
        for name in ("events.jsonl", "replay-projection.json"):
            shutil.copyfile(self.root / "suite" / split / name, out / name)
        return out, self.suite["cohorts"][split]["projection_sha256"]

    def rebind(self, root, raw):
        (root / "events.jsonl").write_bytes(raw)
        projection = json.loads((root / "replay-projection.json").read_bytes())
        projection["events"] = dict(sha256=sha(raw), rows=len(raw.splitlines()))
        data = encoded(projection)
        (root / "replay-projection.json").write_bytes(data)
        return sha(data)

    def test_full_10k_faults_and_outage(self):
        total = 0
        for split in ("train", "validation", "test"):
            root, digest = self.projection_only(split)
            p, rows = load_payments(root, digest)
            n = len(rows)
            total += n
            self.assertEqual(p["events"]["rows"], n)
            self.assertEqual(set(x.name for x in root.iterdir()),
                             {"events.jsonl", "replay-projection.json"})
            result = exercise(root, digest, Faults(7, 11, 13))
            self.assertEqual(result["simulated_bank_accepted"], n)
            self.assertEqual(result["stub_unique_acknowledged"], n)
            self.assertEqual(result["stub_pending_unique"], 0)
            self.assertEqual(result["stub_retry_attempts"], n // 13)
            self.assertEqual(result["stub_duplicate_acknowledgments"], n // 7)
            self.assertGreater(result["reordered_positions"], 0)
            outage = exercise(root, digest, Faults(outage=True))
            self.assertEqual(outage["simulated_bank_accepted"], n)
            self.assertEqual(outage["stub_unique_acknowledged"], 0)
            self.assertEqual(outage["stub_pending_unique"], n)
            self.assertEqual(outage["stub_delivery_attempts"], 2*n)
            self.assertEqual(exercise(root, digest)["stub_unique_acknowledged"], n)
        self.assertEqual(total, 10000)

    def test_digest_binding(self):
        root, digest = self.projection_only()
        with self.assertRaisesRegex(ValueError, "projection hash"):
            load_payments(root, "0"*64)
        with (root / "events.jsonl").open("ab") as stream:
            stream.write(b"\n")
        with self.assertRaisesRegex(ValueError, "payment hash"):
            load_payments(root, digest)

    def test_symlink_hardlink_and_fifo(self):
        for kind in ("symlink", "hardlink", "fifo"):
            with self.subTest(kind=kind):
                root, digest = self.projection_only()
                path = root / "events.jsonl"
                saved = root / "saved"
                path.rename(saved)
                if kind == "symlink":
                    path.symlink_to(saved)
                elif kind == "hardlink":
                    os.link(saved, path)
                else:
                    os.mkfifo(path)
                with self.assertRaises((ValueError, OSError)):
                    load_payments(root, digest)
        root, digest = self.projection_only()
        alias = root / "alias"
        alias.symlink_to(root, target_is_directory=True)
        with self.assertRaises(OSError):
            load_payments(alias, digest)

    def test_rehashed_invalid_payment_values(self):
        for key, value in (("amount_minor", True), ("amount_minor", -1),
                           ("amount_minor", 2**63), ("tenant_id", "wrong"),
                           ("dataset_id", "0"*64), ("status", "failed"),
                           ("event_id", "invalid"), ("currency", "EUR"),
                           ("available_at", "2020-01-01T00:00:00+00:00"),
                           ("device_id", {"label": "hidden"}), ("scenario_id", "APP-01")):
            with self.subTest(key=key, value=value):
                root, _ = self.projection_only()
                lines = (root / "events.jsonl").read_bytes().splitlines(keepends=True)
                row = json.loads(lines[0])
                row[key] = value
                lines[0] = encoded(row)
                digest = self.rebind(root, b"".join(lines))
                with self.assertRaises(ValueError):
                    load_payments(root, digest)

    def test_duplicate_json_and_event_ids(self):
        root, _ = self.projection_only()
        lines = (root / "events.jsonl").read_bytes().splitlines(keepends=True)
        duplicate = lines[0].replace(b"{", b'{"tenant_id":"synthetic-lab",', 1)
        digest = self.rebind(root, duplicate + b"".join(lines[1:]))
        with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
            load_payments(root, digest)
        digest = self.rebind(root, lines[0] + b"".join(lines))
        with self.assertRaisesRegex(ValueError, "duplicate original"):
            load_payments(root, digest)
