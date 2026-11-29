import hashlib
import os
import shutil
import tempfile
import unittest
from pathlib import Path

import pyarrow.parquet as pq

from gasha_simulator.mixed import generate_suite
from gasha_simulator.mixed_replay import load_payments
from gasha_simulator.parquet_export import export_payments, payment_schema


@unittest.skipUnless(os.name == "posix", "POSIX no-follow contract")
class ParquetExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.root = Path(cls.tmp.name)
        cls.suite = generate_suite(cls.root / "suite", (11, 22, 33), "1" * 40)

    def fresh(self):
        temp = tempfile.TemporaryDirectory(dir=self.root)
        self.addCleanup(temp.cleanup)
        return Path(temp.name)

    def projection(self, split):
        root = self.fresh()
        for name in ("events.jsonl", "replay-projection.json"):
            shutil.copyfile(self.root / "suite" / split / name, root / name)
        return root, self.suite["cohorts"][split]["projection_sha256"]

    def test_all_10k_lossless_and_reproducible(self):
        count = 0
        for split in ("train", "validation", "test"):
            root, digest = self.projection(split)
            a, b = self.fresh(), self.fresh()
            receipt = export_payments(root, digest, a)
            repeat = export_payments(root, digest, b)
            raw = (a / "payments.parquet").read_bytes()
            self.assertEqual(raw, (b / "payments.parquet").read_bytes())
            self.assertEqual(receipt, repeat)
            self.assertEqual(receipt["parquet_sha256"], hashlib.sha256(raw).hexdigest())
            projection, rows = load_payments(root, digest)
            self.assertEqual(receipt["projection_sha256"], digest)
            self.assertEqual(receipt["payment_sha256"], projection["events"]["sha256"])
            table = pq.read_table(a / "payments.parquet")
            self.assertEqual(table.schema, payment_schema())
            self.assertEqual(table.to_pylist(), rows)
            self.assertEqual(set(table.column_names), set(rows[0]))
            self.assertEqual(set(x.name for x in root.iterdir()),
                             {"events.jsonl", "replay-projection.json"})
            self.assertEqual((a / "payments.parquet").stat().st_mode & 0o777, 0o600)
            count += receipt["rows"]
        self.assertEqual(count, 10000)

    def test_bad_input_leaves_no_output(self):
        root, digest = self.projection("test")
        out = self.fresh()
        with self.assertRaises(ValueError):
            export_payments(root, "0" * 64, out)
        self.assertEqual(list(out.iterdir()), [])
        with (root / "events.jsonl").open("ab") as stream:
            stream.write(b"\n")
        with self.assertRaises(ValueError):
            export_payments(root, digest, out)
        self.assertEqual(list(out.iterdir()), [])

    def test_no_overwrite_or_follow_output_symlinks(self):
        root, digest = self.projection("test")
        out = self.fresh()
        with self.assertRaises(ValueError):
            export_payments(root, digest, root)
        export_payments(root, digest, out)
        path = out / "payments.parquet"
        raw = path.read_bytes()
        with self.assertRaises(FileExistsError):
            export_payments(root, digest, out)
        self.assertEqual(path.read_bytes(), raw)
        other = self.fresh()
        (other / "payments.parquet").symlink_to(path)
        with self.assertRaises(OSError):
            export_payments(root, digest, other)
        self.assertEqual(path.read_bytes(), raw)
        alias = other / "alias"
        alias.symlink_to(out, target_is_directory=True)
        with self.assertRaises(OSError):
            export_payments(root, digest, alias)
