import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from gasha_simulator.scale import generate_batch, _publish_index
from gasha_simulator.mixed import generate_suite


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class PublicScaleTests(unittest.TestCase):
    def test_two_shards_reproducibility_and_disjointness(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            a, b = root / "a", root / "b"
            source = os.environ.get("FIXTURE_SOURCE_SHA", "1" * 40)
            batch = generate_batch(a, 100, 2, source)
            self.assertEqual(batch, generate_batch(b, 100, 2, source))
            self.assertEqual(batch["totals"], dict(event_count=20000,
                journey_count=400, truth_count=1400, background_count=14200))
            files_a = {p.relative_to(a): sha(p) for p in a.rglob("*") if p.is_file()}
            files_b = {p.relative_to(b): sha(p) for p in b.rglob("*") if p.is_file()}
            self.assertEqual(files_a, files_b)
            seen = set()
            seeds = set()
            for shard in batch["shards"]:
                folder = a / shard["path"]
                self.assertEqual(sha(folder / "suite.json"), shard["suite_sha256"])
                for split in ("train", "validation", "test"):
                    cohort = folder / split
                    manifest = json.loads((cohort / "manifest.json").read_bytes())
                    self.assertNotIn(manifest["seed"], seeds)
                    seeds.add(manifest["seed"])
                    for name, metadata in manifest["files"].items():
                        self.assertEqual(sha(cohort / name), metadata["sha256"])
                    for line in (cohort / "groups.jsonl").read_bytes().splitlines():
                        group = json.loads(line)
                        ids = {group["episode_id"], group["group_id"],
                               *group["event_ids"], *group["entity_ids"]}
                        self.assertFalse(ids & seen)
                        seen.update(ids)
            self.assertEqual(len(seeds), 6)
            print("PUBLIC SCALE BATCH:", json.dumps(dict(source_sha=source,
                batch_sha256=sha(a / "batch.json"), **batch["totals"]), sort_keys=True))

    def test_bounds_no_overwrite_and_incomplete_batch(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for seed, shards in ((0, 0), (0, 11), (-1, 2), (2**63-5, 2),
                                 (True, 2), (0, True)):
                with self.assertRaises(ValueError):
                    generate_batch(root / "invalid", seed, shards, "1" * 40)
                self.assertFalse((root / "invalid").exists())
            with self.assertRaises(ValueError):
                generate_batch(root / "invalid", 0, 2, "invalid")
            existing = root / "existing"
            existing.mkdir()
            with self.assertRaises(FileExistsError):
                generate_batch(existing, 0, 2, "1" * 40)
            interrupted = root / "interrupted"
            with patch("gasha_simulator.scale.generate_suite", side_effect=OSError("test failure")):
                with self.assertRaises(OSError):
                    generate_batch(interrupted, 0, 2, "1" * 40)
            self.assertFalse((interrupted / "batch.json").exists())

    def test_mid_index_write_never_exposes_final_and_no_replace(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            def partial(stream, batch):
                stream.write(b'{"version":')
                stream.flush()
                self.assertFalse((root / "batch.json").exists())
                raise OSError("injected partial index write")
            with patch("gasha_simulator.scale._write_index", side_effect=partial):
                with self.assertRaises(OSError):
                    _publish_index(root, {"version": "test"})
            self.assertFalse((root / "batch.json").exists())
            self.assertFalse((root / ".batch.json.pending").exists())
            _publish_index(root, {"version": "test"})
            original = (root / "batch.json").read_bytes()
            with self.assertRaises(FileExistsError):
                _publish_index(root, {"version": "replacement"})
            self.assertEqual((root / "batch.json").read_bytes(), original)

    def test_directory_sync_failures_retract_owned_completion_marker(self):
        from gasha_simulator.scale import _sync_directory
        with tempfile.TemporaryDirectory() as temporary:
            parent = Path(temporary)
            for fault_at in (1, 2, 3):
                with self.subTest(fault_at=fault_at):
                    root = parent / str(fault_at)
                    root.mkdir()
                    calls = []
                    failure = OSError("injected directory sync failure")

                    def fail_once(path):
                        calls.append(path)
                        if len(calls) == fault_at:
                            # The final is exposed only at the third sync.
                            self.assertEqual((root / "batch.json").exists(), fault_at == 3)
                            raise failure
                        _sync_directory(path)

                    with patch("gasha_simulator.scale._sync_directory", side_effect=fail_once):
                        with self.assertRaises(OSError) as caught:
                            _publish_index(root, {"version": "test"})
                    self.assertIs(caught.exception, failure)
                    self.assertEqual(calls[:fault_at], [root, parent, root][:fault_at])
                    self.assertFalse((root / "batch.json").exists())
                    self.assertFalse((root / ".batch.json.pending").exists())

    def test_preexisting_pending_and_final_are_not_removed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            final = root / "batch.json"
            pending = root / ".batch.json.pending"
            final.write_bytes(b"original final")
            pending.write_bytes(b"original pending")
            with self.assertRaises(FileExistsError):
                _publish_index(root, {"version": "test"})
            self.assertEqual(final.read_bytes(), b"original final")
            self.assertEqual(pending.read_bytes(), b"original pending")
            pending.unlink()
            with self.assertRaises(FileExistsError):
                _publish_index(root, {"version": "test"})
            self.assertEqual(final.read_bytes(), b"original final")
            self.assertFalse(pending.exists())

    def test_cleanup_failure_preserves_original_error(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            failure = OSError("original sync error")
            with patch("gasha_simulator.scale._sync_directory",
                       side_effect=[failure, OSError("cleanup sync error")]):
                with self.assertRaises(OSError) as caught:
                    _publish_index(root, {"version": "test"})
            self.assertIs(caught.exception, failure)
            self.assertIn("cleanup sync error", " ".join(failure.__notes__))
            self.assertFalse((root / "batch.json").exists())
            self.assertFalse((root / ".batch.json.pending").exists())

    def test_corrupt_shard_rejected_before_index_publication(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name, corrupt in (
                ("rows", lambda p: (p / "train/events.jsonl").open("ab")),
                ("metadata", lambda p: (p / "suite.json").open("ab")),
            ):
                def broken(folder, seeds, source):
                    suite = generate_suite(folder, seeds, source)
                    with corrupt(folder) as stream:
                        stream.write(b"{}\n")
                    return suite
                with patch("gasha_simulator.scale.generate_suite", side_effect=broken):
                    with self.assertRaises(ValueError):
                        generate_batch(root / name, 100, 1, "1" * 40)
                self.assertFalse((root / name / "batch.json").exists())


if __name__ == "__main__":
    unittest.main()
