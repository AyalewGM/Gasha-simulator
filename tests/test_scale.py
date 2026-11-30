import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from gasha_simulator.scale import generate_batch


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


if __name__ == "__main__":
    unittest.main()
