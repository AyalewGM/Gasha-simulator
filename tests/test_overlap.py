import hashlib
import json
import tempfile
import unittest
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from gasha_simulator.overlap import FAMILIES, SCOPE, generate_suite


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


class PublicOverlapTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.a = self.root / "a"
        self.suite = generate_suite(self.a, (11, 22, 33), "1" * 40)

    def test_reproducible_and_hash_bound(self):
        b = self.root / "b"
        self.assertEqual(self.suite, generate_suite(b, (11, 22, 33), "1" * 40))
        for p in self.a.rglob("*"):
            if p.is_file():
                self.assertEqual(p.read_bytes(), (b / p.relative_to(self.a)).read_bytes())
        for split, summary in self.suite["cohorts"].items():
            root = self.a / split
            manifest = json.loads((root / "manifest.json").read_bytes())
            projection = json.loads((root / "replay-projection.json").read_bytes())
            self.assertEqual(set(projection), {"schema", "generator_version", "tenant_id",
                                               "dataset_id", "data_class", "scope", "events",
                                               "restricted_manifest_sha256"})
            self.assertEqual(projection["scope"], SCOPE)
            self.assertEqual(projection["events"], manifest["files"]["events.jsonl"])
            for name, key in (("manifest.json", "manifest_sha256"),
                              ("replay-projection.json", "projection_sha256")):
                self.assertEqual(hashlib.sha256((root / name).read_bytes()).hexdigest(), summary[key])
            self.assertEqual(projection["restricted_manifest_sha256"], summary["manifest_sha256"])
            for name, meta in manifest["files"].items():
                raw = (root / name).read_bytes()
                self.assertEqual(meta["sha256"], hashlib.sha256(raw).hexdigest())
                self.assertEqual(meta["rows"], len(raw.splitlines()))

    def test_family_counts_groups_and_targets(self):
        total = Counter()
        seen = set()
        count = 0
        for split in ("train", "validation", "test"):
            root = self.a / split
            ev = rows(root / "events.jsonl")
            count += len(ev)
            self.assertEqual([e["event_time"] for e in ev], sorted(e["event_time"] for e in ev))
            by_id = {e["event_id"]: e for e in ev}
            groups = {g["episode_id"]: g for g in rows(root / "groups.jsonl")}
            group_events = []
            for g in groups.values():
                keys = {g["group_id"], g["episode_id"], *g["entity_ids"], *g["event_ids"]}
                self.assertFalse(keys & seen)
                seen.update(keys)
                group_events.extend(g["event_ids"])
            self.assertEqual(Counter(group_events), Counter(e["event_id"] for e in ev))
            labels = rows(root / "truth.jsonl")
            counts = Counter((t["scenario_id"], t["label"]) for t in labels)
            total.update(counts)
            for f in FAMILIES:
                for label in ("confirmed_fraud", "confirmed_legitimate"):
                    self.assertEqual(counts[f, label], 30 if split == "train" else 10)
            for t in labels:
                h = [by_id[k] for k in groups[t["episode_id"]]["event_ids"]]
                self.assertEqual(t["affected_event_ids"], [h[-1]["event_id"]])
                self.assertEqual(t["observed_at"], h[-1]["available_at"])
                self.assertEqual((datetime.fromisoformat(t["matures_at"]) -
                                  datetime.fromisoformat(t["observed_at"])).total_seconds(), 86400)
                if t["scenario_id"] == "ATO-01":
                    self.assertEqual(h[0]["device_id"], h[1]["device_id"])
                    self.assertNotEqual(h[0]["device_id"], h[-1]["device_id"])
                    self.assertNotEqual(h[0]["session_id"], h[-1]["session_id"])
                if t["scenario_id"] == "APP-01":
                    self.assertNotEqual(h[0]["credit_account_id"], h[-1]["credit_account_id"])
                for e in h:
                    self.assertFalse(set(e) & {"label", "scenario_id", "episode_id", "pair_id",
                                               "stratum", "seed", "group_id", "split"})
        self.assertEqual(count, 600)
        self.assertTrue(all(n == 50 for n in total.values()))

    def test_exact_match_stratum_preserved_and_overlap_has_support(self):
        for split in ("train", "validation", "test"):
            root = self.a / split
            by_id = {e["event_id"]: e for e in rows(root / "events.jsonl")}
            groups = {g["episode_id"]: g for g in rows(root / "groups.jsonl")}
            strata = {s["episode_id"]: s for s in rows(root / "strata.jsonl")}
            pairs = defaultdict(list)
            ranges = defaultdict(set)
            for t in rows(root / "truth.jsonl"):
                s = strata[t["episode_id"]]
                h = [by_id[k] for k in groups[t["episode_id"]]["event_ids"]]
                signature = (h[0]["amount_minor"], h[-1]["amount_minor"],
                             h[-1]["channel"], h[-1]["device_id"] != h[0]["device_id"],
                             h[-1]["credit_account_id"] != h[0]["credit_account_id"])
                if s["stratum"] == "exact_indicator_match":
                    pairs[s["pair_id"]].append((t["label"], signature))
                else:
                    ranges[t["scenario_id"], t["label"]].add(
                        h[-1]["amount_minor"] // h[0]["amount_minor"])
            for items in pairs.values():
                self.assertEqual({x[0] for x in items}, {"confirmed_fraud", "confirmed_legitimate"})
                self.assertEqual(items[0][1], items[1][1])
            for f in FAMILIES:
                self.assertTrue(ranges[f, "confirmed_fraud"] & ranges[f, "confirmed_legitimate"])

    def test_bad_seed_or_existing_output_fails(self):
        with self.assertRaises(ValueError):
            generate_suite(self.root / "bad", (1, 1, 2), "1" * 40)
        with self.assertRaises(FileExistsError):
            generate_suite(self.a, (11, 22, 33), "1" * 40)
