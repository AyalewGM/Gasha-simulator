import hashlib
import json
import tempfile
import unittest
from collections import Counter
from datetime import datetime
from pathlib import Path

from gasha_simulator.episodes import generate_suite


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


class EpisodeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.a = self.root / "a"
        self.sha = "1" * 40  # test placeholder
        self.suite = generate_suite(self.a, (11, 22, 33), self.sha)

    def test_repeatability_and_file_integrity(self):
        b = self.root / "b"
        self.assertEqual(self.suite, generate_suite(b, (11, 22, 33), self.sha))
        for p in self.a.rglob("*"):
            if p.is_file():
                self.assertEqual(p.read_bytes(), (b / p.relative_to(self.a)).read_bytes())
        for split, summary in self.suite["cohorts"].items():
            root = self.a / split
            raw = (root / "manifest.json").read_bytes()
            self.assertEqual(hashlib.sha256(raw).hexdigest(), summary["manifest_sha256"])
            for name, meta in json.loads(raw)["files"].items():
                data = (root / name).read_bytes()
                self.assertEqual(hashlib.sha256(data).hexdigest(), meta["sha256"])
                self.assertEqual(len(data.splitlines()), meta["rows"])

    def test_group_and_seed_isolation(self):
        seen, datasets = set(), set()
        previous_end = None
        for split in ("train", "validation", "test"):
            root = self.a / split
            m = json.loads((root / "manifest.json").read_bytes())
            start, end = (m["observation_window"][k] for k in ("start", "end_exclusive"))
            if previous_end is not None:
                self.assertGreaterEqual(start, previous_end)
            previous_end = end
            self.assertNotIn(m["dataset_id"], datasets)
            datasets.add(m["dataset_id"])
            events = rows(root / "events.jsonl")
            ids = [e["event_id"] for e in events]
            self.assertEqual(len(ids), len(set(ids)))
            self.assertEqual([e["event_time"] for e in events],
                             sorted(e["event_time"] for e in events))
            grouped = []
            for g in rows(root / "groups.jsonl"):
                current = {g["group_id"], g["episode_id"], *g["entity_ids"], *g["event_ids"]}
                self.assertFalse(seen & current)
                seen.update(current)
                grouped.extend(g["event_ids"])
            self.assertEqual(Counter(grouped), Counter(ids))
            for e in events:
                self.assertEqual(e["dataset_id"], m["dataset_id"])
                self.assertLessEqual(start, e["event_time"])
                self.assertLessEqual(e["event_time"], e["available_at"])
                self.assertLess(e["available_at"], end)
        b = self.root / "b"
        generate_suite(b, (44, 55, 66), self.sha)
        self.assertFalse(seen & {e["event_id"] for p in b.glob("*/events.jsonl") for e in rows(p)})

    def test_matched_indicators_and_maturity(self):
        counts = Counter()
        n = 0
        for split in ("train", "validation", "test"):
            root = self.a / split
            events = rows(root / "events.jsonl")
            n += len(events)
            lookup = {e["event_id"]: e for e in events}
            labels = rows(root / "truth.jsonl")
            groups = {g["episode_id"]: g for g in rows(root / "groups.jsonl")}
            matched = {"confirmed_fraud": Counter(), "confirmed_legitimate": Counter()}
            for t in labels:
                self.assertEqual(t["scenario_id"], "APP-01")
                self.assertEqual(t["label_basis"], "generator_ground_truth_only")
                h = [lookup[k] for k in groups[t["episode_id"]]["event_ids"]]
                target = h[-1]
                self.assertEqual(t["affected_event_ids"], [target["event_id"]])
                self.assertEqual(t["subject_entity_id"], target["debit_account_id"])
                self.assertEqual(h[0]["credit_account_id"], h[1]["credit_account_id"])
                self.assertNotEqual(target["credit_account_id"], h[0]["credit_account_id"])
                self.assertGreaterEqual(target["amount_minor"], 4 * h[0]["amount_minor"])
                self.assertEqual(t["observed_at"], target["available_at"])
                self.assertEqual((datetime.fromisoformat(t["matures_at"]) -
                                  datetime.fromisoformat(t["observed_at"])).total_seconds(), 86400)
                matched[t["label"]][(h[0]["amount_minor"], target["amount_minor"])] += 1
                counts[t["label"]] += 1
                for e in h:
                    self.assertFalse(set(e) & {"scenario_id", "label", "episode_id", "group_id",
                                               "split", "matures_at", "label_basis", "profile"})
            self.assertEqual(matched["confirmed_fraud"], matched["confirmed_legitimate"])
            if split == "test":
                self.assertEqual(Counter(t["label"] for t in labels),
                                 {"confirmed_fraud": 10, "confirmed_legitimate": 10})
        self.assertEqual(counts, {"confirmed_fraud": 50, "confirmed_legitimate": 50})
        self.assertEqual(n, 300)

    def test_invalid_config_and_overwrite(self):
        for seeds, sha in (((1, 1, 2), self.sha), ((-1, 2, 3), self.sha),
                           ((1, 2), self.sha), ((1, 2, 3), "bad")):
            with self.assertRaises(ValueError):
                generate_suite(self.root / "bad", seeds, sha)
        self.assertFalse((self.root / "bad").exists())
        with self.assertRaises(FileExistsError):
            generate_suite(self.a, (11, 22, 33), self.sha)
