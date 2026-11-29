import hashlib
import json
import tempfile
import unittest
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from gasha_simulator.flows import FAMILIES, VERSION, generate_suite


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


class PublicFlowTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.a = self.root / "a"
        self.suite = generate_suite(self.a, (11, 22, 33), "1" * 40)

    def test_reproducible_and_bound(self):
        b = self.root / "b"
        self.assertEqual(self.suite, generate_suite(b, (11, 22, 33), "1" * 40))
        for path in self.a.rglob("*"):
            if path.is_file():
                self.assertEqual(path.read_bytes(), (b / path.relative_to(self.a)).read_bytes())
        self.assertEqual(self.suite["generator_version"], VERSION)
        for split, summary in self.suite["cohorts"].items():
            root = self.a / split
            manifest = json.loads((root / "manifest.json").read_bytes())
            projection = json.loads((root / "replay-projection.json").read_bytes())
            self.assertEqual(projection["restricted_manifest_sha256"], summary["manifest_sha256"])
            self.assertEqual(set(projection), {"schema", "generator_version", "tenant_id",
                                               "dataset_id", "data_class", "scope", "events",
                                               "restricted_manifest_sha256"})
            for name, meta in manifest["files"].items():
                raw = (root / name).read_bytes()
                self.assertEqual(meta["sha256"], hashlib.sha256(raw).hexdigest())
                self.assertEqual(meta["rows"], len(raw.splitlines()))
            for name, key in (("manifest.json", "manifest_sha256"),
                              ("replay-projection.json", "projection_sha256")):
                self.assertEqual(hashlib.sha256((root / name).read_bytes()).hexdigest(), summary[key])

    def test_directional_topology_and_target_semantics(self):
        total = Counter()
        seen = set()
        count = 0
        for split in ("train", "validation", "test"):
            root = self.a / split
            ev = rows(root / "events.jsonl")
            count += len(ev)
            self.assertEqual([e["event_time"] for e in ev], sorted(e["event_time"] for e in ev))
            by_id = {e["event_id"]: e for e in ev}
            self.assertEqual(len(by_id), len(ev))
            groups = {g["episode_id"]: g for g in rows(root / "groups.jsonl")}
            profiles = {p["account_id"]: p for p in rows(root / "profiles.jsonl")}
            group_events = []
            for g in groups.values():
                keys = {g["group_id"], g["episode_id"], *g["entity_ids"], *g["event_ids"]}
                self.assertFalse(keys & seen)
                seen.update(keys)
                group_events.extend(g["event_ids"])
            self.assertEqual(Counter(group_events), Counter(by_id.keys()))
            counts = Counter()
            for t in rows(root / "truth.jsonl"):
                family = t["scenario_id"]
                counts[family, t["label"]] += 1
                g = groups[t["episode_id"]]
                h = [by_id[k] for k in g["event_ids"]]
                hub = t["subject_entity_id"]
                inbound = [e for e in h if e["credit_account_id"] == hub]
                outbound = [e for e in h if e["debit_account_id"] == hub]
                self.assertEqual(len(h), 5)
                self.assertEqual(t["affected_event_ids"], [h[-1]["event_id"]])
                self.assertEqual(t["observed_at"], h[-1]["available_at"])
                self.assertEqual((datetime.fromisoformat(t["matures_at"]) -
                                  datetime.fromisoformat(t["observed_at"])).total_seconds(), 86400)
                if family == "MM-01":
                    self.assertEqual((len(inbound), len(outbound)), (2, 3))
                    self.assertLess(inbound[-1]["event_time"], outbound[0]["event_time"])
                elif family == "MM-03":
                    self.assertEqual((len(inbound), len(outbound)), (1, 4))
                    self.assertEqual(len({e["credit_account_id"] for e in outbound}), 4)
                    self.assertLess(inbound[0]["event_time"], outbound[0]["event_time"])
                else:
                    self.assertEqual(len({e["debit_account_id"] for e in inbound}), 4)
                    self.assertEqual(h[-1]["credit_account_id"], hub)
                    self.assertEqual(len(inbound), 5 if family == "MM-02" else 4)
                for e in h:
                    self.assertEqual(e["status"], "settled")
                    self.assertGreater(e["amount_minor"], 0)
                    self.assertGreater(e["available_at"], e["event_time"])
                    p = profiles[e["debit_account_id"]]
                    self.assertEqual(p["customer_id"], e["debit_customer_id"])
                    self.assertEqual(p["device_id"], e["device_id"])
                    self.assertIn(e["credit_account_id"], profiles)
                    self.assertTrue({e[k] for k in ("debit_account_id", "credit_account_id",
                        "debit_customer_id", "device_id", "session_id")} <= set(g["entity_ids"]))
                    self.assertFalse(set(e) & {"scenario_id", "episode_id", "label", "pair_id",
                                               "stratum", "seed", "group_id", "split"})
            for f in FAMILIES:
                for label in ("confirmed_fraud", "confirmed_legitimate"):
                    self.assertEqual(counts[f, label], 30 if split == "train" else 10)
            total.update(counts)
        self.assertEqual(count, 2000)
        self.assertTrue(all(n == 50 for n in total.values()))

    def test_matched_topologies_and_shared_observable_support(self):
        for split in ("train", "validation", "test"):
            root = self.a / split
            by_id = {e["event_id"]: e for e in rows(root / "events.jsonl")}
            groups = {g["episode_id"]: g for g in rows(root / "groups.jsonl")}
            strata = {s["episode_id"]: s for s in rows(root / "strata.jsonl")}
            pairs = defaultdict(list)
            support = defaultdict(set)
            for t in rows(root / "truth.jsonl"):
                s = strata[t["episode_id"]]
                h = [by_id[k] for k in groups[t["episode_id"]]["event_ids"]]
                # Canonicalize identifiers by observed equality, not by label.
                names = {}
                def norm(k):
                    return names.setdefault(k, len(names))
                signature = tuple((norm(e["debit_account_id"]), norm(e["credit_account_id"]),
                                   e["amount_minor"], e["channel"]) for e in h)
                if s["stratum"] == "exact_indicator_match":
                    pairs[s["pair_id"]].append((t["label"], signature))
                else:
                    support[t["scenario_id"], t["label"]].add(h[-1]["amount_minor"] /
                                                               h[0]["amount_minor"])
            for items in pairs.values():
                self.assertEqual({x[0] for x in items}, {"confirmed_fraud", "confirmed_legitimate"})
                self.assertEqual(items[0][1], items[1][1])
            for f in FAMILIES:
                self.assertTrue(support[f, "confirmed_fraud"] &
                                support[f, "confirmed_legitimate"])

    def test_bad_seeds_and_existing_output(self):
        with self.assertRaises(ValueError):
            generate_suite(self.root / "bad", (1, 1, 2), "1" * 40)
        with self.assertRaises(FileExistsError):
            generate_suite(self.a, (11, 22, 33), "1" * 40)
