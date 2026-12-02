import hashlib
import json
import os
import tempfile
import unittest
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

from gasha_simulator.mixed import FAMILIES, FILES, VERSION, JOURNEY_SCHEMA, generate_suite


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class MixedPublicTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.root = Path(cls.tmp.name)
        cls.a = cls.root / "mixed"
        cls.source_sha = os.environ.get("FIXTURE_SOURCE_SHA", "1" * 40)
        cls.suite = generate_suite(cls.a, (11, 22, 33), cls.source_sha)

    def test_10k_reproducibility_and_manifest_hashes(self):
        b = self.root / "repeat"
        self.assertEqual(self.suite, generate_suite(b, (11, 22, 33), self.source_sha))
        for path in self.a.rglob("*"):
            if path.is_file():
                self.assertEqual(path.read_bytes(), (b / path.relative_to(self.a)).read_bytes())
        self.assertEqual(self.suite["generator_version"], VERSION)
        total = Counter()
        for split, summary in self.suite["cohorts"].items():
            root = self.a / split
            m = json.loads((root / "manifest.json").read_bytes())
            p = json.loads((root / "replay-projection.json").read_bytes())
            self.assertEqual(set(m["files"]), set(FILES))
            for name, meta in m["files"].items():
                self.assertEqual(sha(root / name), meta["sha256"])
                self.assertEqual(len(rows(root / name)), meta["rows"])
                self.assertTrue(all(r["dataset_id"] == m["dataset_id"]
                                    for r in rows(root / name)))
            self.assertEqual(sha(root / "manifest.json"), summary["manifest_sha256"])
            self.assertEqual(sha(root / "replay-projection.json"), summary["projection_sha256"])
            self.assertEqual(p["restricted_manifest_sha256"], summary["manifest_sha256"])
            self.assertEqual(p["events"], m["files"]["events.jsonl"])
            self.assertEqual(set(p), {"schema", "generator_version", "tenant_id",
                                      "dataset_id", "data_class", "scope", "events",
                                      "restricted_manifest_sha256"})
            self.assertEqual(summary["event_count"], 6000 if split == "train" else 2000)
            total.update({k: summary[k] for k in ("event_count", "journey_count",
                                                  "truth_count", "background_count")})
        self.assertEqual(total, dict(event_count=10000, journey_count=200,
                                     truth_count=700, background_count=7100))
        # Public aggregate digest evidence only; no raw records or seeds.
        print("PUBLIC MIXED FIXTURE:", json.dumps({
            "counts": dict(total), "source_sha": self.source_sha, "suite_sha256": sha(self.a / "suite.json"),
            "manifest_sha256": {k: v["manifest_sha256"]
                                for k, v in self.suite["cohorts"].items()}}, sort_keys=True))

    def test_seven_families_targets_groups_and_background(self):
        seen, all_counts = set(), Counter()
        for split in ("train", "validation", "test"):
            root = self.a / split
            m = json.loads((root / "manifest.json").read_bytes())
            ev = rows(root / "events.jsonl")
            by_id = {e["event_id"]: e for e in ev}
            self.assertEqual(len(by_id), len(ev))
            self.assertEqual(ev, sorted(ev, key=lambda e: (e["event_time"], e["event_id"])))
            groups = {g["episode_id"]: g for g in rows(root / "groups.jsonl")}
            event_membership = []
            for g in groups.values():
                keys = {g["group_id"], g["episode_id"], *g["entity_ids"], *g["event_ids"]}
                self.assertFalse(keys & seen)
                seen.update(keys)
                event_membership.extend(g["event_ids"])
                for key in g["event_ids"]:
                    e = by_id[key]
                    self.assertTrue({e[k] for k in ("debit_account_id", "credit_account_id",
                        "debit_customer_id", "device_id", "session_id")} <= set(g["entity_ids"]))
                    self.assertGreater(e["amount_minor"], 0)
                    self.assertLess(e["event_time"], e["available_at"])
                    self.assertFalse(set(e) & {"scenario_id", "label", "episode_id",
                                               "group_id", "stratum", "seed", "split"})
                    self.assertLess(e["available_at"], m["observation_window"]["end_exclusive"])
            self.assertEqual(Counter(event_membership), Counter(by_id.keys()))
            truth = rows(root / "truth.jsonl")
            counts = Counter((r["scenario_id"], r["label"]) for r in truth)
            for f in FAMILIES:
                for label in ("confirmed_fraud", "confirmed_legitimate"):
                    self.assertEqual(counts[f, label], 30 if split == "train" else 10)
            all_counts.update(counts)
            for t in truth:
                g = groups[t["episode_id"]]
                self.assertEqual(t["affected_event_ids"], [g["event_ids"][-1]])
                e = by_id[g["event_ids"][-1]]
                role = "credit" if t["scenario_id"] in ("MM-02", "APP-02") else "debit"
                self.assertEqual(t["subject_entity_id"], e[role + "_account_id"])
                self.assertEqual(t["observed_at"], e["available_at"])
                self.assertEqual(datetime.fromisoformat(t["matures_at"]) -
                                 datetime.fromisoformat(t["observed_at"]), timedelta(hours=24))
                self.assertLess(t["matures_at"], m["truth_join_not_before"])
            targets = {t["episode_id"] for t in truth}
            background = [g for g in groups.values() if g["episode_id"] not in targets]
            self.assertEqual(sum(len(g["event_ids"]) for g in background),
                             m["sampling_design"]["background_payments"])
            channels = set()
            for g in background:
                history = [by_id[k] for k in g["event_ids"]]
                self.assertGreaterEqual(len(history), 10)
                self.assertEqual(len({e["debit_account_id"] for e in history}), 1)
                self.assertEqual(len({e["credit_account_id"] for e in history}), 3)
                channels.update(e["channel"] for e in history)
            self.assertEqual(channels, {"branch", "mobile", "internet"})
        self.assertEqual(len(all_counts), 14)
        self.assertTrue(all(n == 50 for n in all_counts.values()))

    def test_recovery_journey_chronology_and_paired_controls(self):
        ids = set()
        for split in ("train", "validation", "test"):
            root = self.a / split
            payments = {e["event_id"]: e for e in rows(root / "events.jsonl")}
            groups = {g["episode_id"]: g for g in rows(root / "groups.jsonl")}
            strata = {s["episode_id"]: s for s in rows(root / "strata.jsonl")}
            journeys = defaultdict(list)
            for j in rows(root / "journeys.jsonl"):
                self.assertNotIn(j["event_id"], ids)
                self.assertNotIn(j["event_id"], payments)
                ids.add(j["event_id"])
                self.assertEqual(j["schema_version"], JOURNEY_SCHEMA)
                self.assertLess(j["occurred_at"], j["received_at"])
                self.assertFalse(set(j) & {"scenario_id", "label", "episode_id", "seed"})
                journeys[j["account_id"]].append(j)
            paired = defaultdict(list)
            for t in rows(root / "truth.jsonl"):
                if t["scenario_id"] != "ATO-02":
                    continue
                group = groups[t["episode_id"]]
                history = [payments[k] for k in group["event_ids"]]
                target = history[-1]
                recovery, session = journeys.pop(t["subject_entity_id"])
                self.assertEqual(recovery["kind"], "account_security")
                self.assertIn(recovery["subtype"], {"credential_changed", "profile_changed"})
                self.assertEqual((session["kind"], session["subtype"]),
                                 ("device_session", "session_started"))
                self.assertLess(history[1]["available_at"], recovery["occurred_at"])
                self.assertLess(recovery["received_at"], session["occurred_at"])
                self.assertLess(session["received_at"], target["event_time"])
                self.assertEqual(session["session_id"], target["session_id"])
                self.assertEqual(session["device_id"], target["device_id"])
                self.assertNotEqual(history[0]["device_id"], target["device_id"])
                self.assertEqual(history[0]["credit_account_id"], target["credit_account_id"])
                self.assertTrue({session["device_id"], recovery["device_id"],
                                 session["session_id"], recovery["session_id"]} <= set(group["entity_ids"]))
                stratum = strata[t["episode_id"]]
                if stratum["stratum"] == "exact_indicator_match":
                    paired[stratum["pair_id"]].append((t["label"], recovery["subtype"],
                        tuple((e["amount_minor"], e["channel"]) for e in history)))
            self.assertFalse(journeys)
            for pair in paired.values():
                self.assertEqual(len(pair), 2)
                self.assertEqual({p[0] for p in pair}, {"confirmed_fraud", "confirmed_legitimate"})
                self.assertEqual(pair[0][1:], pair[1][1:])
        self.assertEqual(len(ids), 200)

    def test_invalid_seeds_and_existing_output(self):
        with self.assertRaises(ValueError):
            generate_suite(self.root / "invalid", (1, 1, 2), "1" * 40)
        with self.assertRaises(FileExistsError):
            generate_suite(self.a, (11, 22, 33), "1" * 40)
