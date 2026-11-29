"""Author-side accounting tests; optional pinned cross-PR public fixture."""
import json
import os
from pathlib import Path
import tempfile
import unittest

from offline_eval.budget import account_budget, freeze_budget
from offline_eval.freeze_v2 import SPLITS, digest, freeze_projected, project_public_manifests
from offline_eval.truth_v2 import account_truth
from test_offline_eval_truth_v2 import inputs

GENERATOR_SHA = "229ec9f8f0a29207347a3ea37eba148a3bfb5dd4"
SUITE_SHA = "0f30b16af386ec744a40bd55846fb63f8a910d087e9beecfb6e38b12801886d1"
MANIFESTS = {
    "train": "56ab148ac8c7b17df10b52b2216a4d1d4b3d39f3673dfa3a19296aa9380e09a6",
    "validation": "58b895de86872bad36a189af1e37584ce3b22679eb494e8127468227cb95d2d7",
    "test": "be2c36ffeab0539992affba00722bc0bb0bb1b93c604293d151c6058cb624420",
}


class BudgetTests(unittest.TestCase):
    def setUp(self):
        self.args = inputs()
        self.ids = sorted(r["event_id"] for r in json.loads(self.args[0])["cohorts"][-1]["rows"])
        self.ledger, self.ledger_sha = account_truth(*self.args)

    def test_unknown_consumes_budget_and_ties(self):
        # All scores tie; selection cannot inspect labels.
        scores = {name: dict.fromkeys(self.ids, 0) for name in ("baseline", "candidate")}
        rank, h = freeze_budget(*self.args[:3], scores, 2)
        self.assertEqual((rank,h), freeze_budget(*self.args[:3], scores, 2))
        raw, _ = account_budget(rank,h,self.ledger,self.ledger_sha)
        r = json.loads(raw)
        for arm in r["arms"].values():
            self.assertEqual(arm["tp"]+arm["fp"]+arm["unknown_selected"], 2)
            self.assertGreaterEqual(arm["unknown_selected"], 1)
            self.assertEqual(arm["boundary_tie_count"], 4)
            self.assertEqual(arm["tie_positive_count_range"], [0,1])
            self.assertIsNone(arm["fpr"])
        self.assertEqual(r["arms"]["baseline"], r["arms"]["candidate"])
        self.assertEqual(r["paired"]["unknown"]["baseline_only"], 0)
        self.assertEqual(r["candidate_minus_baseline_operational_precision_bounds"], [0,0])

    def test_missing_nonfinite_and_digest(self):
        scores = {name: dict.fromkeys(self.ids, 0) for name in ("baseline", "candidate")}
        for invalid in (float("nan"), float("inf"), True):
            scores["baseline"][self.ids[0]] = invalid
            with self.assertRaises(ValueError):
                freeze_budget(*self.args[:3], scores, 2)
        del scores["baseline"][self.ids[0]]
        with self.assertRaises(ValueError):
            freeze_budget(*self.args[:3], scores, 2)
        scores["baseline"][self.ids[0]] = 0
        rank,h = freeze_budget(*self.args[:3], scores, 0)
        with self.assertRaises(ValueError):
            account_budget(rank,h,self.ledger,"f"*64)
        r = json.loads(account_budget(rank,h,self.ledger,self.ledger_sha)[0])
        self.assertEqual(r["arms"]["baseline"]["possible_operational_precision"], [None,None])
        self.assertEqual(r["candidate_minus_baseline_operational_precision_bounds"], [None,None])

    def test_sharp_paired_bounds_with_discordant_unknowns(self):
        from itertools import product
        rows = json.loads(self.ledger)["rows"]
        positive = next(r["event_id"] for r in rows if r["label"] == "confirmed_fraud")
        u1,u2,u3 = [r["event_id"] for r in rows if r["label"] == "unknown"]
        for a,b in (({u1,u2},{positive,u2}), ({positive,u2},{u1,u2}),
                    ({u1,u2},{u2,u3}), ({u1,u2},{u1,u2})):
            scores = {"baseline": {k: int(k in a) for k in self.ids},
                      "candidate": {k: int(k in b) for k in self.ids}}
            rank,h = freeze_budget(*self.args[:3], scores, 2)
            result = json.loads(account_budget(rank,h,self.ledger,self.ledger_sha)[0])
            # Exhaustively resolve each unknown once, shared across both arms.
            possible = []
            for bits in product((0,1),repeat=3):
                labels = dict(zip((u1,u2,u3),bits))
                labels[positive] = 1
                possible.append((sum(labels[k] for k in b)-sum(labels[k] for k in a))/2)
            self.assertEqual(result["candidate_minus_baseline_operational_precision_bounds"],
                             [min(possible),max(possible)])

    def test_paired_attribution_and_episode_target_hits(self):
        truth = json.loads(self.ledger)
        positive = next(r["event_id"] for r in truth["rows"] if r["label"] == "confirmed_fraud")
        negative_control = next(k for k in self.ids if k != positive)
        scores = {"baseline": {k: int(k == negative_control) for k in self.ids},
                  "candidate": {k: int(k == positive) for k in self.ids}}
        rank,h = freeze_budget(*self.args[:3], scores, 1)
        r = json.loads(account_budget(rank,h,self.ledger,self.ledger_sha)[0])
        self.assertEqual(r["paired"]["confirmed_fraud"]["candidate_only"], 1)
        self.assertEqual(r["arms"]["baseline"]["fraud_episodes_by_family"]["APP-01"]["detected"], 0)
        self.assertEqual(r["arms"]["candidate"]["fraud_episodes_by_family"]["APP-01"]["detected"], 1)


@unittest.skipUnless(os.environ.get("PUBLIC_GENERATOR_SHA"), "pinned cross-PR generator required")
class CrossPRPublicTests(unittest.TestCase):
    def test_joint_suite_actual_bytes(self):
        from gasha_simulator.mixed import generate_suite
        self.assertEqual(os.environ["PUBLIC_GENERATOR_SHA"], GENERATOR_SHA)
        evaluator_sha = os.environ["EVALUATOR_SOURCE_SHA"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "fixture"
            generate_suite(root, (11,22,33), GENERATOR_SHA)
            self.assertEqual(digest((root/"suite.json").read_bytes()), SUITE_SHA)
            manifests = {s: (root/s/"manifest.json").read_bytes() for s in SPLITS}
            p = project_public_manifests(manifests, MANIFESTS, GENERATOR_SHA)
            events = {s: (root/s/"events.jsonl").read_bytes() for s in SPLITS}
            cohorts = {s: (p[s], events[s], (root/s/"groups.jsonl").read_bytes()) for s in SPLITS}
            frozen, fsha = freeze_projected(cohorts, {s:digest(p[s]) for s in SPLITS},
                                            GENERATOR_SHA, evaluator_sha)
            f = json.loads(frozen)
            for split, expected, positives, journeys in (("train",6000,210,120),
                            ("validation",2000,70,40),("test",2000,70,40)):
                m = json.loads(manifests[split])
                # Verify separate journey file integrity without feeding it into features.
                j = (root/split/"journeys.jsonl").read_bytes()
                self.assertEqual(digest(j),m["files"]["journeys.jsonl"]["sha256"])
                self.assertEqual(len(j.splitlines()),journeys)
                c = next(c for c in f["cohorts"] if c["split"] == split)
                self.assertEqual(len(c["rows"]),expected)
                self.assertNotIn("journeys.jsonl",json.loads(p[split])["files"])
                scores = {"baseline": {r["event_id"]:r["values"][0] for r in c["rows"]},
                          "candidate": {r["event_id"]:r["values"][1] for r in c["rows"]}}
                ranking,rsha = freeze_budget(frozen,fsha,split,scores,20)
                ledger,lsha = account_truth(frozen,fsha,split,manifests[split],MANIFESTS[split],
                    events[split],(root/split/"truth.jsonl").read_bytes(),m["truth_join_not_before"])
                t = json.loads(ledger)
                self.assertEqual(t["counts"],dict(confirmed_fraud=positives,
                    confirmed_legitimate=positives,unknown=expected-2*positives))
                report = json.loads(account_budget(ranking,rsha,ledger,lsha)[0])
                for arm in report["arms"].values():
                    self.assertEqual(arm["tp"]+arm["fp"]+arm["unknown_selected"],20)
                    self.assertEqual(len(arm["fraud_episodes_by_family"]),7)
                    self.assertTrue(all(x["eligible"] == positives//7
                        for x in arm["fraud_episodes_by_family"].values()))
            # Only aggregate provenance, no labels, scores, seeds or metrics in CI logs.
            print("CROSS-PR PUBLIC RECONCILIATION:", json.dumps(dict(
                generator_sha=GENERATOR_SHA,evaluator_sha=evaluator_sha,
                suite_sha256=SUITE_SHA,manifest_sha256=MANIFESTS,
                frozen_sha256=fsha,payments=10000,journeys=200,mature_targets=700,
                unknown=9300),sort_keys=True))


if __name__ == "__main__":
    unittest.main()
