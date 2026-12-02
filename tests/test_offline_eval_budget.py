"""Author-side accounting tests; optional pinned cross-PR public fixture."""
import json
import os
from pathlib import Path
import tempfile
import unittest

from offline_eval.budget import account_budget, freeze_budget
from offline_eval.freeze_v2 import SPLITS, digest, freeze_projected, project_public_manifests
from offline_eval.truth_v2 import account_truth
from offline_eval.uncertainty import account_uncertainty
from offline_eval.freeze_v2 import canonical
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


    def test_global_equal_budget_can_hide_opposite_uc_failures(self):
        # Constructed counterexample from Fraud Intelligence #7265964369.
        # No fit, observed accuracy, or per-scenario reranking.
        from uuid import UUID
        f = json.loads(self.args[0])
        cohort = f["cohorts"][-1]
        rows = []
        for i, (family, label) in enumerate(
                [(family, label) for family in ("ATO-01", "MM-01")
                 for label in ("confirmed_fraud", "confirmed_legitimate")
                 for _ in range(10)] + [(None, "unknown"), ("APP-01", "unknown")]):
            key = str(UUID(int=i+1))
            rows.append(dict(event_id=key, episode_id=key,
                             scenario_id=family, label=label))
        cohort["rows"] = [dict(event_id=r["event_id"]) for r in rows]
        frozen = canonical(f)
        fh = digest(frozen)
        # Baseline selects ATO fraud and MM controls; candidate reverses.
        a = {r["event_id"]: int(i < 10 or 30 <= i < 40)
             for i,r in enumerate(rows)}
        b = {r["event_id"]: int(10 <= i < 30) for i,r in enumerate(rows)}
        ranking, rh = freeze_budget(frozen, fh, "test",
                                    dict(baseline=a,candidate=b), 20)
        ledger = json.loads(self.ledger)
        ledger.update(frozen_sha256=fh, eligible=len(rows), rows=rows,
                      counts=dict(confirmed_fraud=20, confirmed_legitimate=20, unknown=2))
        raw = canonical(ledger)
        result = json.loads(account_budget(ranking,rh,raw,digest(raw))[0])
        for arm in result["arms"].values():
            self.assertEqual((arm["tp"],arm["fp"],arm["tn"],arm["fn"]), (10,10,10,10))
            self.assertEqual((arm["recall"],arm["fpr"]), (.5,.5))
        breakdown = result["target_breakdown"]
        for family, uc, delta in (("ATO-01","UC-01",-1),("MM-01","UC-02",1)):
            item = breakdown["by_family"][family]
            self.assertEqual(item,breakdown["by_uc"][uc])
            self.assertEqual((item["mature_positives"],item["mature_negatives"]),(10,10))
            self.assertEqual(item["candidate_minus_baseline"]["recall"],delta)
            self.assertEqual(item["candidate_minus_baseline"]["fpr"],-delta)
            self.assertEqual(item["paired"]["confirmed_fraud"]["baseline_only"],10 if delta < 0 else 0)
            self.assertEqual(item["uncertainty_status"],"NOT_EVALUABLE")
        missing = breakdown["by_uc"]["UC-03"]
        self.assertEqual((missing["mature_positives"],missing["mature_negatives"]),(0,0))
        self.assertIsNone(missing["candidate_minus_baseline"]["recall"])
        self.assertIsNone(missing["arms"]["baseline"]["fpr"])
        self.assertEqual(missing["known_target_coverage"], 0)
        self.assertEqual(missing["unresolved_targets"], 1)
        self.assertIsNone(breakdown["by_family"]["APP-02"]["known_target_coverage"])
        self.assertEqual((breakdown["unknown_targets"], breakdown["unknown_context"]), (1,1))
        # Unknown targets cannot inflate family denominators. Even rehashed
        # missing or invented mature family metadata must fail closed.
        for family in (None,"INVENTED"):
            changed = json.loads(raw)
            changed["rows"][0]["scenario_id"] = family
            changed = canonical(changed)
            with self.assertRaises(ValueError):
                account_budget(ranking,rh,changed,digest(changed))


    def test_subgroup_maturity_coverage_distinguishes_equal_known_metrics(self):
        # Fraud Intelligence #7266834941: unresolved targets do not become
        # negatives and cannot vanish into the unknown context denominator.
        from uuid import UUID
        f = json.loads(self.args[0])
        cohort = f["cohorts"][-1]
        rows = []
        for i, (family, label) in enumerate(
                [(family, label) for family in ("ATO-01", "MM-01")
                 for label in ("confirmed_fraud", "confirmed_legitimate")]
                + [("ATO-01", "unknown")]*9 + [("MM-01", "unknown")]*9
                + [(None, "unknown")]):
            key = str(UUID(int=i+1))
            rows.append(dict(event_id=key, episode_id=key, scenario_id=family, label=label))
        cohort["rows"] = [dict(event_id=r["event_id"]) for r in rows]
        frozen = canonical(f)
        fh = digest(frozen)
        scores = {r["event_id"]: int(r["label"] == "confirmed_fraud") for r in rows}
        ranking, rh = freeze_budget(frozen, fh, "test", dict(baseline=scores,candidate=scores), 2)
        ledger = json.loads(self.ledger)
        ledger.update(frozen_sha256=fh, eligible=len(rows), rows=rows,
                      counts=dict(confirmed_fraud=2, confirmed_legitimate=2, unknown=19))
        def account():
            raw = canonical(ledger)
            return json.loads(account_budget(ranking,rh,raw,digest(raw))[0])
        first = account()
        for row in rows[4:13]:
            row["scenario_id"] = "MM-01"
        second = account()
        self.assertEqual(first["counts"], second["counts"])
        self.assertEqual(first["arms"], second["arms"])
        for level, a, b in (("by_family","ATO-01","MM-01"), ("by_uc","UC-01","UC-02")):
            old = first["target_breakdown"][level]
            new = second["target_breakdown"][level]
            self.assertEqual(old[a]["known_target_coverage"], 2/11)
            self.assertEqual(old[b]["known_target_coverage"], 2/11)
            self.assertEqual(new[a]["known_target_coverage"], 1)
            self.assertEqual(new[b]["known_target_coverage"], 2/20)
            for key in (a,b):
                self.assertEqual(old[key]["arms"],new[key]["arms"])
            self.assertEqual(sum(x["declared_targets"] for x in new.values()),22)
            self.assertEqual(sum(x["unresolved_targets"] for x in new.values()),18)
        self.assertEqual(second["target_breakdown"]["unknown_targets"],18)
        self.assertEqual(second["target_breakdown"]["unknown_context"],1)
        self.assertIsNone(second["target_breakdown"]["by_uc"]["UC-03"]["known_target_coverage"])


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
                for level in ("by_family", "by_uc"):
                    slices = report["target_breakdown"][level].values()
                    self.assertEqual(sum(x["mature_positives"] for x in slices),positives)
                    self.assertEqual(sum(x["mature_negatives"] for x in slices),positives)
                    self.assertEqual(sum(x["declared_targets"] for x in slices),2*positives)
                    self.assertEqual(sum(x["unresolved_targets"] for x in slices),0)
                    self.assertTrue(all(x["known_target_coverage"] == 1 for x in slices))
                self.assertEqual(report["target_breakdown"]["unknown_targets"],0)
                self.assertEqual(report["target_breakdown"]["unknown_context"],expected-2*positives)
                for level in ("by_family", "by_uc"):
                    slices = report["target_breakdown"][level].values()
                    for name in ("baseline","candidate"):
                        for metric in ("tp","fp","tn","fn"):
                            self.assertEqual(sum(x["arms"][name][metric] for x in slices),
                                             report["arms"][name][metric])
            # The loop ends at the pinned held-out test cohort. Use the same
            # frozen selections and protected ledger, never re-rank draws.
            strata = (root/"test"/"strata.jsonl").read_bytes()
            args = [frozen,fsha,ranking,rsha,ledger,lsha,manifests["test"],
                    MANIFESTS["test"],strata]
            raw, sha = account_uncertainty(*args, replicates=200)
            self.assertEqual((raw,sha), account_uncertainty(*args, replicates=200))
            u = json.loads(raw)
            self.assertEqual(u["support_status"], "SUPPORTED_PUBLIC_DESIGN")
            self.assertEqual(len(u["units_by_stratum"]), 15)
            for family in report["arms"]["baseline"]["fraud_episodes_by_family"]:
                for stratum in ("exact_indicator_match","overlap"):
                    self.assertEqual(u["units_by_stratum"][family+"/"+stratum],5)
            self.assertEqual(u["metrics"]["alert_rate_delta"]["observed"],0)
            self.assertEqual(u["metrics"]["known_recall_delta"]["observed"],
                (report["arms"]["candidate"]["tp"]-report["arms"]["baseline"]["tp"])/70)
            self.assertEqual(u["metrics"]["known_fpr_delta"]["observed"],
                (report["arms"]["candidate"]["fp"]-report["arms"]["baseline"]["fp"])/70)
            for level in ("by_family","by_uc"):
                for name, item in u[level].items():
                    self.assertEqual(item["support_status"],"SUPPORTED_PUBLIC_DESIGN")
                    target = report["target_breakdown"][level][name]
                    for metric, key in (("known_recall_delta","recall"),("known_fpr_delta","fpr")):
                        self.assertAlmostEqual(item["metrics"][metric]["observed"],
                            target["candidate_minus_baseline"][key])
            self.assertNotIn("pair_id",raw.decode())
            self.assertNotIn("episode_id",raw.decode())
            with self.assertRaises(ValueError):
                account_uncertainty(*args[:-1],strata+b" ",replicates=200)
            with self.assertRaises(ValueError):
                account_uncertainty(*args,replicates=0)
            # Identical frozen arms have no supported sampling interval.
            same_scores = {"baseline":scores["baseline"],"candidate":scores["baseline"]}
            same_rank,same_sha = freeze_budget(frozen,fsha,"test",same_scores,20)
            same = json.loads(account_uncertainty(frozen,fsha,same_rank,same_sha,
                ledger,lsha,manifests["test"],MANIFESTS["test"],strata,replicates=200)[0])
            self.assertTrue(all(v["observed"] == 0 and v["interval"] is None
                and v["status"] == "NOT_EVALUABLE" for v in same["metrics"].values()))
            for level in ("by_family","by_uc"):
                self.assertTrue(all(v["observed"] == 0 and v["interval"] is None
                    for item in same[level].values() for v in item["metrics"].values()))
            # An immature target blocks its family and UC, not unrelated
            # mature families; global intervals remain unsupported.
            changed = json.loads(ledger)
            target = next(row for row in changed["rows"] if row["label"] == "confirmed_fraud")
            family = target["scenario_id"]
            from offline_eval.budget import FAMILY_UC
            target["label"] = "unknown"
            changed["counts"]["confirmed_fraud"] -= 1
            changed["counts"]["unknown"] += 1
            changed = canonical(changed)
            partial = json.loads(account_uncertainty(frozen,fsha,ranking,rsha,
                changed,digest(changed),manifests["test"],MANIFESTS["test"],
                strata,replicates=200)[0])
            self.assertEqual(partial["support_status"],"NOT_EVALUABLE")
            self.assertEqual(partial["by_family"][family]["support_status"],"NOT_EVALUABLE")
            self.assertEqual(partial["by_uc"][FAMILY_UC[family]]["support_status"],"NOT_EVALUABLE")
            self.assertTrue(all(item["support_status"] == "SUPPORTED_PUBLIC_DESIGN"
                for name,item in partial["by_family"].items() if name != family))
            self.assertTrue(all(v["interval"] is None for v in partial["by_family"][family]["metrics"].values()))
            # Rehash a malformed public test manifest and every dependent
            # artifact to ensure semantic validation is not just a hash check.
            def rebound(stratum_rows):
                changed = b"".join(map(canonical,stratum_rows))
                manifest = json.loads(manifests["test"])
                manifest["files"]["strata.jsonl"] = dict(sha256=digest(changed),rows=len(stratum_rows))
                manifest["dataset_digest"] = digest(canonical(dict(
                    dataset_id=manifest["dataset_id"],files=manifest["files"])))
                mb = canonical(manifest)
                mh = digest(mb)
                fb = json.loads(frozen)
                fb["cohorts"][-1]["manifest_sha256"] = mh
                fb = canonical(fb)
                fh = digest(fb)
                rb = json.loads(ranking)
                rb.update(manifest_sha256=mh,frozen_sha256=fh)
                rb = canonical(rb)
                tb = json.loads(ledger)
                tb.update(manifest_sha256=mh,frozen_sha256=fh)
                tb = canonical(tb)
                return [fb,fh,rb,digest(rb),tb,digest(tb),mb,mh,changed]
            rows = [json.loads(line) for line in strata.splitlines()]
            with self.assertRaisesRegex(ValueError,"missing protected"):
                account_uncertainty(*rebound(rows[:-1]),replicates=200)
            with self.assertRaisesRegex(ValueError,"invalid protected pair"):
                account_uncertainty(*rebound(rows+[rows[0]]),replicates=200)
            wrong = [dict(row) for row in rows]
            wrong[0]["pair_id"] = next(row["pair_id"] for row in wrong
                if row["pair_id"] != wrong[0]["pair_id"])
            with self.assertRaisesRegex(ValueError,"pair must link"):
                account_uncertainty(*rebound(wrong),replicates=200)
            # Only aggregate provenance, no labels, scores, seeds or metrics in CI logs.
            print("CROSS-PR PUBLIC RECONCILIATION:", json.dumps(dict(
                generator_sha=GENERATOR_SHA,evaluator_sha=evaluator_sha,
                suite_sha256=SUITE_SHA,manifest_sha256=MANIFESTS,
                frozen_sha256=fsha,payments=10000,journeys=200,mature_targets=700,
                unknown=9300),sort_keys=True))


if __name__ == "__main__":
    unittest.main()
