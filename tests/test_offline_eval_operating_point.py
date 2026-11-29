"""Constructed public arithmetic controls, never trained model evidence."""
import json
import unittest

from offline_eval.budget import freeze_budget
from offline_eval.freeze_v2 import canonical, digest
from offline_eval.operating_point import (
    freeze_metric_plan, select_validation, evaluate_test, _select)
from test_offline_eval_truth_v2 import inputs

CUTOFFS = dict(train="2026-01-02T00:00:00+00:00",
               validation="2026-01-03T00:00:00+00:00",
               test="2026-01-05T00:00:00+00:00")
CONFIG = dict(baseline="a"*64, candidate="b"*64)
LABELS = ("confirmed_fraud", "confirmed_legitimate", "unknown")


def controls(split, values):
    frozen, fsha = inputs()[:2]
    c = next(c for c in json.loads(frozen)["cohorts"] if c["split"] == split)
    rows = sorted(c["rows"], key=lambda r: r["event_id"])
    ids = [r["event_id"] for r in rows]
    scores = {arm: dict(zip(ids, values)) for arm in CONFIG}
    rank, rsha = freeze_budget(frozen, fsha, split, scores, 2)
    # Deliberately constructed metric inputs, not generator truth evidence.
    labels = [LABELS[0], LABELS[1], LABELS[0], LABELS[2]]
    ledger = canonical(dict(version="public-truth-ledger/1",
        scope="protected public fixture plumbing only; no fit", split=split,
        frozen_sha256=fsha, manifest_sha256=c["manifest_sha256"],
        as_of=CUTOFFS[split], eligible=len(ids),
        counts={label: labels.count(label) for label in LABELS},
        rows=[dict(event_id=r["event_id"], episode_id=r["episode_id"],
                   scenario_id="APP-01", label=y) for r,y in zip(rows,labels)]))
    return rank, rsha, ledger, digest(ledger), scores


class OperatingPointTests(unittest.TestCase):
    def plan(self, cutoffs=CUTOFFS, probability_arms=("candidate",)):
        return freeze_metric_plan(*inputs()[:2], CONFIG, probability_arms, 0, cutoffs)

    def test_temporal_plan_and_semantics(self):
        p, h = self.plan()
        self.assertEqual((p,h), self.plan())
        self.assertNotEqual(h, self.plan(probability_arms=())[1])
        for split, cutoff in (("train","2026-01-02T00:01:00+00:00"),
                              ("validation","2026-01-03T00:01:00+00:00"),
                              ("test","2026-01-03T00:00:00+00:00")):
            with self.assertRaises(ValueError):
                self.plan(dict(CUTOFFS, **{split:cutoff}))

    def test_whole_ties_and_undefined_validation(self):
        labels = dict(a=LABELS[0], b=LABELS[1], c=LABELS[2])
        self.assertEqual(_select(dict(a=.8,b=.8,c=.9), labels, 0)["threshold"], .9)
        self.assertIsNone(_select(dict(a=.8,b=.8,c=.8), labels, 0)["threshold"])
        self.assertEqual(_select(dict(a=.8,b=.8,c=.8), labels, 10000)["threshold"], .8)
        self.assertEqual(_select(dict(a=.8),dict(a=LABELS[0]),0)["status"],"NOT_EVALUABLE")

    def test_threshold_frozen_on_validation_not_test(self):
        plan = self.plan()
        validation = controls("validation", [.9,.6,.8,.7])
        selected = select_validation(*plan, *validation)
        self.assertEqual(json.loads(selected[0])["arms"]["candidate"]["threshold"], .7)
        test = controls("test",[.6,.95,.8,.7])
        report = json.loads(evaluate_test(*plan,*selected,*test)[0])
        arm = report["arms"]["candidate"]
        self.assertEqual(arm["threshold"],.7)
        self.assertEqual(arm["counts"]["fpr_known"],1)
        self.assertEqual(arm["counts"]["recall_known"],.5)
        self.assertEqual(arm["counts"]["unknown_selected"],1)
        self.assertFalse(arm["test_fpr_within_validation_cap"])
        self.assertEqual(evaluate_test(*plan,*selected,*test),
                         evaluate_test(*plan,*selected,*test))

    def test_wrong_split_late_cutoff_and_changed_plan_reject(self):
        plan = self.plan()
        validation = controls("validation", [.9,.6,.8,.7])
        test = controls("test",[.6,.95,.8,.7])
        selected = select_validation(*plan,*validation)
        with self.assertRaises(ValueError):
            select_validation(*plan,*test)
        with self.assertRaises(ValueError):
            evaluate_test(*plan,*selected,*validation)
        with self.assertRaises(ValueError):
            evaluate_test(*self.plan(probability_arms=()),*selected,*test)
        r, rh, ledger, _, scores = validation
        t = json.loads(ledger)
        t["as_of"] = CUTOFFS["test"]
        changed = canonical(t)
        with self.assertRaises(ValueError):
            select_validation(*plan,r,rh,changed,digest(changed),scores)

if __name__ == "__main__":
    unittest.main()
