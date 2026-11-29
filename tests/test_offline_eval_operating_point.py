"""Constructed public arithmetic controls, never trained model evidence."""
import json
import unittest

from offline_eval.budget import freeze_budget
from offline_eval.freeze_v2 import canonical, digest
from offline_eval.operating_point import (
    freeze_metric_plan, select_validation, evaluate_test, _select, _resolution)
from test_offline_eval_truth_v2 import inputs

CUTOFFS = dict(train="2026-01-02T00:00:00+00:00",
               validation="2026-01-03T00:00:00+00:00",
               test="2026-01-05T00:00:00+00:00")
CONFIG = dict(baseline="a"*64, candidate="b"*64)
LABELS = ("confirmed_fraud", "confirmed_legitimate", "unknown")


def controls(split, values, candidate_values=None):
    frozen, fsha = inputs()[:2]
    c = next(c for c in json.loads(frozen)["cohorts"] if c["split"] == split)
    rows = sorted(c["rows"], key=lambda r: r["event_id"])
    ids = [r["event_id"] for r in rows]
    scores = {arm: dict(zip(ids, values)) for arm in CONFIG}
    if candidate_values is not None:
        scores["candidate"] = dict(zip(ids, candidate_values))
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

    def test_finite_negative_resolution(self):
        counts = dict(known_negatives=70)
        r = _resolution(counts, 100)
        self.assertEqual(r["attainable_false_positives"], 0)
        self.assertAlmostEqual(r["one_false_positive_rate"], 1/70)
        self.assertEqual(r["inferential_compliance"], "NOT_EVALUABLE")
        self.assertEqual(_resolution(counts, 142)["attainable_false_positives"], 0)
        self.assertEqual(_resolution(counts, 143)["attainable_false_positives"], 1)
        self.assertIsNone(_resolution(dict(known_negatives=0), 100)["attainable_false_positives"])
        labels = {"p": LABELS[0], **{str(i): LABELS[1] for i in range(70)}}
        scores = {k: .1 for k in labels}
        scores.update(p=.9, **{"0": .8})
        self.assertEqual(_select(scores, labels, 142)["threshold"], .9)
        self.assertEqual(_select(scores, labels, 143)["threshold"], .8)

    def test_same_fpr_unequal_workload_and_no_alert_threshold(self):
        plan = self.plan()
        validation = controls("validation", [.9,.6,.8,.7], [.8,.9,.7,.6])
        selection = select_validation(*plan, *validation)
        v = json.loads(selection[0])["arms"]
        self.assertEqual(v["baseline"]["threshold_kind"], "NONEMPTY_VALIDATION_SELECTION")
        self.assertEqual(v["candidate"]["threshold_kind"], "NO_ALERT_THRESHOLD")
        test = controls("test", [.9,.6,.8,.7], [.9,.6,.8,.7])
        report = json.loads(evaluate_test(*plan,*selection,*test)[0])
        b, c = (report["arms"][a] for a in ("baseline","candidate"))
        self.assertEqual(b["counts"]["fp"], c["counts"]["fp"])
        self.assertEqual(b["counts"]["unknown_selected"], 1)
        self.assertEqual(c["counts"]["selected"], 0)
        self.assertEqual(report["test_selected_difference"], -3)
        self.assertTrue(c["test_fpr_within_validation_cap"])
        self.assertEqual(c["test_fpr_resolution"]["inferential_compliance"], "NOT_EVALUABLE")
        self.assertIn("not equal alert budget", report["comparator_scope"])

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
