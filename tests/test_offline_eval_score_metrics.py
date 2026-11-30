"""Known-cohort arithmetic controls, not trained model evidence."""
import json
import unittest

from offline_eval.budget import account_budget, freeze_budget
from offline_eval.freeze_v2 import canonical, digest
from offline_eval.score_metrics import _known_summary, account_scores
from offline_eval.truth_v2 import account_truth
from test_offline_eval_truth_v2 import inputs


class ScoreMetricsTests(unittest.TestCase):
    def test_tied_average_precision_and_unknown_exclusion(self):
        labels = dict(a="confirmed_fraud", b="confirmed_legitimate",
                      c="confirmed_fraud", d="confirmed_legitimate", u="unknown")
        scores = dict(a=.8,b=.8,c=.4,d=.1,u=1)
        result = _known_summary(scores,labels,False)
        self.assertAlmostEqual(result["average_precision_known"],7/12)
        self.assertEqual(result["unknown"],1)
        self.assertEqual(result["known_cohort_prevalence"],.5)
        self.assertEqual(result["constant_score_reference_ap"],.5)
        self.assertIsNone(result["probability_summary"])
        self.assertEqual(result,_known_summary(dict(reversed(list(scores.items()))),
                                               dict(reversed(list(labels.items()))),False))

    def test_probability_accounting_and_degenerate_labels(self):
        labels = dict(a="confirmed_fraud", b="confirmed_legitimate",u="unknown")
        scores = dict(a=1,b=.2,u=.9)
        r = _known_summary(scores,labels,True)["probability_summary"]
        self.assertAlmostEqual(r["brier_known"],.02)
        self.assertAlmostEqual(r["ece_known"],.1)
        self.assertEqual(r["bins"][9]["count"],1)
        self.assertEqual(sum(b["count"] for b in r["bins"]),2)
        self.assertIsNone(_known_summary({"u":.2},{"u":"unknown"},True)
                          ["probability_summary"]["brier_known"])
        self.assertIsNone(_known_summary({"a":1},{"a":"confirmed_fraud"},False)
                          ["average_precision_known"])
        with self.assertRaises(ValueError):
            _known_summary(dict(a=1,b=.2,u=2),labels,True)

    def test_digest_binding_and_explicit_probability_semantics(self):
        args = inputs()
        ids = [r["event_id"] for r in json.loads(args[0])["cohorts"][-1]["rows"]]
        scores = {a:dict.fromkeys(ids,.5) for a in ("baseline","candidate")}
        rank,h = freeze_budget(*args[:3],scores,2)
        ledger,lsha = account_truth(*args)
        raw,sha = account_scores(rank,h,ledger,lsha,scores,("candidate",))
        self.assertEqual((raw,sha), account_scores(rank,h,ledger,lsha,scores,("candidate",)))
        r = json.loads(raw)
        self.assertIsNone(r["arms"]["baseline"]["probability_summary"])
        self.assertEqual(r["arms"]["candidate"]["probability_summary"]["brier_known"],.25)
        self.assertIsNone(r["arms"]["candidate"]["average_precision_known"])
        scores["candidate"][ids[0]] = .6
        with self.assertRaises(ValueError):
            account_scores(rank,h,ledger,lsha,scores)
        with self.assertRaises(ValueError):
            account_scores(rank,h,ledger,lsha,scores,("unexpected",))


    def test_rehashed_ranking_must_match_scores_and_ties(self):
        args = inputs()
        ids = sorted(r["event_id"] for r in
                     json.loads(args[0])["cohorts"][-1]["rows"])
        scores = {a: dict.fromkeys(ids, .5) for a in ("baseline", "candidate")}
        rank, h = freeze_budget(*args[:3], scores, 2)
        ledger, lsha = account_truth(*args)
        account_scores(rank, h, ledger, lsha, scores)
        # Construct internally rehashed but semantically inconsistent artifacts.
        # The budget-only consumer has no raw scores and cannot check these.
        for mutation in ("selection", "order", "boundary", "policy"):
            with self.subTest(mutation=mutation):
                changed = json.loads(rank)
                arm = changed["arms"]["candidate"]
                if mutation == "selection":
                    arm["selected"] = ids[-2:]
                elif mutation == "order":
                    arm["selected"].reverse()
                elif mutation == "boundary":
                    arm["boundary_ties"] = ids[:2]
                else:
                    changed["tie_policy"] = "unspecified"
                raw = canonical(changed)
                account_budget(raw, digest(raw), ledger, lsha)
                with self.assertRaisesRegex(ValueError, "frozen ranking"):
                    account_scores(raw, digest(raw), ledger, lsha, scores)

    def test_unique_score_selection_and_empty_budget(self):
        args = inputs()
        ids = sorted(r["event_id"] for r in
                     json.loads(args[0])["cohorts"][-1]["rows"])
        scores = {a: {key: i / len(ids) for i, key in enumerate(ids)}
                  for a in ("baseline", "candidate")}
        ledger, lsha = account_truth(*args)
        for k in (0, 2, len(ids)):
            rank, h = freeze_budget(*args[:3], scores, k)
            account_scores(rank, h, ledger, lsha, scores)
        rank, _ = freeze_budget(*args[:3], scores, 2)
        changed = json.loads(rank)
        arm = changed["arms"]["candidate"]
        arm["selected"] = [ids[0], ids[-2]]
        raw = canonical(changed)
        account_budget(raw, digest(raw), ledger, lsha)
        with self.assertRaisesRegex(ValueError, "frozen ranking"):
            account_scores(raw, digest(raw), ledger, lsha, scores)


if __name__ == "__main__":
    unittest.main()
