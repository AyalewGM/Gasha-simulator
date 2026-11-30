"""Pinned public ATO-02 attribution control; no fitting or runtime claim.

The fixed amount/chain-priority arms are illustrative scores, not Gasha's
deterministic production baseline. Truth enters only after all rankings freeze.
"""
import json
import os
from pathlib import Path
import tempfile
import unittest

from offline_eval.budget import account_budget, freeze_budget
from offline_eval.freeze_v2 import SPLITS, digest, freeze_projected
from offline_eval.recovery import freeze_recovery
from offline_eval.score_metrics import _known_summary
from offline_eval.truth_v2 import account_truth
from test_offline_eval_budget import GENERATOR_SHA, MANIFESTS, SUITE_SHA
from test_offline_eval_recovery import inputs


def fixed_scores(base_rows, journey_rows):
    """Truth-free score construction on the complete common event universe."""
    amount = {r["event_id"]: r["values"][0] for r in base_rows}
    journey = {r["event_id"]: int(all(v is not None for v in r["values"]))
               for r in journey_rows}
    if (not amount or len(amount) != len(base_rows)
            or len(journey) != len(journey_rows) or amount.keys() != journey.keys()):
        raise ValueError("mismatched feature universe")
    # Fixed lexicographic chain-presence then amount priority, not a fitted
    # coefficient. Missing chain does not establish safety or absence.
    bonus = max(amount.values()) - min(amount.values()) + 1
    augmented = {k: amount[k] + bonus * journey[k] for k in amount}
    return amount, journey, augmented


class RecoveryAttributionTests(unittest.TestCase):
    def test_fixed_scores_and_complete_universe(self):
        base = [{"event_id": "a", "values": [10]}, {"event_id": "b", "values": [20]},
                {"event_id": "c", "values": [10]}]
        observations = [{"event_id": "a", "values": [900, 600, 300, 1]},
                        {"event_id": "b", "values": [None, None, None, None]},
                        {"event_id": "c", "values": [900, 600, 300, 1]}]
        a, j, b = fixed_scores(base, observations)
        self.assertEqual(j, {"a": 1, "b": 0, "c": 1})
        self.assertEqual(b["a"], b["c"])
        self.assertGreater(b["a"], b["b"])
        self.assertEqual(a["a"], a["c"])
        for invalid in (observations[:-1], observations + observations[:1]):
            with self.assertRaises(ValueError):
                fixed_scores(base, invalid)

    @unittest.skipUnless(os.environ.get("PUBLIC_GENERATOR_SHA"),
                         "pinned generator required")
    def test_pinned_ato02_shared_indicator_attribution(self):
        from gasha_simulator.mixed import generate_suite
        self.assertEqual(os.environ["PUBLIC_GENERATOR_SHA"], GENERATOR_SHA)
        evaluator = os.environ["EVALUATOR_SOURCE_SHA"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "fixture"
            generate_suite(root, (11, 22, 33), GENERATOR_SHA)
            self.assertEqual(digest((root / "suite.json").read_bytes()), SUITE_SHA)
            data = {s: tuple((root / s / n).read_bytes() for n in
                             ("manifest.json", "events.jsonl", "groups.jsonl"))
                    for s in SPLITS}
            journeys = {s: (root / s / "journeys.jsonl").read_bytes() for s in SPLITS}
            c, h, j, jh = inputs(data, MANIFESTS, journeys, GENERATOR_SHA)
            base, bsha = freeze_projected(c, h, GENERATOR_SHA, evaluator)
            recovery, rsha = freeze_recovery(c, h, j, jh, GENERATOR_SHA, evaluator)
            rec = json.loads(recovery)
            self.assertEqual(rec["base_frozen_sha256"], bsha)
            b_rows = json.loads(base)["cohorts"][-1]["rows"]
            j_rows = rec["cohorts"][-1]["rows"]
            amount, chain, augmented = fixed_scores(b_rows, j_rows)
            self.assertEqual(len(amount), 2000)
            # All arms are fixed on all test events, including unknown context,
            # before opening the protected truth ledger. Same global K.
            rank, ranksha = freeze_budget(base, bsha, "test",
                                         dict(baseline=amount, candidate=augmented), 20)
            ref_rank, ref_sha = freeze_budget(base, bsha, "test",
                                             dict(baseline=amount, candidate=chain), 20)
            manifest = json.loads(data["test"][0])
            truth, tsha = account_truth(
                base, bsha, "test", data["test"][0], MANIFESTS["test"],
                data["test"][1], (root / "test" / "truth.jsonl").read_bytes(),
                manifest["truth_join_not_before"])
            report, reportsha = account_budget(rank, ranksha, truth, tsha)
            account_budget(ref_rank, ref_sha, truth, tsha)
            labels = {r["event_id"]: r["label"] for r in json.loads(truth)["rows"]
                      if r["scenario_id"] == "ATO-02"}
            self.assertEqual(len(labels), 20)
            self.assertEqual(list(labels.values()).count("confirmed_fraud"), 10)
            self.assertEqual(list(labels.values()).count("confirmed_legitimate"), 10)
            vectors = {r["event_id"]: r["values"] for r in j_rows}
            self.assertTrue(all(vectors[k] == [900, 600, 300, 1] for k in labels))
            # No score using only the identical four-vector can discriminate.
            self.assertEqual({chain[k] for k in labels}, {1})
            summaries = {name: _known_summary({k: score[k] for k in labels},
                                              labels, False)
                         for name, score in (("journey_only", chain),
                                             ("amount", amount),
                                             ("amount_plus_chain_priority", augmented))}
            self.assertEqual(summaries["journey_only"]["average_precision_known"], .5)
            self.assertEqual(summaries["amount"]["average_precision_known"],
                             summaries["amount_plus_chain_priority"]["average_precision_known"])
            item = json.loads(report)["target_breakdown"]["by_family"]["ATO-02"]
            self.assertEqual((item["mature_positives"], item["mature_negatives"]), (10, 10))
            print("PUBLIC ATO02 ATTRIBUTION:", json.dumps(dict(
                suite_sha256=SUITE_SHA, base_sha256=bsha, recovery_sha256=rsha,
                ranking_sha256=ranksha, journey_reference_ranking_sha256=ref_sha,
                report_sha256=reportsha, global_budget=20, ato02_targets=20,
                journey_only_ap=.5, journey_only_tie_roc_auc=.5,
                hypothetical_all_chain_target_tp=10, hypothetical_all_chain_target_fp=10,
                amount_ap=summaries["amount"]["average_precision_known"],
                amount_plus_chain_ap=summaries["amount_plus_chain_priority"]["average_precision_known"],
                ato02_global_budget_arms=item["arms"],
                scope="public diagnostic only; no fit, bank accuracy or production baseline")))
