"""Author-side tests of protected accounting and homogeneous suite regimes."""
import json
import unittest
from datetime import timedelta

from offline_eval.contract import _time
from offline_eval.freeze_v2 import (SPLITS, canonical, digest, freeze_projected,
                                    project_public_manifests)
from offline_eval.truth_v2 import account_truth
from test_offline_eval_freeze_v2 import SHA, fixtures, uid


def suite(version="offline-episode-2.0.0", mutate=None, mixed=False):
    data, hashes = fixtures()
    truth_bytes = {}
    for i, split in enumerate(SPLITS):
        raw, events, groups = data[split]
        m = json.loads(raw)
        rows = [json.loads(line) for line in events.splitlines()]
        selected = rows[-1]
        observed = max(_time(e["available_at"]) for e in rows)
        family = "MM-02" if version == "offline-flow-public-2.2.0" else "APP-01"
        label = dict(tenant_id="synthetic-lab", dataset_id=m["dataset_id"],
                     episode_id=uid(100*(i+1)+20), scenario_id=family,
                     label="confirmed_fraud", label_basis="generator_ground_truth_only",
                     observed_at=observed.isoformat(),
                     matures_at=(observed+timedelta(hours=24)).isoformat(),
                     affected_event_ids=[selected["event_id"]],
                     subject_entity_id=selected["credit_account_id" if family == "MM-02"
                                                else "debit_account_id"])
        labels = [label]
        if mutate:
            mutate(split, labels, rows)
        t = b"".join(map(canonical, labels))
        v = "offline-overlap-public-2.1.0" if mixed and split == "test" else version
        m["generator_version"] = v
        if v != "offline-episode-2.0.0":
            m["files"]["strata.jsonl"] = dict(sha256="e"*64, rows=1)
        m["files"]["truth.jsonl"] = dict(sha256=digest(t), rows=len(labels))
        m["dataset_digest"] = digest(canonical(dict(dataset_id=m["dataset_id"], files=m["files"])))
        raw = canonical(m)
        data[split] = (raw, events, groups)
        hashes[split] = digest(raw)
        truth_bytes[split] = t
    return data, hashes, truth_bytes


def projections(data, hashes):
    p = project_public_manifests({s: data[s][0] for s in SPLITS}, hashes, SHA)
    return ({s: (p[s], data[s][1], data[s][2]) for s in SPLITS},
            {s: digest(p[s]) for s in SPLITS})


def inputs(version="offline-episode-2.0.0", mutate=None):
    data, hashes, truth = suite(version, mutate)
    frozen, bound = freeze_projected(*projections(data, hashes), SHA, "d"*40)
    return [frozen, bound, "test", data["test"][0], hashes["test"],
            data["test"][1], truth["test"], "2026-01-05T00:00:00+00:00"]


class TruthTests(unittest.TestCase):
    def test_mature_target_only_context_unknown(self):
        args = inputs()
        raw, sha = account_truth(*args)
        self.assertEqual((raw, sha), account_truth(*args))
        self.assertEqual(sha, digest(raw))
        result = json.loads(raw)
        self.assertEqual(result["eligible"], 4)
        self.assertEqual(result["counts"], dict(confirmed_fraud=1, confirmed_legitimate=0, unknown=3))

    def test_maturity_boundary(self):
        args = inputs()
        maturity = _time(json.loads(args[6])["matures_at"])
        args[-1] = (maturity-timedelta(microseconds=1)).isoformat()
        self.assertEqual(json.loads(account_truth(*args)[0])["counts"]["unknown"], 4)
        args[-1] = maturity.isoformat()
        self.assertEqual(json.loads(account_truth(*args)[0])["counts"]["confirmed_fraud"], 1)

    def test_unknown_label_is_not_negative(self):
        def mutate(split, labels, rows):
            labels[0]["label"] = "unknown"
        result = json.loads(account_truth(*inputs(mutate=mutate))[0])
        self.assertEqual(result["counts"], dict(confirmed_fraud=0, confirmed_legitimate=0, unknown=4))

    def test_credit_subject_and_wrong_role(self):
        version = "offline-flow-public-2.2.0"
        self.assertEqual(json.loads(account_truth(*inputs(version))[0])["counts"]["confirmed_fraud"], 1)
        def mutate(split, labels, rows):
            labels[0]["subject_entity_id"] = rows[-1]["debit_account_id"]
        with self.assertRaisesRegex(ValueError, "wrong-subject"):
            account_truth(*inputs(version, mutate))

    def test_orphan_duplicate_and_premature_observation(self):
        for kind in ("orphan", "duplicate", "premature", "wrong_tenant"):
            with self.subTest(kind=kind):
                def mutate(split, labels, rows):
                    if kind == "orphan":
                        labels[0]["affected_event_ids"] = [uid(99999)]
                    elif kind == "duplicate":
                        labels.append(dict(labels[0]))
                    elif kind == "wrong_tenant":
                        labels[0]["tenant_id"] = "other"
                    else:
                        labels[0]["observed_at"] = rows[0]["available_at"]
                with self.assertRaises(ValueError):
                    account_truth(*inputs(mutate=mutate))

    def test_digest_and_cutoff_rejections(self):
        for index, replacement in ((1, "f"*64), (4, "f"*64),
                                   (6, b'{}'), (7, "2026-01-03T00:00:00+00:00")):
            args = inputs()
            args[index] = replacement
            with self.assertRaises(ValueError):
                account_truth(*args)

    def test_mixed_regime_at_both_boundaries(self):
        data, hashes, _ = suite(mixed=True)
        with self.assertRaisesRegex(ValueError, "mixed suite regime"):
            projections(data, hashes)
        data, hashes, _ = suite()
        p, h = projections(data, hashes)
        raw, e, g = p["test"]
        obj = json.loads(raw)
        obj["generator_version"] = "offline-overlap-public-2.1.0"
        raw = canonical(obj)
        p["test"] = (raw, e, g)
        h["test"] = digest(raw)
        with self.assertRaisesRegex(ValueError, "mixed suite regime"):
            freeze_projected(p, h, SHA, "d"*40)


if __name__ == "__main__":
    unittest.main()
