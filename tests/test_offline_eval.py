import hashlib
import json
import tempfile
import unittest
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import UUID

from offline_eval.contract import (
    FEATURE_NAMES, LABEL_SCOPE, features, load_fixture, require_binary_labels,
    temporal_partitions,
)

BASE = datetime(2026, 1, 1, tzinfo=UTC)


def uid(n):
    return str(UUID(int=n))


def event(n, minute, account=100, beneficiary=200):
    t = (BASE + timedelta(minutes=minute)).isoformat()
    p = {"event_id": uid(n), "occurred_at": t, "channel": "mobile",
         "transaction_type": "transfer", "amount": "12.50", "currency": "USD",
         "sender_customer_id": uid(account + 1000), "sender_account_id": uid(account),
         "beneficiary_id": uid(beneficiary), "beneficiary_type": "external",
         "destination_institution_id": "synthetic-destination",
         "device_id": uid(account + 2000), "correlation_id": uid(n + 10000),
         "operating_mode": "shadow"}
    return {"tenant_id": "synthetic-lab", "source_system": "synthetic-core-banking",
            "schema_version": "1.0", "payload": p, "received_at": t,
            "correlation_id": p["correlation_id"]}


def encoded(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
            + "\n").encode("ascii")


def fixture(root, events, truth=None):
    config = {"seed": 7, "customers": 1, "events": len(events), "days": 1}
    if truth is None:
        truth = [{"event_id": e["payload"]["event_id"], "label": "legitimate",
                  "label_basis": "generator_intent_only"} for e in events]
    files = {}
    for name, rows in (("events.jsonl", events), ("truth.jsonl", truth),
                       ("profiles.jsonl", [{"fictional_profile": True}])):
        data = b"".join(map(encoded, rows))
        (root / name).write_bytes(data)
        files[name] = {"sha256": hashlib.sha256(data).hexdigest(), "rows": len(rows)}
    m = {"dataset_id": hashlib.sha256(encoded({"version": "offline-fixture-1",
                                               **config})).hexdigest(),
         "generator_version": "offline-fixture-1", "config": config,
         "data_class": "fictional_synthetic_only", "schema": "reference-json/1.0",
         "base_time": BASE.isoformat(), "label_scope": LABEL_SCOPE, "files": files}
    (root / "manifest.json").write_bytes(encoded(m))


class PointInTimeTests(unittest.TestCase):
    def test_strict_past_ties_and_window(self):
        rows = features([event(1, 0), event(2, 60), event(3, 60),
                         event(4, 61), event(5, 61, account=101)])
        self.assertEqual(FEATURE_NAMES, ("amount", "sender_count_1h", "prior_pair_count"))
        self.assertEqual([r.values for r in rows], [
            (12.5, 0., 0.), (12.5, 1., 1.), (12.5, 1., 1.),
            (12.5, 2., 3.), (12.5, 0., 0.)])

    def test_prefix_invariant_and_beneficiary_separation(self):
        es = [event(1, 0), event(2, 1, beneficiary=201), event(3, 2)]
        self.assertEqual(features(es[:2]), features(es)[:2])
        self.assertEqual(features(es)[1].values, (12.5, 1., 0.))
        self.assertEqual(features(es)[2].values, (12.5, 2., 1.))

    def test_leakage_fields_rejected(self):
        for name in ("label", "scenario_id", "seed", "risk_score", "profile"):
            with self.subTest(name=name):
                e = event(1, 0)
                e["payload"][name] = 1
                with self.assertRaises(ValueError):
                    features([e])
        e = event(1, 0)
        e["label"] = "fraud"
        with self.assertRaises(ValueError):
            features([e])

    def test_invalid_events_rejected(self):
        for es in ([event(1, 1), event(2, 0)], [event(1, 0), event(1, 1)]):
            with self.assertRaises(ValueError):
                features(es)
        for key, value in (("tenant_id", "other"), ("received_at", "2026-01-02T00:00:00+00:00")):
            e = event(1, 0)
            e[key] = value
            with self.assertRaises(ValueError):
                features([e])
        for amount in ("NaN", "Infinity", "-1", "0", 1):
            e = event(1, 0)
            e["payload"]["amount"] = amount
            with self.assertRaises(ValueError):
                features([e])

    def test_explicit_cutoffs(self):
        rows = features([event(1, 0), event(2, 1), event(3, 1), event(4, 2)])
        split = temporal_partitions(rows, BASE + timedelta(minutes=1),
                                   BASE + timedelta(minutes=2))
        self.assertEqual(tuple(map(len, split)), (1, 2, 1))
        with self.assertRaises(ValueError):
            temporal_partitions(rows, BASE, BASE + timedelta(minutes=1))
        with self.assertRaises(ValueError):
            temporal_partitions(rows, BASE, BASE)
        with self.assertRaises(ValueError):
            temporal_partitions(rows + (rows[0],), BASE + timedelta(minutes=1),
                                BASE + timedelta(minutes=2))


class ManifestTests(unittest.TestCase):
    def test_manifest_and_reconciliation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            es = [event(1, 0), event(2, 1)]
            fixture(root, es)
            digest, rows = load_fixture(root)
            self.assertEqual(digest, hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest())
            self.assertEqual(rows, features(es))
            # The hash describes bytes, not bank provenance.
            with self.assertRaises(ValueError):
                require_binary_labels([0, 0])

    def test_tamper_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture(root, [event(1, 0)])
            with (root / "events.jsonl").open("ab") as f:
                f.write(b"\n")
            with self.assertRaises(ValueError):
                load_fixture(root)

    def test_truth_identity_and_scope_fail_closed(self):
        valid = {"event_id": uid(1), "label": "legitimate",
                 "label_basis": "generator_intent_only"}
        for truth in ([], [valid, valid], [dict(valid, event_id=uid(2))],
                      [dict(valid, label="fraud")]):
            with self.subTest(truth=truth), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                fixture(root, [event(1, 0)], truth)
                with self.assertRaises(ValueError):
                    load_fixture(root)

    def test_unsupported_manifest_and_partial_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(ValueError):
                load_fixture(root)
            fixture(root, [event(1, 0)])
            m = json.loads((root / "manifest.json").read_text())
            m["label_scope"] = "mixed"
            (root / "manifest.json").write_bytes(encoded(m))
            with self.assertRaises(ValueError):
                load_fixture(root)

    def test_binary_guard(self):
        for labels in ([], [0], [1], [0, True], [0, 2]):
            with self.assertRaises(ValueError):
                require_binary_labels(labels)
        require_binary_labels([0, 1])


if __name__ == "__main__":
    unittest.main()
