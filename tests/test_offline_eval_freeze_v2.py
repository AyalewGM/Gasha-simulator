"""Author-side boundary tests; constructed fictional rows, not generator evidence."""
import json
import unittest
from datetime import UTC, datetime, timedelta
from uuid import UUID

from offline_eval.freeze_v2 import (FEATURES, SPLITS, canonical, digest, freeze,
                                    freeze_projected, project_public_manifests)

SHA = "a" * 40


def uid(n):
    return str(UUID(int=n, version=5))


def fixtures(mutate=None):
    data, expected = {}, {}
    for i, split in enumerate(SPLITS):
        start = datetime(2026, 1, 1, tzinfo=UTC) + timedelta(days=i)
        end = start + timedelta(days=1)
        base = 100 * (i + 1)
        dataset = digest(str(i).encode())
        events = []
        # Second transaction occurred earlier, but was unavailable until after
        # the third; fourth shares third's availability time.
        for j, (t, a) in enumerate(((0, 5), (60, 180), (120, 125), (121, 125))):
            events.append(dict(tenant_id="synthetic-lab", dataset_id=dataset,
                event_id=uid(base+j), event_type="payment", channel="mobile",
                event_time=(start+timedelta(seconds=t)).isoformat(),
                available_at=(start+timedelta(seconds=a)).isoformat(),
                debit_customer_id=uid(base+10), debit_account_id=uid(base+11),
                credit_account_id=uid(base+12), device_id=uid(base+13),
                session_id=uid(base+14), amount_minor=100, currency="USD",
                status="settled", reversal_of=None))
        groups = [dict(tenant_id="synthetic-lab", dataset_id=dataset,
                       episode_id=uid(base+20), group_id=uid(base+21),
                       event_ids=[e["event_id"] for e in events],
                       entity_ids=[uid(base+j) for j in range(10, 15)])]
        m = dict(schema="fictional-episode-events/2.0",
                 generator_version="offline-episode-2.0.0",
                 scenario_version="po-198-2026-11-29",
                 data_class="fictional_synthetic_only", tenant_id="synthetic-lab",
                 source_sha=SHA, split=split, seed=i+1, dataset_id=dataset,
                 observation_window=dict(start=start.isoformat(),
                                         end_exclusive=end.isoformat()),
                 truth_join_not_before=end.isoformat(), currency_minor_units={"USD": 2})
        if mutate:
            mutate(split, m, events, groups)
        e_raw = b"".join(map(canonical, events))
        g_raw = b"".join(map(canonical, groups))
        files = {"events.jsonl": dict(sha256=digest(e_raw), rows=len(events)),
                 "groups.jsonl": dict(sha256=digest(g_raw), rows=len(groups)),
                 "truth.jsonl": dict(sha256="b"*64, rows=1),
                 "profiles.jsonl": dict(sha256="c"*64, rows=1)}
        m.update(files=files, dataset_digest=digest(canonical(
            dict(dataset_id=m["dataset_id"], files=files))))
        raw = canonical(m)
        data[split] = (raw, e_raw, g_raw)
        expected[split] = digest(raw)
    return data, expected


class FreezeTests(unittest.TestCase):
    def test_determinism_and_available_history(self):
        data, expected = fixtures()
        raw, sha = freeze(data, expected, SHA)
        self.assertEqual((raw, sha), freeze(data, expected, SHA))
        self.assertEqual(sha, digest(raw))
        obj = json.loads(raw)
        self.assertEqual(obj["feature_names"], list(FEATURES))
        rows = {r["event_id"]: r["values"] for r in obj["cohorts"][0]["rows"]}
        self.assertEqual(rows[uid(100)], [100, 0, 0, 0])
        self.assertEqual(rows[uid(102)], [100, 1, 1, 1])
        self.assertEqual(rows[uid(103)], [100, 1, 1, 1])
        self.assertEqual(rows[uid(101)], [100, 1, 1, 1])

    def test_manifest_digest_is_external(self):
        data, expected = fixtures()
        expected["test"] = "f"*64
        with self.assertRaisesRegex(ValueError, "unbound manifest"):
            freeze(data, expected, SHA)

    def test_rehashed_label_field_rejected(self):
        def mutate(split, m, events, groups):
            if split == "train":
                events[0]["scenario_id"] = "APP-01"
        with self.assertRaises(ValueError):
            freeze(*fixtures(mutate), SHA)

    def test_cross_cohort_entity_rejected(self):
        def mutate(split, m, events, groups):
            if split == "test":
                for e in events:
                    e["debit_account_id"] = uid(111)
                groups[0]["entity_ids"][1] = uid(111)
        with self.assertRaisesRegex(ValueError, "cross-cohort"):
            freeze(*fixtures(mutate), SHA)

    def test_shared_seed_rejected(self):
        def mutate(split, m, events, groups):
            if split == "test":
                m["seed"] = 1
        with self.assertRaisesRegex(ValueError, "seed/dataset"):
            freeze(*fixtures(mutate), SHA)

    def test_group_cannot_omit_entity(self):
        def mutate(split, m, events, groups):
            if split == "train":
                groups[0]["entity_ids"].pop()
        with self.assertRaisesRegex(ValueError, "group entities"):
            freeze(*fixtures(mutate), SHA)

    def test_directional_full_group_includes_dormant_identities(self):
        def data_with_extra(cross=False, omit=False):
            def mutate(split, m, events, groups):
                if omit and split == "train":
                    groups[0]["entity_ids"].pop()
                groups[0]["entity_ids"].append(uid(9999 if cross else
                    9000 + SPLITS.index(split)))
            data, hashes = fixtures(mutate)
            for split, (raw, e, g) in data.items():
                m = json.loads(raw)
                m["generator_version"] = "offline-flow-public-2.2.0"
                m["files"]["strata.jsonl"] = dict(sha256="e"*64, rows=1)
                m["dataset_digest"] = digest(canonical(dict(dataset_id=m["dataset_id"],
                                                             files=m["files"])))
                raw = canonical(m)
                data[split] = (raw,e,g)
                hashes[split] = digest(raw)
            return data, hashes
        raw, _ = freeze(*data_with_extra(), SHA)
        self.assertEqual(len(json.loads(raw)["cohorts"]), 3)
        with self.assertRaisesRegex(ValueError, "cross-cohort"):
            freeze(*data_with_extra(cross=True), SHA)
        with self.assertRaisesRegex(ValueError, "group entities"):
            freeze(*data_with_extra(omit=True), SHA)

    def test_mixed_payment_rejected_even_with_rebound_manifest(self):
        # Replay admits only distinct debit/credit accounts for public 2.3.
        # Construct a matching evaluator projection with valid digests and
        # retain the unused credit identity as a legitimate dormant member.
        def mixed_data(change=None):
            def mutate(split, m, events, groups):
                if change and split == "test":
                    change(events, groups)
            data, hashes = fixtures(mutate)
            for split, (raw, events, groups) in list(data.items()):
                m = json.loads(raw)
                m["generator_version"] = "offline-mixed-public-2.3.0"
                for name in ("strata.jsonl", "journeys.jsonl"):
                    m["files"][name] = dict(sha256="e"*64, rows=1)
                m["dataset_digest"] = digest(canonical(
                    dict(dataset_id=m["dataset_id"], files=m["files"])))
                raw = canonical(m)
                data[split] = (raw, events, groups)
                hashes[split] = digest(raw)
            p = project_public_manifests(
                {s: data[s][0] for s in SPLITS}, hashes, SHA)
            return ({s: (p[s], data[s][1], data[s][2]) for s in SPLITS},
                    {s: digest(p[s]) for s in SPLITS})

        raw, _ = freeze_projected(*mixed_data(), SHA, "d"*40)
        self.assertEqual(sum(len(c["rows"]) for c in json.loads(raw)["cohorts"]), 12)

        def self_payment(events, groups):
            events[0]["credit_account_id"] = events[0]["debit_account_id"]
        with self.assertRaisesRegex(ValueError, "same debit and credit"):
            freeze_projected(*mixed_data(self_payment), SHA, "d"*40)

        for name in ("event_id", "debit_customer_id", "debit_account_id",
                     "credit_account_id", "device_id", "session_id"):
            with self.subTest(non_v5=name):
                def invalid_identity(events, groups):
                    replacement = str(UUID(int=9999))
                    events[0][name] = replacement
                    if name == "event_id":
                        groups[0]["event_ids"][0] = replacement
                    else:
                        groups[0]["entity_ids"].append(replacement)
                with self.assertRaisesRegex(ValueError, "non-v5 payment identity"):
                    freeze_projected(*mixed_data(invalid_identity), SHA, "d"*40)

        for name in ("event_time", "available_at"):
            with self.subTest(noncanonical_time=name):
                def invalid_time(events, groups):
                    events[0][name] = events[0][name].replace("+00:00", "Z")
                with self.assertRaisesRegex(ValueError, "noncanonical payment timestamp"):
                    freeze_projected(*mixed_data(invalid_time), SHA, "d"*40)

    def test_unassigned_context_rejected(self):
        def mutate(split, m, events, groups):
            if split == "train":
                groups[0]["event_ids"].pop()
        with self.assertRaisesRegex(ValueError, "unassigned"):
            freeze(*fixtures(mutate), SHA)

    def test_premature_join_cutoff_rejected(self):
        def mutate(split, m, events, groups):
            if split == "test":
                m["truth_join_not_before"] = m["observation_window"]["start"]
        with self.assertRaisesRegex(ValueError, "cutoff"):
            freeze(*fixtures(mutate), SHA)

    def test_bad_file_digest_rejected(self):
        data, expected = fixtures()
        m, e, g = data["train"]
        data["train"] = (m, e.replace(b'100', b'101', 1), g)
        with self.assertRaisesRegex(ValueError, "unbound input"):
            freeze(data, expected, SHA)



class ProjectionTests(unittest.TestCase):
    def projected(self, data=None, expected=None):
        if data is None:
            data, expected = fixtures()
        projections = project_public_manifests(
            {s: parts[0] for s, parts in data.items()}, expected, SHA)
        return ({s: (projections[s], parts[1], parts[2]) for s, parts in data.items()},
                {s: digest(raw) for s, raw in projections.items()})

    def test_no_seed_or_protected_metadata_in_projection_or_freeze(self):
        inputs, expected = self.projected()
        raw, sha = freeze_projected(inputs, expected, SHA, "d"*40)
        self.assertEqual(digest(raw), sha)
        result = json.loads(raw)
        self.assertEqual(result["evaluator_source_sha"], "d"*40)
        for forbidden in (b'"seed"', b'"truth_sha256"', b'"truth.jsonl"',
                          b'"profiles.jsonl"', b'"strata.jsonl"', b'"dataset_digest"',
                          b'"sampling_design"', b'"scenario_id"'):
            self.assertNotIn(forbidden, raw)
            for parts in inputs.values():
                self.assertNotIn(forbidden, parts[0])
        for cohort in result["cohorts"]:
            self.assertEqual(cohort["projection_sha256"], expected[cohort["split"]])

    def test_full_manifest_not_accepted_even_if_rehashed(self):
        data, expected = fixtures()
        with self.assertRaises(ValueError):
            freeze_projected(data, expected, SHA, "d"*40)

    def test_rehashed_extra_metadata_rejected(self):
        for key, value in (("seed", 3), ("sampling_design", {"label": 1}),
                           ("truth_sha256", "b"*64)):
            with self.subTest(key=key):
                inputs, expected = self.projected()
                p, e, g = inputs["test"]
                obj = json.loads(p)
                obj[key] = value
                raw = canonical(obj)
                inputs["test"] = (raw, e, g)
                expected["test"] = digest(raw)
                with self.assertRaises(ValueError):
                    freeze_projected(inputs, expected, SHA, "d"*40)

    def test_projection_digest_and_evaluator_sha_are_required(self):
        inputs, expected = self.projected()
        with self.assertRaisesRegex(ValueError, "invalid digest"):
            freeze_projected(inputs, expected, SHA, "")
        raw, sha = freeze_projected(inputs, expected, SHA, "d"*40)
        self.assertNotEqual(sha, freeze_projected(inputs, expected, SHA, "e"*40)[1])
        expected["test"] = "f"*64
        with self.assertRaisesRegex(ValueError, "unbound projection"):
            freeze_projected(inputs, expected, SHA, "d"*40)

    def test_overlap_manifest_protected_strata_not_projected(self):
        data, expected = fixtures()
        for split, (raw, events, groups) in list(data.items()):
            obj = json.loads(raw)
            obj["generator_version"] = "offline-overlap-public-2.1.0"
            obj["sampling_design"] = {"public_fixture": True}
            obj["files"]["strata.jsonl"] = {"sha256": "e"*64, "rows": 1}
            obj["dataset_digest"] = digest(canonical(
                dict(dataset_id=obj["dataset_id"], files=obj["files"])))
            raw = canonical(obj)
            data[split] = (raw, events, groups)
            expected[split] = digest(raw)
        inputs, hashes = self.projected(data, expected)
        for parts in inputs.values():
            self.assertNotIn(b"strata", parts[0])
        result = json.loads(freeze_projected(inputs, hashes, SHA, "d"*40)[0])
        self.assertEqual(sum(len(c["rows"]) for c in result["cohorts"]), 12)


if __name__ == "__main__":
    unittest.main()
