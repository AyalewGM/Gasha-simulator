"""Author-side boundary tests; constructed fictional rows, not generator evidence."""
import json
import unittest
from datetime import UTC, datetime, timedelta
from uuid import UUID

from offline_eval.freeze_v2 import FEATURES, SPLITS, canonical, digest, freeze

SHA = "a" * 40


def uid(n):
    return str(UUID(int=n))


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


if __name__ == "__main__":
    unittest.main()
