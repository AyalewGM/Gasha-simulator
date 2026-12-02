import hashlib
import json
import tempfile
import unittest
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from uuid import UUID

from gasha_simulator.generate import Config, generate


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


class GeneratorTests(unittest.TestCase):
    def test_10k_reproducibility_and_reconciliation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a, b = root / "a", root / "b"
            config = Config()
            manifest = generate(config, a)
            self.assertEqual(manifest, generate(config, b))
            for name, meta in manifest["files"].items():
                data = (a / name).read_bytes()
                self.assertEqual(data, (b / name).read_bytes())
                self.assertEqual(hashlib.sha256(data).hexdigest(), meta["sha256"])
                self.assertEqual(len(data.splitlines()), meta["rows"])
            self.assertEqual((a / "manifest.json").read_bytes(),
                             (b / "manifest.json").read_bytes())
            events = rows(a / "events.jsonl")
            truth = rows(a / "truth.jsonl")
            profiles = {p["customer_id"]: p for p in rows(a / "profiles.jsonl")}
            ids = [e["payload"]["event_id"] for e in events]
            self.assertEqual(len(ids), 10000)
            self.assertEqual(len(set(ids)), 10000)
            self.assertEqual(ids, [t["event_id"] for t in truth])
            self.assertEqual({t["label"] for t in truth}, {"legitimate"})
            times = []
            customer_ids = []
            for e in events:
                p = e["payload"]
                self.assertEqual(str(UUID(p["event_id"])), p["event_id"])
                self.assertEqual(e["tenant_id"], "synthetic-lab")
                self.assertEqual(e["schema_version"], "1.0")
                self.assertEqual(e["correlation_id"], p["correlation_id"])
                self.assertEqual(p["operating_mode"], "shadow")
                self.assertTrue(Decimal(p["amount"]) > 0)
                self.assertEqual(e["received_at"], p["occurred_at"])
                self.assertNotIn("label", p)
                self.assertNotIn("intelligence", p)
                self.assertNotIn("evidence_reason_codes", p)
                self.assertNotIn("scenario_id", p)
                self.assertNotIn("label", e)
                customer_ids.append(p["sender_customer_id"])
                profile = profiles[p["sender_customer_id"]]
                self.assertEqual(profile["account_id"], p["sender_account_id"])
                self.assertIn(p["beneficiary_id"], profile["beneficiary_ids"])
                if p["channel"] != "branch":
                    self.assertEqual(profile["device_id"], p["device_id"])
                else:
                    self.assertNotIn("device_id", p)
                times.append(datetime.fromisoformat(p["occurred_at"]))
            self.assertEqual(times, sorted(times))
            self.assertLess(len(set(customer_ids)), len(customer_ids))
            self.assertEqual(len({e["payload"]["channel"] for e in events}), 3)

    def test_seed_isolation_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a, b = root / "a", root / "b"
            ma = generate(Config(seed=1, customers=3, events=9), a)
            mb = generate(Config(seed=2, customers=3, events=9), b)
            self.assertNotEqual(ma["dataset_id"], mb["dataset_id"])
            self.assertTrue({e["payload"]["event_id"] for e in rows(a / "events.jsonl")}
                            .isdisjoint(e["payload"]["event_id"] for e in rows(b / "events.jsonl")))
            with self.assertRaises(FileExistsError):
                generate(Config(), a)
            self.assertEqual(ma, json.loads((a / "manifest.json").read_text()))

    def test_reject_invalid_or_unbounded_config(self):
        for kwargs in ({"seed": -1}, {"customers": 0}, {"events": 0},
                       {"events": 10001}, {"days": 0}, {"days": 366}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                Config(**kwargs)


if __name__ == "__main__":
    unittest.main()
