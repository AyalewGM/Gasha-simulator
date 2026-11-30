import hashlib
import json
import os
import tempfile
import unittest
from collections import Counter
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

from gasha_simulator import population
from gasha_simulator.population import PopulationConfig, generate_population


SOURCE = os.environ.get("FIXTURE_SOURCE_SHA", "1" * 40)


def rows(path):
    with path.open("rb") as stream:
        for line in stream:
            yield json.loads(line)


class PopulationTests(unittest.TestCase):
    def test_small_reproducibility_and_distinct_seed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = PopulationConfig(7, 20, 200, 90)
            a = generate_population(root / "a", config, SOURCE)
            b = generate_population(root / "b", config, SOURCE)
            c = generate_population(root / "c", PopulationConfig(8, 20, 200, 90), SOURCE)
            self.assertEqual(a, b)
            self.assertNotEqual(a["dataset_id"], c["dataset_id"])
            for name in (*a["files"], "manifest.json"):
                self.assertEqual((root / "a" / name).read_bytes(),
                                 (root / "b" / name).read_bytes())
            for name, fields in (("events.jsonl", ("event_id", "debit_account_id",
                        "credit_account_id", "device_id", "session_id")),
                    ("profiles.jsonl", ("customer_id", "account_id", "device_id"))):
                def ids(folder):
                    return {row[k] for row in rows(root / folder / name)
                            for k in fields if row[k] is not None}
                self.assertFalse(ids("a") & ids("c"))

    def test_full_shared_population_90_day_100k(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "population"
            config = PopulationConfig()
            manifest = generate_population(root, config, SOURCE)
            profiles = {p["account_id"]: p for p in rows(root / "profiles.jsonl")}
            self.assertEqual(len(profiles), 10_000)
            self.assertEqual(len({p["customer_id"] for p in profiles.values()}), 10_000)
            self.assertEqual(len({p["device_id"] for p in profiles.values()}), 10_000)
            for p in profiles.values():
                beneficiaries = set(p["established_beneficiary_account_ids"])
                self.assertEqual(len(beneficiaries), 3)
                self.assertNotIn(p["account_id"], beneficiaries)
                self.assertTrue(beneficiaries <= profiles.keys())
            days, ids, channels, prior = set(), set(), set(), None
            debits, credits = Counter(), Counter()
            start = datetime.fromisoformat(manifest["observation_window"]["start"])
            end = datetime.fromisoformat(manifest["observation_window"]["end_exclusive"])
            for e in rows(root / "events.jsonl"):
                self.assertNotIn(e["event_id"], ids)
                ids.add(e["event_id"])
                self.assertEqual(e["dataset_id"], manifest["dataset_id"])
                self.assertEqual(e["tenant_id"], manifest["tenant_id"])
                p = profiles[e["debit_account_id"]]
                self.assertEqual(e["debit_customer_id"], p["customer_id"])
                self.assertIn(e["credit_account_id"], p["established_beneficiary_account_ids"])
                self.assertGreater(e["amount_minor"], 0)
                self.assertEqual(e["status"], "settled")
                self.assertIsNone(e["reversal_of"])
                t = datetime.fromisoformat(e["event_time"])
                available = datetime.fromisoformat(e["available_at"])
                self.assertTrue(start <= t < available < end)
                if prior is not None:
                    self.assertLess(prior, t)
                prior = t
                days.add((t - start).days)
                channels.add(e["channel"])
                debits[e["debit_account_id"]] += 1
                credits[e["credit_account_id"]] += 1
                if e["channel"] == "branch":
                    self.assertIsNone(e["device_id"])
                    self.assertIsNone(e["session_id"])
                else:
                    self.assertEqual(e["device_id"], p["device_id"])
                    self.assertIsNotNone(e["session_id"])
                self.assertFalse({"scenario_id", "label", "episode_id", "typical_amount_minor",
                                  "preferred_channel"} & e.keys())
            self.assertEqual(len(ids), 100_000)
            self.assertEqual(days, set(range(90)))
            self.assertEqual(channels, {"mobile", "internet", "branch"})
            self.assertEqual(set(debits), set(profiles))
            self.assertEqual(set(debits.values()), {10})
            self.assertGreater(len(credits), 0)
            self.assertTrue(set(credits) <= profiles.keys())
            self.assertEqual((root / "truth.jsonl").read_bytes(), b"")
            self.assertFalse((root / "replay-projection.json").exists())
            self.assertFalse((root / "suite.json").exists())
            for name, meta in manifest["files"].items():
                self.assertEqual(hashlib.sha256((root / name).read_bytes()).hexdigest(), meta["sha256"])
                self.assertEqual(sum(1 for _ in rows(root / name)), meta["rows"])
            print("PUBLIC POPULATION:", json.dumps(dict(
                customers=len(profiles), events=len(ids), active_days=len(days),
                distinct_credit_accounts=len(credits), dataset_sha256=manifest["dataset_digest"],
                manifest_sha256=population.digest(manifest), source_sha=SOURCE,
                declared_targets=0), sort_keys=True))

    def test_bounds_and_incomplete_publication(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for args in ((True, 4, 10, 1), (1, 3, 10, 1), (1, 5, 4, 1),
                         (1, 4, 100001, 90), (1, 4, 10, 91), (1, 4, 4, 90)):
                with self.assertRaises(ValueError):
                    PopulationConfig(*args)
            config = PopulationConfig(1, 4, 10, 1)
            with self.assertRaises(ValueError):
                generate_population(root / "invalid", config, "invalid")
            self.assertFalse((root / "invalid").exists())
            existing = root / "existing"
            existing.mkdir()
            with self.assertRaises(FileExistsError):
                generate_population(existing, config, SOURCE)
            failed = root / "failed"
            with patch.object(population, "_verify_and_sync", side_effect=OSError("injected")):
                with self.assertRaises(OSError):
                    generate_population(failed, config, SOURCE)
            self.assertFalse((failed / "manifest.json").exists())


    def test_manifest_sync_failures_do_not_report_success(self):
        # Simulate a failure at each of the three directory sync boundaries.
        # At the last boundary the final link already exists; the producer
        # must report failure and retract its own link where cleanup works.
        with tempfile.TemporaryDirectory() as directory:
            parent = Path(directory)
            config = PopulationConfig(1, 4, 10, 1)
            real_sync = population._sync_dir
            for fail_at in (1, 2, 3):
                with self.subTest(fail_at=fail_at):
                    root = parent / str(fail_at)
                    seen = []

                    def fail_once(path):
                        seen.append((path, (root / "manifest.json").exists()))
                        if len(seen) == fail_at:
                            raise OSError("injected directory sync failure")
                        real_sync(path)

                    with patch.object(population, "_sync_dir", side_effect=fail_once):
                        with self.assertRaisesRegex(OSError, "injected directory sync"):
                            generate_population(root, config, SOURCE)
                    self.assertEqual(seen[fail_at - 1][1], fail_at == 3)
                    self.assertFalse((root / "manifest.json").exists())
                    self.assertFalse((root / ".manifest.pending").exists())

    def test_manifest_no_replace_preserves_existing_final(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            final = root / "manifest.json"
            final.write_bytes(b"existing")
            with self.assertRaises(FileExistsError):
                population._publish(root, {"test": "new"})
            self.assertEqual(final.read_bytes(), b"existing")
            self.assertFalse((root / ".manifest.pending").exists())

if __name__ == "__main__":
    unittest.main()
