"""Offline v2 APP-01 matched episode fixtures; no adapter or model fit."""
import argparse
import hashlib
import json
import random
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path

from .generate import TENANT, encoded, identifier, write_rows

VERSION = "offline-episode-2.0.0"
SCHEMA = "fictional-episode-events/2.0"
SCENARIOS = "po-198-2026-11-29"
BASE = datetime(2026, 1, 1, tzinfo=UTC)
COHORTS = (("train", 30), ("validation", 10), ("test", 10))


def digest(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def cohort(root, seed, split, pairs, start, source_sha):
    end = start + timedelta(days=30)
    config = dict(seed=seed, split=split, pairs=pairs, start=start.isoformat(),
                  source_sha=source_sha, generator_version=VERSION, schema=SCHEMA,
                  scenario_version=SCENARIOS, maturity_hours=24, window_days=30)
    dataset = digest(config)
    rng = random.Random(seed)
    # Both classes have the same paired raw indicator distribution.
    amounts = [(rng.randint(2000, 9000), rng.randint(4, 7)) for _ in range(pairs)]
    slots = [(i, label) for i in range(pairs)
             for label in ("confirmed_fraud", "confirmed_legitimate")]
    rng.shuffle(slots)
    events, truth, groups, profiles = [], [], [], []
    for index, (pair, label) in enumerate(slots):
        def uid(kind, suffix=""):
            return identifier(dataset, kind, f"{index}/{suffix}")

        episode, group = uid("episode"), uid("group")
        customer, account, device = uid("customer"), uid("account"), uid("device")
        established, new = uid("credit", "old"), uid("credit", "new")
        session = uid("session")
        normal, multiplier = amounts[pair]
        t = start + timedelta(seconds=index * 20 * 86400 // len(slots))
        ids = []
        for j, (offset, credit, amount) in enumerate((
                (0, established, normal), (600, established, normal),
                (1800, new, normal * multiplier))):
            occurred = t + timedelta(seconds=offset)
            available = occurred + timedelta(seconds=5)
            event = dict(tenant_id=TENANT, dataset_id=dataset,
                         event_id=uid("event", str(j)), event_type="payment",
                         event_time=occurred.isoformat(), available_at=available.isoformat(),
                         channel="mobile", debit_customer_id=customer,
                         debit_account_id=account, credit_account_id=credit,
                         amount_minor=amount, currency="USD", status="settled",
                         reversal_of=None, device_id=device, session_id=session)
            events.append(event)
            ids.append(event["event_id"])
        matures = available + timedelta(hours=24)
        if matures >= end:
            raise AssertionError("episode maturity outside cohort")
        truth.append(dict(tenant_id=TENANT, dataset_id=dataset,
                          episode_id=episode, scenario_id="APP-01", label=label,
                          label_basis="generator_ground_truth_only",
                          observed_at=available.isoformat(), matures_at=matures.isoformat(),
                          affected_event_ids=[ids[-1]], subject_entity_id=account))
        groups.append(dict(tenant_id=TENANT, dataset_id=dataset, episode_id=episode,
                           group_id=group, event_ids=ids,
                           entity_ids=[customer, account, device, established, new, session]))
        profiles.append(dict(tenant_id=TENANT, dataset_id=dataset, customer_id=customer,
                             account_id=account, device_id=device,
                             established_beneficiary_account_ids=[established]))
    root.mkdir()
    files = {name: write_rows(root / name, rows) for name, rows in (
        ("events.jsonl", events), ("truth.jsonl", truth),
        ("groups.jsonl", groups), ("profiles.jsonl", profiles))}
    manifest = dict(**config, dataset_id=dataset, tenant_id=TENANT,
                    data_class="fictional_synthetic_only",
                    observation_window=dict(start=start.isoformat(), end_exclusive=end.isoformat()),
                    feature_cutoff="per-event available_at; freeze feature artifact before truth",
                    truth_join_not_before=end.isoformat(),
                    label_maturity_policy="episode completion availability + 24h",
                    currency_minor_units={"USD": 2},
                    sampling_design=dict(family="APP-01", paired_classes=True,
                                         normal_amount_minor_range=[2000, 9000],
                                         target_amount_multiplier_range=[4, 7],
                                         history_offsets_seconds=[0, 600, 1800],
                                         class_counts=dict(confirmed_fraud=pairs,
                                                           confirmed_legitimate=pairs)),
                    files=files, dataset_digest=digest(dict(dataset_id=dataset, files=files)),
                    scope="offline matched-indicator plumbing only; no fit or adapter")
    with (root / "manifest.json").open("xb") as f:
        f.write(encoded(manifest))
    return manifest


def generate_suite(output, seeds, source_sha):
    """New output only; SHA is caller provenance, not trusted attestation."""
    seeds = tuple(seeds)
    if (len(seeds) != 3 or len(set(seeds)) != 3
            or any(type(s) is not int or not 0 <= s < 2**63 for s in seeds)):
        raise ValueError("three distinct nonnegative 63-bit seeds required")
    if not isinstance(source_sha, str) or not re.fullmatch("[0-9a-f]{40}", source_sha):
        raise ValueError("full source SHA required")
    root = Path(output)
    root.mkdir(parents=False, exist_ok=False)
    summaries = {}
    for i, ((split, pairs), seed) in enumerate(zip(COHORTS, seeds)):
        manifest = cohort(root / split, seed, split, pairs,
                          BASE + timedelta(days=i * 30), source_sha)
        summaries[split] = dict(dataset_id=manifest["dataset_id"],
                                dataset_digest=manifest["dataset_digest"],
                                manifest_sha256=digest(manifest),
                                event_count=manifest["files"]["events.jsonl"]["rows"],
                                class_counts=manifest["sampling_design"]["class_counts"])
    suite = dict(generator_version=VERSION, schema=SCHEMA, scenario_version=SCENARIOS,
                 source_sha=source_sha, cohorts=summaries,
                 scope="APP-01 only; partial offline fixture")
    with (root / "suite.json").open("xb") as f:
        f.write(encoded(suite))
    return suite


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs=3, required=True)
    p.add_argument("--source-sha", required=True)
    a = p.parse_args()
    try:
        print(json.dumps(generate_suite(a.output, a.seeds, a.source_sha), sort_keys=True))
    except (ValueError, OSError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
