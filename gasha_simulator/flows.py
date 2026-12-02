"""Public fictional directional payment and shared-beneficiary fixtures.

Matched topology controls only; no restricted benchmark, network or fitting.
Existing APP/ATO fixtures remain unchanged. All amounts are fictional.
"""
import argparse
import json
import random
import re
from datetime import timedelta
from pathlib import Path

from .episodes import BASE, COHORTS, SCHEMA, SCENARIOS, digest
from .generate import TENANT, encoded, identifier, write_rows

VERSION = "offline-flow-public-2.2.0"
FAMILIES = ("MM-01", "MM-02", "MM-03", "APP-02")
SCOPE = "public reproducibility fixture only; not fit or held-out benchmark"


from .overlap import replay_projection


def cohort(root, seed, split, pairs, start, source_sha):
    end = start + timedelta(days=30)
    config = dict(seed=seed, split=split, pairs_per_family=pairs,
                  start=start.isoformat(), source_sha=source_sha,
                  generator_version=VERSION, schema=SCHEMA,
                  scenario_version=SCENARIOS, maturity_hours=24, window_days=30)
    dataset = digest(config)
    rng = random.Random(seed)
    # Separate deterministic streams for public plumbing only. No secret
    # benchmark seeds or labels should be available to feature consumers.
    labels_rng = random.Random(seed ^ 0x4721AB)
    slots = [(family, pair, label) for family in FAMILIES for pair in range(pairs)
             for label in ("confirmed_fraud", "confirmed_legitimate")]
    labels_rng.shuffle(slots)
    parameters = {(family, pair): (rng.randint(2000, 9000), rng.randint(2, 6),
                                    rng.choice(("mobile", "internet")))
                  for family in FAMILIES for pair in range(pairs)}
    events, truth, groups, profiles, strata = [], [], [], [], []
    for index, (family, pair, label) in enumerate(slots):
        def uid(kind, suffix=""):
            return identifier(dataset, kind, f"{index}/{suffix}")

        episode, group = uid("episode"), uid("group")
        normal, multiplier, channel = parameters[family, pair]
        fraud = label == "confirmed_fraud"
        matched = pair % 2 == 0
        if not matched:
            weights = (1, 1, 2, 3, 4, 4, 4) if fraud else (4, 4, 4, 3, 2, 1, 1)
            multiplier = 4 if pair == 1 else rng.choices(range(2, 9), weights=weights, k=1)[0]

        # Each episode has a persistent hub and four fictional counterparties.
        # Topology and channel are shared by both classes, including all
        # matched negatives. Nothing in the scoring row declares intent.
        parties = ("hub", "a", "b", "c", "d")
        accounts = {p: uid("account", p) for p in parties}
        customers = {p: uid("customer", p) for p in parties}
        devices = {p: uid("device", p) for p in parties}
        sessions = {p: uid("session", p) for p in parties}
        if family == "MM-01":
            # Two receipts then ordinary or suspicious outgoing payments.
            legs = (("a", "hub", 8), ("b", "hub", 8),
                    ("hub", "c", 2), ("hub", "d", 2), ("hub", "c", multiplier))
        elif family == "MM-03":
            # One receipt then multiple distinct outgoing counterparties.
            legs = (("a", "hub", 18), ("hub", "a", 2),
                    ("hub", "b", 2), ("hub", "c", 2), ("hub", "d", multiplier))
        elif family == "MM-02":
            # Repeated and new payers into a collection account.
            legs = (("a", "hub", 1), ("a", "hub", 1),
                    ("b", "hub", 1), ("c", "hub", 1), ("d", "hub", multiplier))
        else:
            # Shared beneficiary, including a prior unrelated payment by a.
            legs = (("a", "b", 1), ("a", "hub", 1),
                    ("b", "hub", 1), ("c", "hub", 1), ("d", "hub", multiplier))

        t = start + timedelta(seconds=index * 20 * 86400 // len(slots))
        ids = []
        for j, (debit, credit, factor) in enumerate(legs):
            occurred = t + timedelta(seconds=j * 300)
            available = occurred + timedelta(seconds=5)
            event = dict(tenant_id=TENANT, dataset_id=dataset,
                         event_id=uid("event", str(j)), event_type="payment",
                         event_time=occurred.isoformat(), available_at=available.isoformat(),
                         channel=channel, debit_customer_id=customers[debit],
                         debit_account_id=accounts[debit], credit_account_id=accounts[credit],
                         amount_minor=normal * factor, currency="USD", status="settled",
                         reversal_of=None, device_id=devices[debit], session_id=sessions[debit])
            events.append(event)
            ids.append(event["event_id"])
        matures = available + timedelta(hours=24)
        if matures >= end:
            raise AssertionError("episode maturity outside cohort")
        truth.append(dict(tenant_id=TENANT, dataset_id=dataset,
                          episode_id=episode, scenario_id=family, label=label,
                          label_basis="generator_ground_truth_only",
                          observed_at=available.isoformat(), matures_at=matures.isoformat(),
                          affected_event_ids=[ids[-1]], subject_entity_id=accounts["hub"]))
        groups.append(dict(tenant_id=TENANT, dataset_id=dataset, episode_id=episode,
                           group_id=group, event_ids=ids,
                           entity_ids=sorted(set(accounts.values()) | set(customers.values())
                                             | set(devices.values()) | set(sessions.values()))))
        for party in parties:
            profiles.append(dict(tenant_id=TENANT, dataset_id=dataset,
                                 customer_id=customers[party], account_id=accounts[party],
                                 device_id=devices[party],
                                 established_beneficiary_account_ids=sorted({
                                     accounts[c] for d, c, _ in legs[:2] if d == party})))
        strata.append(dict(tenant_id=TENANT, dataset_id=dataset, episode_id=episode,
                           stratum="exact_indicator_match" if matched else "overlap",
                           pair_id=identifier(dataset, "private-pair", f"{family}/{pair}")))
    root.mkdir(mode=0o700)
    files = {name: write_rows(root / name, rows) for name, rows in (
        ("events.jsonl", events), ("truth.jsonl", truth),
        ("groups.jsonl", groups), ("profiles.jsonl", profiles),
        ("strata.jsonl", strata))}
    manifest = dict(**config, dataset_id=dataset, tenant_id=TENANT,
                    data_class="fictional_synthetic_only",
                    observation_window=dict(start=start.isoformat(), end_exclusive=end.isoformat()),
                    feature_cutoff="per-event available_at; freeze feature artifact before truth",
                    truth_join_not_before=end.isoformat(),
                    label_maturity_policy="episode completion availability + 24h",
                    currency_minor_units={"USD": 2},
                    sampling_design=dict(families=list(FAMILIES), paired_classes=True,
                                         matched_pairs_per_family=(pairs + 1) // 2,
                                         class_counts_by_family={f: dict(confirmed_fraud=pairs,
                                                                        confirmed_legitimate=pairs)
                                                                 for f in FAMILIES},
                                         public_fixture=True, events_per_episode=5,
                                         target_subject_role_by_family={
                                             "MM-01": "debit", "MM-03": "debit",
                                             "MM-02": "credit", "APP-02": "credit"}),
                    files=files, dataset_digest=digest(dict(dataset_id=dataset, files=files)),
                    scope=SCOPE)
    with (root / "manifest.json").open("xb") as f:
        f.write(encoded(manifest))
    projection = replay_projection(manifest)
    with (root / "replay-projection.json").open("xb") as f:
        f.write(encoded(projection))
    return dict(dataset_id=dataset, dataset_digest=manifest["dataset_digest"],
                manifest_sha256=digest(manifest), projection_sha256=digest(projection),
                event_count=len(events), truth_count=len(truth))


def generate_suite(output, seeds, source_sha):
    seeds = tuple(seeds)
    if (len(seeds) != 3 or len(set(seeds)) != 3
            or any(type(s) is not int or not 0 <= s < 2**63 for s in seeds)):
        raise ValueError("three distinct nonnegative 63-bit public fixture seeds required")
    if not isinstance(source_sha, str) or not re.fullmatch("[0-9a-f]{40}", source_sha):
        raise ValueError("full source SHA required")
    root = Path(output)
    root.mkdir(mode=0o700, parents=False, exist_ok=False)
    cohorts = {split: cohort(root / split, seed, split, pairs,
                             BASE + timedelta(days=i * 30), source_sha)
               for i, ((split, pairs), seed) in enumerate(zip(COHORTS, seeds))}
    suite = dict(schema=SCHEMA, generator_version=VERSION, scenario_version=SCENARIOS,
                 source_sha=source_sha, scope=SCOPE, cohorts=cohorts)
    with (root / "suite.json").open("xb") as f:
        f.write(encoded(suite))
    return suite


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs=3, required=True)
    parser.add_argument("--source-sha", required=True)
    a = parser.parse_args()
    try:
        # Do not emit seeds or individual record/label contents to CI logs.
        suite = generate_suite(a.output, a.seeds, a.source_sha)
        print(json.dumps(dict(scope=SCOPE, event_count=sum(
            c["event_count"] for c in suite["cohorts"].values())), sort_keys=True))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
