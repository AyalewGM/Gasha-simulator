"""Public fictional payment fixtures: APP-01 overlap and ATO-01 device change.

Not a restricted benchmark. No network, production data or model fitting.
The separate episodes module preserves the original matched APP-01 null control.
"""
import argparse
import hashlib
import json
import random
import re
from datetime import timedelta
from pathlib import Path

from .episodes import BASE, COHORTS, SCHEMA, SCENARIOS, digest
from .generate import TENANT, encoded, identifier, write_rows

VERSION = "offline-overlap-public-2.1.0"
FAMILIES = ("APP-01", "ATO-01")
SCOPE = "public reproducibility fixture only; not fit or held-out benchmark"


def replay_projection(manifest):
    """Minimal events-only projection; runner must separately bind its digest.

    Redaction is not authentication or permission isolation. Public seeds
    and deterministic source can still reconstruct public fixture labels.
    """
    return dict(schema=manifest["schema"], generator_version=manifest["generator_version"],
                tenant_id=manifest["tenant_id"], dataset_id=manifest["dataset_id"],
                data_class=manifest["data_class"], scope=SCOPE,
                events=manifest["files"]["events.jsonl"],
                restricted_manifest_sha256=digest(manifest))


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
        customer, account = uid("customer"), uid("account")
        old_device, new_device = uid("device", "old"), uid("device", "new")
        old_session, new_session = uid("session", "old"), uid("session", "new")
        established, new = uid("credit", "old"), uid("credit", "new")
        normal, multiplier, channel = parameters[family, pair]
        fraud = label == "confirmed_fraud"
        matched = pair % 2 == 0
        # Half the pairs retain identical observable indicators. In the
        # remaining pairs the amount ranges overlap; neither class owns
        # any exclusive multiplier or channel.
        if not matched:
            weights = (1, 1, 2, 3, 4, 4, 4) if fraud else (4, 4, 4, 3, 2, 1, 1)
            multiplier = 4 if pair == 1 else rng.choices(range(2, 9), weights=weights, k=1)[0]
        # In ATO, both classes use an unfamiliar device/session. Both may
        # pay established or new beneficiaries; no device-change label proxy.
        target_credit = new if family == "APP-01" or pair % 3 == 0 else established
        target_device = new_device if family == "ATO-01" else old_device
        target_session = new_session if family == "ATO-01" else old_session
        t = start + timedelta(seconds=index * 20 * 86400 // len(slots))
        ids = []
        for j, (offset, credit, amount, device, session) in enumerate((
                (0, established, normal, old_device, old_session),
                (600, established, normal, old_device, old_session),
                (1800, target_credit, normal * multiplier, target_device, target_session))):
            occurred = t + timedelta(seconds=offset)
            available = occurred + timedelta(seconds=5)
            event = dict(tenant_id=TENANT, dataset_id=dataset,
                         event_id=uid("event", str(j)), event_type="payment",
                         event_time=occurred.isoformat(), available_at=available.isoformat(),
                         channel=channel, debit_customer_id=customer,
                         debit_account_id=account, credit_account_id=credit,
                         amount_minor=amount, currency="USD", status="settled",
                         reversal_of=None, device_id=device, session_id=session)
            events.append(event)
            ids.append(event["event_id"])
        matures = available + timedelta(hours=24)
        if matures >= end:
            raise AssertionError("episode maturity outside cohort")
        truth.append(dict(tenant_id=TENANT, dataset_id=dataset,
                          episode_id=episode, scenario_id=family, label=label,
                          label_basis="generator_ground_truth_only",
                          observed_at=available.isoformat(), matures_at=matures.isoformat(),
                          affected_event_ids=[ids[-1]], subject_entity_id=account))
        groups.append(dict(tenant_id=TENANT, dataset_id=dataset, episode_id=episode,
                           group_id=group, event_ids=ids,
                           entity_ids=sorted({customer, account, old_device, target_device,
                                              established, target_credit, old_session, target_session})))
        profiles.append(dict(tenant_id=TENANT, dataset_id=dataset, customer_id=customer,
                             account_id=account, device_id=old_device,
                             established_beneficiary_account_ids=[established]))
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
                                         public_fixture=True),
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
