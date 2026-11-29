"""Joint public fictional fixture: seven scenario families, 10k payments.

Separate journey observations are source-only, not a backend ingestion adapter.
Public deterministic controls only; no model fit or restricted benchmark.
"""
import argparse
import json
import random
import re
import tempfile
from datetime import timedelta
from pathlib import Path

from . import flows, overlap
from .episodes import BASE, COHORTS, SCHEMA, SCENARIOS, digest
from .generate import TENANT, encoded, identifier, write_rows

VERSION = "offline-mixed-public-2.3.0"
JOURNEY_SCHEMA = "fictional-journey-events/1.0"
FAMILIES = overlap.FAMILIES + ("ATO-02",) + flows.FAMILIES
PAYMENT_COUNTS = {"train": 6000, "validation": 2000, "test": 2000}
SCOPE = overlap.SCOPE
FILES = ("events.jsonl", "truth.jsonl", "groups.jsonl", "profiles.jsonl",
         "strata.jsonl", "journeys.jsonl")


def _read(path, dataset):
    # Internal, freshly generated public components only. Not an external
    # input loader or authorization check.
    with path.open("rb") as f:
        return [dict(json.loads(line), dataset_id=dataset) for line in f]


def _payment(dataset, event_id, t, channel, customer, account, credit, amount,
             device, session, lag=5):
    return dict(tenant_id=TENANT, dataset_id=dataset, event_id=event_id,
                event_type="payment", event_time=t.isoformat(),
                available_at=(t + timedelta(seconds=lag)).isoformat(),
                channel=channel, debit_customer_id=customer, debit_account_id=account,
                credit_account_id=credit, amount_minor=amount, currency="USD",
                status="settled", reversal_of=None, device_id=device, session_id=session)


def _recovery(dataset, seed, start, pairs, out):
    rng = random.Random(seed ^ 0x3321)
    labels = random.Random(seed ^ 0x7123)
    params = [(rng.randint(2000, 9000), rng.choice(("mobile", "internet")),
               rng.choice(("credential_changed", "profile_changed"))) for _ in range(pairs)]
    slots = [(pair, label) for pair in range(pairs)
             for label in ("confirmed_fraud", "confirmed_legitimate")]
    labels.shuffle(slots)
    for i, (pair, label) in enumerate(slots):
        def uid(kind, suffix=""):
            return identifier(dataset, "recovery/" + kind, f"{i}/{suffix}")
        customer, account, beneficiary = uid("customer"), uid("account"), uid("credit")
        old_device, new_device = uid("device", "old"), uid("device", "new")
        old_session, new_session = uid("session", "old"), uid("session", "new")
        episode, group = uid("episode"), uid("group")
        amount, channel, subtype = params[pair]
        matched = pair % 2 == 0
        # Authorized recovery and fictional takeover share the same observable
        # journey; all targets use a previously observed recurring beneficiary.
        # Nonmatched amounts overlap; no recovery type is label-exclusive.
        weights = (1, 3, 3) if label == "confirmed_fraud" else (3, 3, 1)
        factor = 1 if matched or pair == 1 else rng.choices((1, 2, 3), weights=weights)[0]
        t = start + timedelta(days=2, seconds=i * 18 * 86400 // len(slots))
        payments = [_payment(dataset, uid("event", str(j)), t + timedelta(seconds=offset),
                             channel, customer, account, beneficiary, value, device, session)
                    for j, (offset, value, device, session) in enumerate((
                        (0, amount, old_device, old_session),
                        (600, amount, old_device, old_session),
                        (1800, amount * factor, new_device, new_session)))]
        out["events.jsonl"].extend(payments)
        for j, (offset, kind, sub, device, session) in enumerate((
                (900, "account_security", subtype, old_device, old_session),
                (1200, "device_session", "session_started", new_device, new_session))):
            occurred = t + timedelta(seconds=offset)
            out["journeys.jsonl"].append(dict(
                schema_version=JOURNEY_SCHEMA, tenant_id=TENANT, dataset_id=dataset,
                event_id=uid("journey", str(j)), kind=kind, subtype=sub,
                occurred_at=occurred.isoformat(),
                received_at=(occurred + timedelta(seconds=15)).isoformat(),
                customer_id=customer, account_id=account, device_id=device, session_id=session))
        target = payments[-1]
        observed = t + timedelta(seconds=1805)
        out["truth.jsonl"].append(dict(tenant_id=TENANT, dataset_id=dataset,
            episode_id=episode, scenario_id="ATO-02", label=label,
            label_basis="generator_ground_truth_only", observed_at=target["available_at"],
            matures_at=(observed + timedelta(hours=24)).isoformat(),
            affected_event_ids=[target["event_id"]], subject_entity_id=account))
        out["groups.jsonl"].append(dict(tenant_id=TENANT, dataset_id=dataset,
            episode_id=episode, group_id=group, event_ids=[e["event_id"] for e in payments],
            entity_ids=sorted({customer, account, beneficiary, old_device, new_device,
                               old_session, new_session})))
        out["profiles.jsonl"].append(dict(tenant_id=TENANT, dataset_id=dataset,
            customer_id=customer, account_id=account, device_id=old_device,
            established_beneficiary_account_ids=[beneficiary]))
        out["strata.jsonl"].append(dict(tenant_id=TENANT, dataset_id=dataset,
            episode_id=episode, stratum="exact_indicator_match" if matched else "overlap",
            pair_id=identifier(dataset, "recovery/private-pair", pair)))


def _background(dataset, seed, start, count, out):
    """Routine fictional behavior, deliberately without target labels."""
    rng = random.Random(seed ^ 0x4352)
    # Persistent recurring counterparties, two channels per account in most
    # histories, 30-day observations; no shared IDs with scenario groups.
    group_count = max(1, count // 15)
    for i in range(group_count):
        def uid(kind, suffix=""):
            return identifier(dataset, "background/" + kind, f"{i}/{suffix}")
        customer, account, device, session = (uid(k) for k in
                                               ("customer", "account", "device", "session"))
        credits = [uid("credit", str(j)) for j in range(3)]
        typical = rng.randint(1000, 100000)
        preferred = rng.choice(("mobile", "internet", "branch"))
        n = count // group_count + (i < count % group_count)
        payments = []
        for j in range(n):
            t = start + timedelta(seconds=j * 28 * 86400 // n + rng.randrange(0, 1800))
            channel = preferred if rng.randrange(4) else rng.choice(("mobile", "internet", "branch"))
            payments.append(_payment(dataset, uid("event", str(j)), t, channel,
                customer, account, credits[j % 3], max(1, typical * rng.randint(60, 160) // 100),
                device, session, lag=rng.randint(1, 60)))
        out["events.jsonl"].extend(payments)
        out["groups.jsonl"].append(dict(tenant_id=TENANT, dataset_id=dataset,
            episode_id=uid("episode"), group_id=uid("group"),
            event_ids=[e["event_id"] for e in payments],
            entity_ids=sorted({customer, account, device, session, *credits})))
        out["profiles.jsonl"].append(dict(tenant_id=TENANT, dataset_id=dataset,
            customer_id=customer, account_id=account, device_id=device,
            established_beneficiary_account_ids=credits))


def cohort(root, seed, split, pairs, start, source_sha):
    end = start + timedelta(days=30)
    config = dict(seed=seed, split=split, pairs_per_family=pairs,
                  start=start.isoformat(), source_sha=source_sha,
                  generator_version=VERSION, schema=SCHEMA, scenario_version=SCENARIOS,
                  maturity_hours=24, window_days=30, payment_count=PAYMENT_COUNTS[split],
                  journey_schema=JOURNEY_SCHEMA,
                  component_versions=[overlap.VERSION, flows.VERSION])
    dataset = digest(config)
    out = {name: [] for name in FILES}
    # Reuse the already tested public component builders, not their suite
    # manifests or partition identities. Rebind source rows into one new
    # dataset regime while retaining unique version-namespaced UUIDs.
    with tempfile.TemporaryDirectory() as temporary:
        for module in (overlap, flows):
            component = Path(temporary) / module.VERSION
            module.cohort(component, seed, split, pairs, start, source_sha)
            for name in FILES[:-1]:
                out[name].extend(_read(component / name, dataset))
    _recovery(dataset, seed, start, pairs, out)
    background = PAYMENT_COUNTS[split] - len(out["events.jsonl"])
    if background < 0:
        raise AssertionError("scenario rows exceed fixed payment budget")
    _background(dataset, seed, start, background, out)
    out["events.jsonl"].sort(key=lambda e: (e["event_time"], e["event_id"]))
    out["journeys.jsonl"].sort(key=lambda e: (e["occurred_at"], e["event_id"]))
    root.mkdir(mode=0o700)
    files = {name: write_rows(root / name, rows) for name, rows in out.items()}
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
                                                        confirmed_legitimate=pairs) for f in FAMILIES},
                        background_payments=background, public_fixture=True,
                        target_subject_role_by_family={f: ("credit" if f in ("MM-02", "APP-02")
                                                         else "debit") for f in FAMILIES}),
                    files=files, dataset_digest=digest(dict(dataset_id=dataset, files=files)),
                    scope=SCOPE)
    # The projection remains payment-only. A separate, future journey
    # projection/adapter needs an explicit contract; never send it implicitly.
    projection = overlap.replay_projection(manifest)
    with (root / "replay-projection.json").open("xb") as f:
        f.write(encoded(projection))
    with (root / "manifest.json").open("xb") as f:
        f.write(encoded(manifest))
    return dict(dataset_id=dataset, dataset_digest=manifest["dataset_digest"],
                manifest_sha256=digest(manifest), projection_sha256=digest(projection),
                event_count=files["events.jsonl"]["rows"],
                journey_count=files["journeys.jsonl"]["rows"],
                truth_count=files["truth.jsonl"]["rows"], background_count=background)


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
    suite = dict(schema=SCHEMA, journey_schema=JOURNEY_SCHEMA, generator_version=VERSION,
                 scenario_version=SCENARIOS, source_sha=source_sha, scope=SCOPE, cohorts=cohorts)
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
        suite = generate_suite(a.output, a.seeds, a.source_sha)
        print(json.dumps(dict(scope=SCOPE, **{key: sum(c[key] for c in suite["cohorts"].values())
            for key in ("event_count", "journey_count", "truth_count", "background_count")}),
            sort_keys=True))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
