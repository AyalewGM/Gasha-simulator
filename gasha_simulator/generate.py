"""Deterministic, offline reference-json fixtures; not a bank calibration."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

VERSION = "offline-fixture-1"
BASE_TIME = datetime(2026, 1, 1, tzinfo=UTC)
CHANNELS = ("mobile", "internet", "branch")
TENANT = "synthetic-lab"
SOURCE = "synthetic-core-banking"


@dataclass(frozen=True)
class Config:
    seed: int = 42
    customers: int = 1000
    events: int = 10000
    days: int = 90

    def __post_init__(self):
        if not 0 <= self.seed < 2**63:
            raise ValueError("seed must be in [0, 2**63)")
        if not 1 <= self.customers <= 10000:
            raise ValueError("customers must be 1..10000")
        if not 1 <= self.events <= 10000:
            raise ValueError("events must be 1..10000 in this bounded MVP")
        if not 1 <= self.days <= 365:
            raise ValueError("days must be 1..365")


def encoded(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"),
                       ensure_ascii=True) + "\n").encode("ascii")


def dataset_id(config):
    return hashlib.sha256(encoded({"version": VERSION, **asdict(config)})).hexdigest()


def identifier(dataset, kind, index):
    return str(uuid5(NAMESPACE_URL, f"gasha-fixture/{dataset}/{kind}/{index}"))


def make_profiles(config, dataset):
    rng = random.Random(config.seed)
    for i in range(config.customers):
        yield {
            "customer_id": identifier(dataset, "customer", i),
            "account_id": identifier(dataset, "account", i),
            "device_id": identifier(dataset, "device", i),
            "beneficiary_ids": [
                identifier(dataset, "beneficiary", f"{i}/{j}")
                for j in range(3)
            ],
            "preferred_channel": rng.choice(CHANNELS),
            "typical_minor_units": rng.randint(1000, 100000),
        }


def records(config, dataset, profiles):
    # A separate RNG stream keeps profile generation independent of events.
    rng = random.Random(config.seed ^ 0x5A17)
    seconds = config.days * 86400
    for i in range(config.events):
        profile = rng.choice(profiles)
        channel = (profile["preferred_channel"] if rng.randrange(4)
                   else rng.choice(CHANNELS))
        # Fictional variation only: not a learned or bank-approved distribution.
        minor = max(1, profile["typical_minor_units"] * rng.randint(25, 300) // 100)
        # Chronological events, with deterministic subinterval jitter.
        lo = i * seconds // config.events
        hi = (i + 1) * seconds // config.events
        offset = rng.randrange(lo, hi)
        occurred_at = BASE_TIME + timedelta(seconds=offset)
        event_id = identifier(dataset, "event", i)
        correlation = identifier(dataset, "correlation", i)
        payload = {
            "event_id": event_id,
            "occurred_at": occurred_at.isoformat(),
            "channel": channel,
            "transaction_type": "transfer",
            "amount": f"{minor // 100}.{minor % 100:02d}",
            "currency": "USD",
            "sender_customer_id": profile["customer_id"],
            "sender_account_id": profile["account_id"],
            "beneficiary_id": rng.choice(profile["beneficiary_ids"]),
            "beneficiary_type": "external",
            "destination_institution_id": "synthetic-destination",
            "correlation_id": correlation,
            "operating_mode": "shadow",
        }
        if channel != "branch":
            payload["device_id"] = profile["device_id"]
        event = {
            "tenant_id": TENANT,
            "source_system": SOURCE,
            "schema_version": "1.0",
            "payload": payload,
            "received_at": occurred_at.isoformat(),
            "correlation_id": correlation,
        }
        truth = {"event_id": event_id, "label": "legitimate",
                 "label_basis": "generator_intent_only"}
        yield event, truth


def write_rows(path, rows):
    digest = hashlib.sha256()
    count = 0
    with path.open("xb") as f:
        for row in rows:
            data = encoded(row)
            f.write(data)
            digest.update(data)
            count += 1
    return {"sha256": digest.hexdigest(), "rows": count}


def generate(config, output):
    """Create a new directory only; manifest written last marks completion.

    An interrupted run without a manifest must not be used as a dataset.
    No file is published, sent over a network, or overwritten.
    """
    output = Path(output)
    output.mkdir(parents=False, exist_ok=False)
    dataset = dataset_id(config)
    profiles = list(make_profiles(config, dataset))
    files = {"profiles.jsonl": write_rows(output / "profiles.jsonl", profiles)}
    # Bounded to 10k rows; keep truth in a separate file, never in payloads.
    pairs = list(records(config, dataset, profiles))
    files["events.jsonl"] = write_rows(output / "events.jsonl", (e for e, _ in pairs))
    files["truth.jsonl"] = write_rows(output / "truth.jsonl", (t for _, t in pairs))
    manifest = {
        "dataset_id": dataset,
        "generator_version": VERSION,
        "config": asdict(config),
        "data_class": "fictional_synthetic_only",
        "schema": "reference-json/1.0",
        "base_time": BASE_TIME.isoformat(),
        "label_scope": "legitimate_only_unapproved_fixture_not_training_benchmark",
        "files": files,
    }
    with (output / "manifest.json").open("xb") as f:
        f.write(encoded(manifest))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--customers", type=int, default=1000)
    parser.add_argument("--events", type=int, default=10000)
    parser.add_argument("--days", type=int, default=90)
    args = parser.parse_args()
    try:
        config = Config(args.seed, args.customers, args.events, args.days)
        manifest = generate(config, args.output)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(manifest, sort_keys=True))


if __name__ == "__main__":
    main()
