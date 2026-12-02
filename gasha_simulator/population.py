"""Standalone fictional shared-population stress fixture; not a labeled benchmark."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
from dataclasses import asdict, dataclass
from datetime import timedelta
from pathlib import Path

from .episodes import BASE, digest
from .generate import CHANNELS, TENANT, encoded, identifier, write_rows

VERSION = "public-population/1.0"
SCHEMA = "fictional-population-events/1.0"
SCOPE = "public shared-population generation only; no replay, fitting or bank calibration"
MAX_EVENTS = 100_000


@dataclass(frozen=True)
class PopulationConfig:
    seed: int = 42
    customers: int = 10_000
    events: int = 100_000
    days: int = 90

    def __post_init__(self):
        for value, lower, upper in (
            (self.seed, 0, 2**63 - 1),
            (self.customers, 4, 10_000),
            (self.days, 1, 90),
            (self.events, max(self.customers, self.days), MAX_EVENTS),
        ):
            if type(value) is not int or not lower <= value <= upper:
                raise ValueError("invalid public population configuration")


def _profiles(config, dataset):
    rng = random.Random(config.seed ^ 0xAA42)
    accounts = [identifier(dataset, "account", i) for i in range(config.customers)]
    order = list(range(config.customers))
    rng.shuffle(order)
    neighbors = {
        index: [accounts[order[(pos + offset) % len(order)]] for offset in (1, 2, 3)]
        for pos, index in enumerate(order)
    }
    return [
        dict(tenant_id=TENANT, dataset_id=dataset,
             customer_id=identifier(dataset, "customer", i),
             account_id=accounts[i], device_id=identifier(dataset, "device", i),
             established_beneficiary_account_ids=neighbors[i],
             preferred_channel=rng.choice(CHANNELS),
             typical_amount_minor=rng.randint(1000, 100_000))
        for i in range(config.customers)
    ]


def _payments(config, dataset, profiles):
    rng = random.Random(config.seed ^ 0x9351)
    order = list(range(config.customers))
    # Every complete cycle includes all customers. Shuffle each cycle, but
    # retain the same population and counterparties throughout the window.
    span = (config.days * 86400 - 61) * 1_000_000
    for i in range(config.events):
        if i % len(order) == 0:
            rng.shuffle(order)
        profile = profiles[order[i % len(order)]]
        lo, hi = i * span // config.events, (i + 1) * span // config.events
        occurred = BASE + timedelta(microseconds=rng.randrange(lo, hi))
        available = occurred + timedelta(seconds=rng.randint(1, 60))
        channel = (profile["preferred_channel"] if rng.randrange(4)
                   else rng.choice(CHANNELS))
        day = (occurred - BASE).days
        device = None if channel == "branch" else profile["device_id"]
        session = None if device is None else identifier(
            dataset, "daily-session", f'{profile["customer_id"]}/{day}')
        yield dict(tenant_id=TENANT, dataset_id=dataset,
                   event_id=identifier(dataset, "payment", i), event_type="payment",
                   event_time=occurred.isoformat(timespec="microseconds"),
                   available_at=available.isoformat(timespec="microseconds"),
                   channel=channel, debit_customer_id=profile["customer_id"],
                   debit_account_id=profile["account_id"],
                   credit_account_id=rng.choice(profile["established_beneficiary_account_ids"]),
                   amount_minor=max(1, profile["typical_amount_minor"] * rng.randint(60, 160) // 100),
                   currency="USD", status="settled", reversal_of=None,
                   device_id=device, session_id=session)


def _sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _verify_and_sync(path, expected):
    checksum = hashlib.sha256()
    count = 0
    with path.open("rb") as stream:
        for line in stream:
            if not line.endswith(b"\n"):
                raise ValueError("incomplete population row")
            checksum.update(line)
            count += 1
        os.fsync(stream.fileno())
    if expected != dict(sha256=checksum.hexdigest(), rows=count):
        raise ValueError("population file hash/count mismatch")


def _publish(root, manifest):
    pending = root / ".manifest.pending"
    final = root / "manifest.json"
    linked = False
    with pending.open("xb") as stream:
        try:
            stream.write(encoded(manifest))
            stream.flush()
            os.fsync(stream.fileno())
            # Persist data-file directory entries and the fresh root before
            # exposing the no-replace final manifest.
            _sync_dir(root)
            _sync_dir(root.parent)
            os.link(pending, final)
            linked = True
            pending.unlink()
            _sync_dir(root)
        except BaseException as error:
            # A reported failure is not a successful publication. Remove
            # only entries created here; never unlink a preexisting final.
            # Cleanup is best-effort under storage faults, not crash recovery.
            for path in ((final, pending) if linked else (pending,)):
                try:
                    path.unlink(missing_ok=True)
                except OSError as cleanup_error:
                    error.add_note(f"publication cleanup failed: {cleanup_error}")
            try:
                _sync_dir(root)
            except OSError as cleanup_error:
                error.add_note(f"publication cleanup sync failed: {cleanup_error}")
            raise


def generate_population(output, config, source_sha):
    if not isinstance(config, PopulationConfig):
        raise ValueError("PopulationConfig required")
    if not isinstance(source_sha, str) or not re.fullmatch("[0-9a-f]{40}", source_sha):
        raise ValueError("full source SHA required")
    root = Path(output)
    root.mkdir(mode=0o700, parents=False, exist_ok=False)
    parameters = dict(config=asdict(config), source_sha=source_sha,
                      generator_version=VERSION, schema=SCHEMA)
    dataset = digest(parameters)
    profiles = _profiles(config, dataset)
    files = {
        "profiles.jsonl": write_rows(root / "profiles.jsonl", profiles),
        "events.jsonl": write_rows(root / "events.jsonl", _payments(config, dataset, profiles)),
        # No target labels are asserted in this background-only regime.
        "truth.jsonl": write_rows(root / "truth.jsonl", ()),
    }
    for name, expected in files.items():
        _verify_and_sync(root / name, expected)
    if (files["profiles.jsonl"]["rows"] != config.customers
            or files["events.jsonl"]["rows"] != config.events
            or files["truth.jsonl"]["rows"] != 0):
        raise ValueError("population count mismatch")
    manifest = dict(**parameters, tenant_id=TENANT, dataset_id=dataset,
                    data_class="fictional_synthetic_only", scope=SCOPE,
                    observation_window=dict(start=BASE.isoformat(),
                        end_exclusive=(BASE + timedelta(days=config.days)).isoformat()),
                    sampling_design=dict(background_payments=config.events,
                        customers=config.customers, declared_targets=0,
                        unknown_outcomes=config.events, partition="none",
                        topology="shared fictional recurring counterparties"),
                    feature_cutoff="not authorized for feature construction or scoring",
                    label_maturity_policy="all background outcomes unknown; no targets",
                    currency_minor_units={"USD": 2}, files=files,
                    dataset_digest=digest(dict(dataset_id=dataset, files=files)))
    # The separate schema intentionally has no mixed suite or replay projection.
    _publish(root, manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--source-sha", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--customers", type=int, default=10_000)
    parser.add_argument("--events", type=int, default=100_000)
    parser.add_argument("--days", type=int, default=90)
    args = parser.parse_args()
    try:
        config = PopulationConfig(args.seed, args.customers, args.events, args.days)
        manifest = generate_population(args.output, config, args.source_sha)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(dict(scope=SCOPE, dataset_sha256=manifest["dataset_digest"],
        manifest_sha256=digest(manifest), customers=config.customers,
        events=config.events, days=config.days, declared_targets=0), sort_keys=True))


if __name__ == "__main__":
    main()
