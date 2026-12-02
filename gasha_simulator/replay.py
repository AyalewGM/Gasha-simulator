"""In-process fictional delivery exercise; no network, real settlement or Gasha integration."""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from .generate import Config, SOURCE, TENANT, VERSION, dataset_id

_REQUIRED = {
    "event_id", "occurred_at", "channel", "transaction_type", "amount",
    "currency", "sender_customer_id", "sender_account_id", "beneficiary_id",
    "beneficiary_type", "destination_institution_id", "correlation_id", "operating_mode",
}
_ENVELOPE = {"tenant_id", "source_system", "schema_version", "payload", "received_at", "correlation_id"}


def load_events(directory):
    """Load only the scoring file; never read truth or profile rows."""
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="ascii"))
    config = Config(**manifest["config"])
    if (manifest["generator_version"] != VERSION
            or manifest["schema"] != "reference-json/1.0"
            or manifest["data_class"] != "fictional_synthetic_only"
            or manifest["label_scope"] != "legitimate_only_unapproved_fixture_not_training_benchmark"
            or manifest["dataset_id"] != dataset_id(config)):
        raise ValueError("unsupported or inconsistent fixture manifest")
    # Bound memory consumption independently of an untrusted manifest.
    with (directory / "events.jsonl").open("rb") as f:
        raw = f.read(32 * 1024 * 1024 + 1)
    if len(raw) > 32 * 1024 * 1024:
        raise ValueError("fixture exceeds offline replay size bound")
    meta = manifest["files"]["events.jsonl"]
    if hashlib.sha256(raw).hexdigest() != meta["sha256"]:
        raise ValueError("event file hash mismatch")
    events = [json.loads(line) for line in raw.splitlines()]
    if len(events) != config.events or len(events) != meta["rows"]:
        raise ValueError("event count mismatch")
    ids = set()
    for event in events:
        if (set(event) != _ENVELOPE or event["tenant_id"] != TENANT
                or event["source_system"] != SOURCE or event["schema_version"] != "1.0"):
            raise ValueError("unsupported fictional event envelope")
        p = event["payload"]
        if not _REQUIRED <= set(p) <= _REQUIRED | {"device_id"}:
            raise ValueError("unsupported scoring fields")
        if p["operating_mode"] != "shadow" or p["correlation_id"] != event["correlation_id"]:
            raise ValueError("unsupported mode or correlation mismatch")
        event_id = p["event_id"]
        if not isinstance(event_id, str) or not event_id or event_id in ids:
            raise ValueError("missing or repeated original event ID")
        ids.add(event_id)
    return manifest["dataset_id"], events


@dataclass(frozen=True)
class Faults:
    duplicate_every: int = 0
    reorder_every: int = 0
    fail_once_every: int = 0
    outage: bool = False

    def __post_init__(self):
        for n in (self.duplicate_every, self.reorder_every, self.fail_once_every):
            if not isinstance(n, int) or isinstance(n, bool) or n < 0:
                raise ValueError("fault intervals must be nonnegative integers")


def delivery_order(count, interval):
    """Swap selected adjacent pairs; never lose an original event."""
    order = list(range(count))
    if interval:
        i = 0
        while i + 1 < count:
            if (i + 1) % interval == 0:
                order[i], order[i + 1] = order[i + 1], order[i]
                i += 2
            else:
                i += 1
    return order


def exercise(directory, faults=Faults()):
    """Exercise a bank-side acceptance ledger and a disconnected stub.

    Bank acceptance is modeled before delivery. The receiver only records IDs,
    never scores, settles funds or invokes Gasha. Retry is bounded to one
    attempt per failed delivery. Unacknowledged IDs remain observable.
    """
    dataset, events = load_events(directory)
    return exercise_ids(dataset, [event["payload"]["event_id"] for event in events], faults)


def exercise_ids(dataset, original, faults=Faults()):
    """Shared disconnected accounting; caller validates input first."""
    if len(set(original)) != len(original):
        raise ValueError("repeated original event ID")
    bank_accepted = frozenset(original)
    order = delivery_order(len(original), faults.reorder_every)
    received = set()
    failed_once = set()
    attempts = failures = duplicates = retries = injected = 0

    def send(index):
        nonlocal attempts, failures, duplicates
        event_id = original[index]
        attempts += 1
        if faults.outage or (faults.fail_once_every
                and (index + 1) % faults.fail_once_every == 0
                and event_id not in failed_once):
            failed_once.add(event_id)
            failures += 1
            return False
        if event_id in received:
            duplicates += 1
        received.add(event_id)
        return True

    for index in order:
        copies = 2 if faults.duplicate_every and (index + 1) % faults.duplicate_every == 0 else 1
        injected += copies - 1
        for _ in range(copies):
            if not send(index):
                retries += 1
                send(index)

    pending = bank_accepted - received
    if received - bank_accepted or len(received) + len(pending) != len(bank_accepted):
        raise AssertionError("stub reconciliation failed")
    return {
        "dataset_id": dataset,
        "exercise_version": "offline-stub-1",
        "faults": asdict(faults),
        "simulated_bank_accepted": len(bank_accepted),
        "stub_unique_acknowledged": len(received),
        "stub_pending_unique": len(pending),
        "stub_delivery_attempts": attempts,
        "stub_failed_attempts": failures,
        "stub_retry_attempts": retries,
        "stub_duplicate_acknowledgments": duplicates,
        "injected_duplicate_deliveries": injected,
        "reordered_positions": sum(i != n for i, n in enumerate(order)),
        "pending_ids_sha256": hashlib.sha256(
            "\n".join(sorted(pending)).encode("ascii")
        ).hexdigest(),
        "scope": "fictional_in_process_stub_not_gasha_or_bank_evidence",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--duplicate-every", type=int, default=0)
    parser.add_argument("--reorder-every", type=int, default=0)
    parser.add_argument("--fail-once-every", type=int, default=0)
    parser.add_argument("--outage", action="store_true")
    args = parser.parse_args()
    try:
        result = exercise(args.dataset, Faults(args.duplicate_every, args.reorder_every,
                                               args.fail_once_every, args.outage))
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
