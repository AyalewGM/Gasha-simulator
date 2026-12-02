"""Strict payment-only public fixture reader and disconnected fault exercise.

No network adapters, truth access, or claims of authenticated origin. The
expected projection hash must come from a separately controlled run record.
"""
import argparse
import hashlib
import json
import os
import re
import stat
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID

from .episodes import SCHEMA
from .generate import CHANNELS, TENANT
from .mixed import VERSION, SCOPE
from .replay import Faults, exercise_ids

_MAX_EVENTS = 10000
_MAX_BYTES = 32 * 1024 * 1024
_PROJECTION = {"schema", "generator_version", "tenant_id", "dataset_id",
               "data_class", "scope", "events", "restricted_manifest_sha256"}
_FIELDS = {"tenant_id", "dataset_id", "event_id", "event_type", "event_time",
           "available_at", "channel", "debit_customer_id", "debit_account_id",
           "credit_account_id", "amount_minor", "currency", "status",
           "reversal_of", "device_id", "session_id"}


def _hex(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _constant(_):
    raise ValueError("nonfinite JSON constant")


def _json(raw):
    return json.loads(raw.decode("ascii"), object_pairs_hook=_object,
                      parse_constant=_constant)


def _root(directory):
    # Walk each component using directory descriptors; never follow symlinks.
    # This reader deliberately requires POSIX no-follow semantics.
    if not hasattr(os, "O_NOFOLLOW") or not hasattr(os, "O_DIRECTORY"):
        raise ValueError("POSIX no-follow directory access required")
    path = Path(os.path.abspath(directory))
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open(path.anchor, flags)
    try:
        for component in path.parts[1:]:
            child = os.open(component, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        return fd
    except BaseException:
        os.close(fd)
        raise


def _read(fd, name, limit):
    # O_NONBLOCK prevents a FIFO from hanging before fstat rejects it.
    child = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=fd)
    try:
        before = os.fstat(child)
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1 or before.st_size > limit:
            raise ValueError("nonregular, linked or oversized input")
        with os.fdopen(child, "rb", closefd=False) as stream:
            raw = stream.read(limit + 1)
        after = os.fstat(child)
        if (len(raw) > limit or len(raw) != before.st_size
                or (before.st_size, before.st_mtime_ns, before.st_ctime_ns)
                != (after.st_size, after.st_mtime_ns, after.st_ctime_ns)):
            raise ValueError("input changed during bounded read")
        return raw
    finally:
        os.close(child)


def _uuid(value):
    if not isinstance(value, str):
        raise ValueError("invalid identity")
    parsed = UUID(value)
    if parsed.version != 5 or str(parsed) != value:
        raise ValueError("invalid fictional identity")


def _time(value):
    if not isinstance(value, str):
        raise ValueError("invalid timestamp")
    t = datetime.fromisoformat(value)
    if t.utcoffset() != timezone.utc.utcoffset(t) or t.isoformat() != value:
        raise ValueError("canonical UTC timestamp required")
    return t


def _validate(row, dataset):
    if not isinstance(row, dict) or set(row) != _FIELDS:
        raise ValueError("unsupported scoring fields")
    if (row["tenant_id"] != TENANT or row["dataset_id"] != dataset
            or row["event_type"] != "payment" or row["status"] != "settled"
            or row["currency"] != "USD" or row["reversal_of"] is not None
            or row["channel"] not in CHANNELS):
        raise ValueError("unsupported fictional payment")
    for key in ("event_id", "debit_customer_id", "debit_account_id",
                "credit_account_id", "device_id", "session_id"):
        _uuid(row[key])
    if row["debit_account_id"] == row["credit_account_id"]:
        raise ValueError("same debit and credit account")
    if type(row["amount_minor"]) is not int or not 0 < row["amount_minor"] <= 2**63 - 1:
        raise ValueError("invalid minor-unit amount")
    if _time(row["available_at"]) < _time(row["event_time"]):
        raise ValueError("availability precedes occurrence")


def load_payments(directory, expected_projection_sha256):
    """Read exactly two bound files; validate the same bytes used downstream.

    A matching caller-supplied digest is consistency, not proof of runner
    authority. This public-only reader is not a connected-replay authorization.
    """
    if not _hex(expected_projection_sha256):
        raise ValueError("expected projection SHA-256 required")
    fd = _root(directory)
    try:
        raw_projection = _read(fd, "replay-projection.json", 8192)
        if _sha(raw_projection) != expected_projection_sha256:
            raise ValueError("projection hash mismatch")
        p = _json(raw_projection)
        if (not isinstance(p, dict) or set(p) != _PROJECTION
                or p["schema"] != SCHEMA or p["generator_version"] != VERSION
                or p["tenant_id"] != TENANT or p["scope"] != SCOPE
                or p["data_class"] != "fictional_synthetic_only"
                or not _hex(p["dataset_id"]) or not _hex(p["restricted_manifest_sha256"])):
            raise ValueError("unsupported payment projection")
        meta = p["events"]
        if (not isinstance(meta, dict) or set(meta) != {"sha256", "rows"}
                or not _hex(meta["sha256"]) or type(meta["rows"]) is not int
                or not 1 <= meta["rows"] <= _MAX_EVENTS):
            raise ValueError("invalid payment file metadata")
        raw = _read(fd, "events.jsonl", _MAX_BYTES)
    finally:
        os.close(fd)
    if _sha(raw) != meta["sha256"]:
        raise ValueError("payment hash mismatch")
    lines = raw.splitlines()
    if len(lines) != meta["rows"]:
        raise ValueError("payment count mismatch")
    rows = []
    seen = set()
    for line in lines:
        row = _json(line)
        _validate(row, p["dataset_id"])
        if row["event_id"] in seen:
            raise ValueError("duplicate original payment")
        seen.add(row["event_id"])
        rows.append(row)
    return p, rows


def exercise(directory, expected_projection_sha256, faults=Faults()):
    p, rows = load_payments(directory, expected_projection_sha256)
    # Source is sorted by occurrence; replay baseline must respect availability.
    rows.sort(key=lambda row: (_time(row["available_at"]), row["event_id"]))
    result = exercise_ids(p["dataset_id"], [r["event_id"] for r in rows], faults)
    result.update(exercise_version="offline-mixed-stub-1",
                  projection_sha256=expected_projection_sha256,
                  payment_sha256=p["events"]["sha256"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--projection-sha256", required=True)
    parser.add_argument("--duplicate-every", type=int, default=0)
    parser.add_argument("--reorder-every", type=int, default=0)
    parser.add_argument("--fail-once-every", type=int, default=0)
    parser.add_argument("--outage", action="store_true")
    args = parser.parse_args()
    try:
        result = exercise(args.dataset, args.projection_sha256,
                          Faults(args.duplicate_every, args.reorder_every,
                                 args.fail_once_every, args.outage))
    except (ValueError, OSError, KeyError, TypeError):
        parser.error("invalid or inaccessible bound public fixture")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
