"""Bounded fictional reference-json evaluation inputs; no fitting or networking."""
from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal, InvalidOperation
from itertools import groupby
from pathlib import Path
from uuid import UUID

FEATURE_NAMES = ("amount", "sender_count_1h", "prior_pair_count")
ENVELOPE = {"tenant_id", "source_system", "schema_version", "payload",
            "received_at", "correlation_id"}
PAYLOAD = {"event_id", "occurred_at", "channel", "transaction_type", "amount",
           "currency", "sender_customer_id", "sender_account_id", "beneficiary_id",
           "beneficiary_type", "destination_institution_id", "correlation_id",
           "operating_mode"}
LABEL_SCOPE = "legitimate_only_unapproved_fixture_not_training_benchmark"


@dataclass(frozen=True)
class FeatureRow:
    key: tuple[str, str]  # join metadata; NEVER part of model matrix
    occurred_at: datetime  # split metadata; NEVER part of model matrix
    values: tuple[float, ...]


def _object(value, keys, optional=frozenset()):
    if not isinstance(value, dict) or not keys <= value.keys() or not (
        value.keys() <= keys | optional
    ):
        raise ValueError("unexpected or missing fields")
    return value


def _uuid(value):
    if not isinstance(value, str) or str(UUID(value)) != value:
        raise ValueError("noncanonical event/identity UUID")
    return value


def _time(value):
    if not isinstance(value, str):
        raise ValueError("timestamp must be ISO text")
    result = datetime.fromisoformat(value)
    if result.utcoffset() != timedelta(0):
        raise ValueError("timestamp must be UTC")
    return result


def _event(event):
    e = _object(event, ENVELOPE)
    p = _object(e["payload"], PAYLOAD, {"device_id"})
    if (e["tenant_id"], e["source_system"], e["schema_version"]) != (
        "synthetic-lab", "synthetic-core-banking", "1.0"
    ) or p["operating_mode"] != "shadow":
        raise ValueError("only fictional reference fixture supported")
    if p["currency"] != "USD" or p["transaction_type"] != "transfer":
        raise ValueError("unsupported amount semantics")
    if p["channel"] not in ("mobile", "internet", "branch"):
        raise ValueError("unsupported channel")
    for k in ("event_id", "sender_customer_id", "sender_account_id",
              "beneficiary_id", "correlation_id"):
        _uuid(p[k])
    if "device_id" in p:
        _uuid(p["device_id"])
    if e["correlation_id"] != p["correlation_id"]:
        raise ValueError("correlation mismatch")
    t = _time(p["occurred_at"])
    # The initial fixture has no arrival delay; reject rather than assume
    # future observations were available. A later contract needs as-of arrival.
    if _time(e["received_at"]) != t:
        raise ValueError("delayed arrival unsupported by v1")
    try:
        if not isinstance(p["amount"], str):
            raise ValueError("amount must be decimal text")
        amount = Decimal(p["amount"])
        if not amount.is_finite() or amount <= 0:
            raise ValueError("invalid amount")
        n = float(amount)
        if not math.isfinite(n) or n <= 0:
            raise ValueError("invalid amount")
    except (InvalidOperation, OverflowError) as exc:
        raise ValueError("invalid amount") from exc
    return (e["tenant_id"], p["event_id"]), t, p["sender_account_id"], p["beneficiary_id"], n


def features(events):
    """Require chronological complete rows; ties cannot see each other."""
    counts = defaultdict(deque)
    pairs = defaultdict(int)
    seen = set()
    last = None
    result = []
    for t, group in groupby(map(_event, events), key=lambda row: row[1]):
        if last is not None and t < last:
            raise ValueError("events are not chronological")
        last = t
        pending = []
        for key, _, account, beneficiary, amount in group:
            if key in seen:
                raise ValueError("duplicate event identity")
            seen.add(key)
            sender = (key[0], account)
            pair = (key[0], account, beneficiary)
            history = counts[sender]
            # Window is [t-1h, t), including exactly one hour before.
            while history and history[0] < t - timedelta(hours=1):
                history.popleft()
            result.append(FeatureRow(key, t, (amount, float(len(history)),
                                              float(pairs[pair]))))
            pending.append((sender, pair))
        for sender, pair in pending:
            counts[sender].append(t)
            pairs[pair] += 1
    return tuple(result)


def _unique_object(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError("duplicate JSON key")
        out[key] = value
    return out


def _json(raw):
    return json.loads(raw, object_pairs_hook=_unique_object)


def _read_rows(root, name, meta):
    _object(meta, {"sha256", "rows"})
    if type(meta["rows"]) is not int or not 0 <= meta["rows"] <= 10000:
        raise ValueError("unsupported row count")
    path = root / name
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 32_000_000:
        raise ValueError("missing/oversize/nonregular fixture file")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != meta["sha256"]:
        raise ValueError("file digest mismatch")
    lines = raw.splitlines()
    if len(lines) != meta["rows"]:
        raise ValueError("row count mismatch")
    return tuple(_json(line) for line in lines)


def load_fixture(root):
    """Return manifest digest and feature rows for the legitimate-only v1 fixture.

    Truth is reconciled AFTER features. Profiles are integrity checked only.
    Self-asserted manifest metadata is not bank/source attestation.
    """
    root = Path(root)
    path = root / "manifest.json"
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 65536:
        raise ValueError("missing or invalid manifest")
    raw = path.read_bytes()
    m = _object(_json(raw), {"dataset_id", "generator_version", "config",
                             "data_class", "schema", "base_time", "label_scope", "files"})
    if (m["data_class"], m["schema"], m["generator_version"], m["label_scope"]) != (
        "fictional_synthetic_only", "reference-json/1.0", "offline-fixture-1", LABEL_SCOPE
    ):
        raise ValueError("unsupported manifest; mixed-label training not authorized")
    cfg = _object(m["config"], {"seed", "customers", "events", "days"})
    for k, lo, hi in (("seed", 0, 2**63 - 1), ("customers", 1, 10000),
                      ("events", 1, 10000), ("days", 1, 365)):
        if type(cfg[k]) is not int or not lo <= cfg[k] <= hi:
            raise ValueError("invalid generator config")
    canonical = (json.dumps({"version": m["generator_version"], **cfg},
                            sort_keys=True, separators=(",", ":"), ensure_ascii=True)
                 + "\n").encode("ascii")
    if hashlib.sha256(canonical).hexdigest() != m["dataset_id"]:
        raise ValueError("dataset identity mismatch")
    _time(m["base_time"])
    files = _object(m["files"], {"profiles.jsonl", "events.jsonl", "truth.jsonl"})
    profiles = _read_rows(root, "profiles.jsonl", files["profiles.jsonl"])
    if len(profiles) != cfg["customers"]:
        raise ValueError("profile count does not reconcile")
    events = _read_rows(root, "events.jsonl", files["events.jsonl"])
    rows = features(events)
    if len(rows) != cfg["events"]:
        raise ValueError("event count does not reconcile")
    truth = _read_rows(root, "truth.jsonl", files["truth.jsonl"])
    labels = {}
    for row in truth:
        row = _object(row, {"event_id", "label", "label_basis"})
        key = ("synthetic-lab", _uuid(row["event_id"]))
        if key in labels or row["label"] != "legitimate" or (
            row["label_basis"] != "generator_intent_only"
        ):
            raise ValueError("duplicate or unsupported truth")
        labels[key] = 0
    if set(labels) != {row.key for row in rows}:
        raise ValueError("missing or extra truth identity")
    return hashlib.sha256(raw).hexdigest(), rows


def temporal_partitions(rows, validation_start, test_start):
    """Explicit cutoffs; no random split and no timestamp tie across partitions."""
    if validation_start.utcoffset() != timedelta(0) or test_start.utcoffset() != timedelta(0):
        raise ValueError("cutoffs must be UTC")
    if not validation_start < test_start:
        raise ValueError("cutoffs not increasing")
    train, validation, test = [], [], []
    seen = set()
    for row in rows:
        if row.key in seen:
            raise ValueError("duplicate split identity")
        seen.add(row.key)
        target = train if row.occurred_at < validation_start else (
            validation if row.occurred_at < test_start else test)
        target.append(row)
    if not all((train, validation, test)):
        raise ValueError("empty partition")
    return tuple(train), tuple(validation), tuple(test)


def require_binary_labels(labels):
    """Fail closed before fitting or reporting binary fraud metrics."""
    if not labels or any(type(x) is not int or x not in (0, 1) for x in labels):
        raise ValueError("invalid binary label values")
    if set(labels) != {0, 1}:
        raise ValueError("both classes required; no training or binary metrics")
