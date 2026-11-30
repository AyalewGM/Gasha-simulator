"""Bounded public recovery observations, separate from payment freeze and truth.

No fit, serving, or claim of complete telemetry. The runner binds both
projection digests before the feature identity receives immutable bytes.
"""
from collections import defaultdict
from datetime import timedelta

from .contract import _json, _object, _time, _uuid
from .freeze_v2 import (SPLITS, _hex, _rows, canonical, digest,
                        freeze_projected, project_public_manifests)

REGIME = "offline-mixed-public-2.3.0"
SCHEMA = "fictional-journey-events/1.0"
FIELDS = {"schema_version", "tenant_id", "dataset_id", "event_id", "kind",
          "subtype", "occurred_at", "received_at", "customer_id", "account_id",
          "device_id", "session_id"}
TYPES = {"account_security": {"credential_changed", "profile_changed"},
         "device_session": {"session_started"}}
FEATURES = ("recovery_age_seconds_1h", "payment_session_age_seconds_1h",
            "recovery_to_payment_session_seconds_1h",
            "recovery_to_payment_session_device_changed_1h")


def project_journeys(manifests, expected_manifest_digests, expected_source_sha):
    """Runner only: derive a separate source-only projection; no seed/truth fields."""
    base = project_public_manifests(manifests, expected_manifest_digests,
                                    expected_source_sha)
    output = {}
    for split in SPLITS:
        m = _json(manifests[split])
        if m["generator_version"] != REGIME or m["journey_schema"] != SCHEMA:
            raise ValueError("unsupported journey regime")
        meta = _object(m["files"]["journeys.jsonl"], {"sha256", "rows"})
        _hex(meta["sha256"])
        if type(meta["rows"]) is not int or not 1 <= meta["rows"] <= 10000:
            raise ValueError("invalid journey count")
        output[split] = canonical(dict(version="public-journey-projection/1",
            journey_schema=SCHEMA, base_projection_sha256=digest(base[split]),
            journeys=meta))
    return output


def _unique_latest(items):
    if not items:
        return None
    latest = max(t for t, _ in items)
    matches = [r for t, r in items if t == latest]
    # Do not infer causal ordering from UUID or input order at a tied time.
    return (latest, matches[0]) if len(matches) == 1 else None


def freeze_recovery(cohorts, expected_projection_digests, journey_inputs,
                    expected_journey_digests, expected_source_sha,
                    evaluator_source_sha):
    """Separate positive-observation feature artifact; absent telemetry is null.

    Both occurrence and receipt must strictly precede the payment cutoff.
    Recovery must precede the observed matching session in both clocks.
    The payment's account/customer/session/device come only from scoring input.
    Group membership is used solely to reject invalid joins, not as a feature.
    """
    base, base_sha = freeze_projected(cohorts, expected_projection_digests,
                                      expected_source_sha, evaluator_source_sha)
    if set(journey_inputs) != set(SPLITS) or set(expected_journey_digests) != set(SPLITS):
        raise ValueError("three journey cohorts required")
    frozen = _json(base)
    output, seen = [], set()
    # Reject a journey ID that aliases a payment in any partition.
    for bound in frozen["cohorts"]:
        seen.update(r["event_id"] for r in bound["rows"])
    for split, bound in zip(SPLITS, frozen["cohorts"]):
        if bound["generator_version"] != REGIME:
            raise ValueError("unsupported journey regime")
        p_raw, e_raw, g_raw = cohorts[split]
        p = _json(p_raw)
        jproj, jraw = journey_inputs[split]
        expected = _hex(expected_journey_digests[split])
        if type(jproj) is not bytes or len(jproj) > 65536 or digest(jproj) != expected:
            raise ValueError("unbound journey projection")
        jp = _object(_json(jproj), {"version", "journey_schema",
                                   "base_projection_sha256", "journeys"})
        if (jp["version"], jp["journey_schema"], jp["base_projection_sha256"]) != (
                "public-journey-projection/1", SCHEMA, digest(p_raw)):
            raise ValueError("journey projection mismatch")
        start = _time(p["observation_window"]["start"])
        end = _time(p["observation_window"]["end_exclusive"])
        events = _rows(e_raw, p["files"]["events.jsonl"])
        groups = _rows(g_raw, p["files"]["groups.jsonl"])
        memberships = {entity: g["group_id"] for g in groups for entity in g["entity_ids"]}
        pairs = {(r["debit_customer_id"], r["debit_account_id"]) for r in events}
        sessions = {}
        for r in events:
            identity = (r["debit_customer_id"], r["debit_account_id"], r["device_id"])
            if sessions.setdefault(r["session_id"], identity) != identity:
                raise ValueError("conflicting payment session identity")
        history = defaultdict(list)
        for r in _rows(jraw, jp["journeys"]):
            _object(r, FIELDS)
            key = _uuid(r["event_id"])
            ids = tuple(_uuid(r[k]) for k in ("customer_id", "account_id", "device_id", "session_id"))
            customer, account, device, session = ids
            occurred, received = _time(r["occurred_at"]), _time(r["received_at"])
            kind, subtype = r["kind"], r["subtype"]
            if (r["schema_version"] != SCHEMA or r["tenant_id"] != p["tenant_id"]
                    or r["dataset_id"] != p["dataset_id"] or key in seen
                    or not isinstance(kind, str) or not isinstance(subtype, str)
                    or subtype not in TYPES.get(kind, ())
                    or not start <= occurred <= received < end
                    or (customer, account) not in pairs
                    or any(i not in memberships for i in ids)
                    or len({memberships[i] for i in ids}) != 1
                    or sessions.setdefault(session, (customer, account, device))
                       != (customer, account, device)):
                raise ValueError("unsupported or conflicting journey observation")
            seen.add(key)
            history[(customer, account)].append((occurred, received, r))
        by_id = {r["event_id"]: r for r in events}
        rows = []
        for row in bound["rows"]:
            e = by_id[row["event_id"]]
            t, a = _time(e["event_time"]), _time(e["available_at"])
            eligible = [(jt, r) for jt, ja, r in history[(e["debit_customer_id"],
                                                          e["debit_account_id"])]
                        if t-timedelta(hours=1) <= jt < t and ja < a]
            recovery = _unique_latest([(jt, r) for jt, r in eligible
                                       if r["kind"] == "account_security"])
            session = _unique_latest([(jt, r) for jt, r in eligible
                                      if r["kind"] == "device_session"
                                      and r["session_id"] == e["session_id"]
                                      and r["device_id"] == e["device_id"]])
            values = [None]*len(FEATURES)
            if recovery:
                values[0] = (t-recovery[0]).total_seconds()
            if session:
                values[1] = (t-session[0]).total_seconds()
            if (recovery and session and recovery[0] < session[0]
                    and _time(recovery[1]["received_at"]) < _time(session[1]["received_at"])):
                values[2] = (session[0]-recovery[0]).total_seconds()
                values[3] = int(recovery[1]["device_id"] != session[1]["device_id"])
            rows.append(dict(event_id=e["event_id"], values=values))
        output.append(dict(split=split, dataset_id=bound["dataset_id"],
                           journey_projection_sha256=expected, rows=rows))
    raw = canonical(dict(version="public-recovery-freeze/1",
                         base_frozen_sha256=base_sha, feature_names=FEATURES,
                         cutoff_policy="strict-prior-occurrence-and-receipt/1",
                         scope="positive public observations only; absence unavailable; no fit",
                         cohorts=output))
    return raw, digest(raw)
