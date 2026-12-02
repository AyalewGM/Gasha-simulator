"""Additive public directional history control; not a fit or serving interface.

Only the settled-only projected public 2.2/2.3 regimes are supported.
No truth, profiles, labels, scenario, strata or group identity are predictors.
The existing four-feature frozen artifact remains unchanged.
"""
from collections import defaultdict
from datetime import timedelta

from .contract import _json, _time
from .freeze_v2 import SPLITS, _rows, canonical, digest, freeze_projected

DIRECTIONAL_FEATURES = (
    "debit_inbound_count_1h", "debit_inbound_minor_1h",
    "debit_outbound_count_1h", "debit_outbound_minor_1h",
    "debit_distinct_outbound_recipients_1h",
    "credit_inbound_count_1h", "credit_distinct_inbound_senders_1h",
    "credit_inbound_minor_1h",
)
REGIMES = {"offline-flow-public-2.2.0", "offline-mixed-public-2.3.0"}


def freeze_directional(cohorts, expected_projection_digests, expected_source_sha,
                       evaluator_source_sha):
    """Return a separate versioned feature artifact bound to the base freeze.

    The base freeze first checks immutable projected bytes, identity, group
    isolation, amount/currency, settled status and temporal boundaries.
    Windows use [event_time-1h,event_time) AND availability strictly before
    target availability. Ties cannot observe one another. Both account roles
    are computed for every payment, without choosing a truth-defined subject.
    Null denotes incomplete window coverage; zero denotes no matching
    observation in the bounded supplied fixture, never lifetime absence.
    The caller's manifest is not proof of source completeness or authority.
    """
    base, base_sha = freeze_projected(cohorts, expected_projection_digests,
                                      expected_source_sha, evaluator_source_sha)
    frozen = _json(base)
    output = []
    for split, bound in zip(SPLITS, frozen["cohorts"]):
        if bound["generator_version"] not in REGIMES:
            raise ValueError("directional fixture regime required")
        projection, event_raw, _ = cohorts[split]
        p = _json(projection)
        start = _time(p["observation_window"]["start"])
        events = _rows(event_raw, p["files"]["events.jsonl"])
        ordered = sorted(events, key=lambda e: (_time(e["available_at"]), e["event_id"]))
        incoming, outgoing = defaultdict(list), defaultdict(list)
        rows = []
        for e in ordered:
            occurred, available = _time(e["event_time"]), _time(e["available_at"])
            debit, credit = e["debit_account_id"], e["credit_account_id"]
            lower = occurred - timedelta(hours=1)

            def eligible(history, account):
                return [(party, amount) for t, a, party, amount in history[account]
                        if lower <= t < occurred and a < available]

            if lower < start:
                values = [None] * len(DIRECTIONAL_FEATURES)
            else:
                di = eligible(incoming, debit)
                do = eligible(outgoing, debit)
                ci = eligible(incoming, credit)
                values = [len(di), sum(amount for _, amount in di),
                          len(do), sum(amount for _, amount in do),
                          len({party for party, _ in do}), len(ci),
                          len({party for party, _ in ci}),
                          sum(amount for _, amount in ci)]
            rows.append(dict(event_id=e["event_id"], values=values))
            incoming[credit].append((occurred, available, debit, e["amount_minor"]))
            outgoing[debit].append((occurred, available, credit, e["amount_minor"]))
        if [r["event_id"] for r in rows] != [r["event_id"] for r in bound["rows"]]:
            raise ValueError("directional/base event order mismatch")
        output.append(dict(split=split, dataset_id=bound["dataset_id"], rows=rows))
    raw = canonical(dict(version="public-directional-freeze/1",
                         base_frozen_sha256=base_sha,
                         feature_names=DIRECTIONAL_FEATURES, cohorts=output,
                         scope="bounded settled observations; no fit or source completeness claim"))
    return raw, digest(raw)
