"""Protected-runner public-fixture truth accounting. No fitting or file access.

Caller must independently bind frozen and manifest bytes. These checks are not
process isolation, source attestation, or authorization for model fitting.
"""
from datetime import timedelta

from .contract import _json, _object, _time, _uuid
from .freeze_v2 import (FEATURES, PUBLIC_VERSIONS, SPLITS, _hex, _rows,
                        canonical, digest)

TRUTH = {"tenant_id", "dataset_id", "episode_id", "scenario_id", "label",
         "label_basis", "observed_at", "matures_at", "affected_event_ids",
         "subject_entity_id"}
ROLES = {"ATO-02": "debit_account_id",
         "APP-01": "debit_account_id", "ATO-01": "debit_account_id",
         "MM-01": "debit_account_id", "MM-03": "debit_account_id",
         "MM-02": "credit_account_id", "APP-02": "credit_account_id"}
FAMILIES = {
    "offline-mixed-public-2.3.0": set(ROLES),
    "offline-episode-2.0.0": {"APP-01"},
    "offline-overlap-public-2.1.0": {"APP-01", "ATO-01"},
    "offline-flow-public-2.2.0": {"MM-01", "MM-02", "MM-03", "APP-02"},
}


def account_truth(frozen, expected_frozen_sha, split, manifest, expected_manifest_sha,
                  events, truth, as_of):
    """Join one cohort in protected evaluation only; return canonical ledger.

    Context rows remain unknown, and immature/unknown targets consume the
    operational universe without becoming negatives. No episode label spreading.
    """
    if (type(frozen) is not bytes or len(frozen) > 32_000_000
            or digest(frozen) != _hex(expected_frozen_sha)):
        raise ValueError("unbound frozen artifact")
    f = _json(frozen)
    if (f["version"] != "v2-pretruth-freeze/3"
            or f["feature_names"] != list(FEATURES)
            or f["scope"] != "public fixture plumbing only; no fit"
            or split not in SPLITS
            or [c["split"] for c in f["cohorts"]] != list(SPLITS)):
        raise ValueError("unsupported frozen artifact")
    _hex(f["source_sha"], 40)
    _hex(f["evaluator_source_sha"], 40)
    c = next(c for c in f["cohorts"] if c["split"] == split)
    if (type(manifest) is not bytes or len(manifest) > 65536
            or digest(manifest) != _hex(expected_manifest_sha)
            or expected_manifest_sha != c["manifest_sha256"]):
        raise ValueError("unbound truth manifest")
    m = _json(manifest)
    version = c["generator_version"]
    if (version not in PUBLIC_VERSIONS or m["generator_version"] != version
            or m["dataset_id"] != c["dataset_id"]
            or m["split"] != split or m["tenant_id"] != "synthetic-lab"
            or m["source_sha"] != f["source_sha"]
            or m["schema"] != "fictional-episode-events/2.0"
            or m["scenario_version"] != "po-198-2026-11-29"
            or m["data_class"] != "fictional_synthetic_only"
            or m["truth_join_not_before"] != c["truth_join_not_before"]):
        raise ValueError("manifest/freeze mismatch")
    files = _object(m["files"], PUBLIC_VERSIONS[version])
    if digest(canonical(dict(dataset_id=m["dataset_id"], files=files))) != m["dataset_digest"]:
        raise ValueError("dataset digest mismatch")
    cutoff = _time(as_of)
    if cutoff < _time(c["truth_join_not_before"]):
        raise ValueError("truth join before cutoff")
    rows = {r["event_id"]: r for r in c["rows"]}
    source = {}
    for e in _rows(events, files["events.jsonl"]):
        key = _uuid(e["event_id"])
        if (key in source or key not in rows or e["dataset_id"] != m["dataset_id"]
                or e["tenant_id"] != "synthetic-lab"
                or e["available_at"] != rows[key]["available_at"]
                or e["event_time"] != rows[key]["event_time"]):
            raise ValueError("source/freeze event mismatch")
        source[key] = e
    if len(rows) != len(c["rows"]) or source.keys() != rows.keys():
        raise ValueError("source/freeze universe mismatch")
    completion = {}
    for row in rows.values():
        episode = row["episode_id"]
        completion[episode] = max(completion.get(episode, _time(row["available_at"])),
                                  _time(row["available_at"]))
    assigned, episodes = {}, set()
    for item in _rows(truth, files["truth.jsonl"]):
        t = _object(item, TRUTH)
        episode = _uuid(t["episode_id"])
        scenario = t["scenario_id"]
        label = t["label"]
        observed, matures = _time(t["observed_at"]), _time(t["matures_at"])
        subject = _uuid(t["subject_entity_id"])
        ids = t["affected_event_ids"]
        if (t["tenant_id"] != "synthetic-lab" or t["dataset_id"] != m["dataset_id"]
                or episode in episodes or episode not in completion
                or scenario not in FAMILIES[version]
                or label not in ("confirmed_fraud", "confirmed_legitimate", "unknown")
                or t["label_basis"] != "generator_ground_truth_only"
                or observed < completion[episode]
                or matures < observed + timedelta(hours=24)
                or not isinstance(ids, list) or not ids):
            raise ValueError("invalid episode truth or maturity")
        episodes.add(episode)
        for key in ids:
            _uuid(key)
            if (key in assigned or key not in rows or rows[key]["episode_id"] != episode
                    or source[key][ROLES[scenario]] != subject):
                raise ValueError("duplicate, orphan or wrong-subject truth target")
            state = label if observed <= cutoff and matures <= cutoff else "unknown"
            assigned[key] = (state, scenario)
    ledger = []
    for key in sorted(rows):
        label, scenario = assigned.get(key, ("unknown", None))
        ledger.append(dict(event_id=key, episode_id=rows[key]["episode_id"],
                           label=label, scenario_id=scenario))
    counts = {label: sum(r["label"] == label for r in ledger)
              for label in ("confirmed_fraud", "confirmed_legitimate", "unknown")}
    result = dict(version="public-truth-ledger/1", split=split, generator_version=version,
                  frozen_sha256=expected_frozen_sha, manifest_sha256=expected_manifest_sha,
                  as_of=cutoff.isoformat(), eligible=len(ledger), counts=counts, rows=ledger,
                  scope="protected public fixture plumbing only; no fit")
    raw = canonical(result)
    return raw, digest(raw)
