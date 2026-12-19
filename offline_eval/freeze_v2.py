"""V2 APP-01 pre-truth feature/split freeze (offline fictional plumbing only).

The caller supplies bytes from an isolated lab runner and independently bound
manifest digests. This module does not open files or accept truth bytes.
It does not establish filesystem isolation, source attestation or fit readiness.
"""
from collections import defaultdict
from datetime import timedelta
from hashlib import sha256
import json
import re
from uuid import UUID

from .contract import _json, _object, _time, _uuid

SPLITS = ("train", "validation", "test")
FEATURES = ("amount_minor", "account_prior_count_1h", "account_pair_prior_count",
            "account_observed_history_count")
EVENT = {"tenant_id", "dataset_id", "event_id", "event_type", "event_time",
         "available_at", "channel", "debit_customer_id", "debit_account_id",
         "credit_account_id", "amount_minor", "currency", "status",
         "reversal_of", "device_id", "session_id"}
GROUP = {"tenant_id", "dataset_id", "episode_id", "group_id", "event_ids",
         "entity_ids"}
IDENTITIES = ("debit_customer_id", "debit_account_id", "credit_account_id",
              "device_id", "session_id")


def canonical(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"),
                       ensure_ascii=True, allow_nan=False) + "\n").encode("ascii")


def digest(raw):
    return sha256(raw).hexdigest()


def _hex(value, n=64):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{%d}" % n, value):
        raise ValueError("invalid digest")
    return value


def _rows(raw, meta):
    _object(meta, {"sha256", "rows"})
    if (type(raw) is not bytes or len(raw) > 32_000_000
            or type(meta["rows"]) is not int or not 1 <= meta["rows"] <= 10000
            or digest(raw) != _hex(meta["sha256"])):
        raise ValueError("invalid or unbound input bytes")
    lines = raw.splitlines()
    if len(lines) != meta["rows"]:
        raise ValueError("row count mismatch")
    return [_json(line) for line in lines]


def _ids(items):
    if not isinstance(items, list) or not items:
        raise ValueError("expected nonempty identities")
    result = {_uuid(item) for item in items}
    if len(result) != len(items):
        raise ValueError("duplicate identity")
    return result


PUBLIC_VERSIONS = {
    "offline-mixed-public-2.3.0": {"events.jsonl", "groups.jsonl", "truth.jsonl",
                                  "profiles.jsonl", "strata.jsonl", "journeys.jsonl"},
    "offline-episode-2.0.0": {"events.jsonl", "groups.jsonl", "truth.jsonl", "profiles.jsonl"},
    "offline-flow-public-2.2.0": {"events.jsonl", "groups.jsonl", "truth.jsonl",
                                  "profiles.jsonl", "strata.jsonl"},
    "offline-overlap-public-2.1.0": {"events.jsonl", "groups.jsonl", "truth.jsonl",
                                     "profiles.jsonl", "strata.jsonl"},
}
PROJECTION = {"version", "schema", "generator_version", "scenario_version", "data_class",
              "tenant_id", "split", "source_sha", "dataset_id", "manifest_sha256",
              "observation_window", "truth_join_not_before", "currency_minor_units",
              "files"}


def project_public_manifests(manifests, expected_manifest_digests, expected_source_sha):
    """Runner-side public fixture adapter. Never run in a feature identity.

    Full manifests and seeds remain with the caller. This is format plumbing,
    not proof of isolated identities, private randomness or authorized origin.
    The caller must independently bind the output projection digests.
    """
    _hex(expected_source_sha, 40)
    if set(manifests) != set(SPLITS) or set(expected_manifest_digests) != set(SPLITS):
        raise ValueError("three explicit cohorts required")
    seeds, datasets = set(), set()
    projected = {}
    suite_version = None
    for split in SPLITS:
        raw, expected = manifests[split], _hex(expected_manifest_digests[split])
        if type(raw) is not bytes or len(raw) > 65536 or digest(raw) != expected:
            raise ValueError("unbound manifest")
        m = _json(raw)
        version = m["generator_version"]
        if (version not in PUBLIC_VERSIONS or
                (m["schema"], m["scenario_version"], m["data_class"], m["tenant_id"],
                 m["split"], m["source_sha"]) != (
                     "fictional-episode-events/2.0", "po-198-2026-11-29",
                     "fictional_synthetic_only", "synthetic-lab", split, expected_source_sha)):
            raise ValueError("unsupported fixture identity")
        if suite_version is not None and version != suite_version:
            raise ValueError("mixed suite regime")
        suite_version = version
        dataset, seed = _hex(m["dataset_id"]), m["seed"]
        if (type(seed) is not int or not 0 <= seed < 2**63
                or seed in seeds or dataset in datasets):
            raise ValueError("seed/dataset overlap")
        seeds.add(seed)
        datasets.add(dataset)
        files = _object(m["files"], PUBLIC_VERSIONS[version])
        if digest(canonical(dict(dataset_id=dataset, files=files))) != m["dataset_digest"]:
            raise ValueError("dataset digest mismatch")
        projection = {k: m[k] for k in PROJECTION - {"version", "manifest_sha256", "files"}}
        projection.update(version="public-feature-projection/1", manifest_sha256=expected,
                          files={name: files[name] for name in ("events.jsonl", "groups.jsonl")})
        # No extra nested keys in the visible metadata.
        _object(projection["observation_window"], {"start", "end_exclusive"})
        if projection["currency_minor_units"] != {"USD": 2}:
            raise ValueError("unsupported currency")
        for meta in projection["files"].values():
            _object(meta, {"sha256", "rows"})
            _hex(meta["sha256"])
            if type(meta["rows"]) is not int or not 1 <= meta["rows"] <= 10000:
                raise ValueError("invalid projection row count")
        projected[split] = canonical(projection)
    return projected


def freeze(cohorts, expected_manifest_digests, expected_source_sha):
    """Legacy PUBLIC fixture convenience wrapper; not an isolated feature API.

    Only for author tests; full manifests are in the same process. No fitting.
    """
    projections = project_public_manifests(
        {split: parts[0] for split, parts in cohorts.items()},
        expected_manifest_digests, expected_source_sha)
    projected = {split: (projections[split], parts[1], parts[2])
                 for split, parts in cohorts.items()}
    return _freeze_projected(projected, {s: digest(p) for s, p in projections.items()},
                             expected_source_sha, None)


def freeze_projected(cohorts, expected_projection_digests, expected_source_sha,
                     evaluator_source_sha):
    """Feature-only API: projection/event/group bytes, never full manifests.

    Expected projection digests and both source SHAs are supplied independently
    by the runner. The public fixture remains reconstructible and not fit-ready.
    """
    _hex(evaluator_source_sha, 40)
    return _freeze_projected(cohorts, expected_projection_digests,
                             expected_source_sha, evaluator_source_sha)


def _freeze_projected(cohorts, expected_projection_digests, expected_source_sha,
                      evaluator_source_sha):
    _hex(expected_source_sha, 40)
    if set(cohorts) != set(SPLITS) or set(expected_projection_digests) != set(SPLITS):
        raise ValueError("three explicit cohorts required")
    used_datasets = set()
    used_events, used_groups, used_episodes, used_entities = set(), set(), set(), set()
    previous_end = None
    suite_version = None
    result = []
    for split in SPLITS:
        projection, event_raw, group_raw = cohorts[split]
        expected = _hex(expected_projection_digests[split])
        if (type(projection) is not bytes or len(projection) > 65536
                or digest(projection) != expected):
            raise ValueError("unbound projection")
        m = _object(_json(projection), PROJECTION)
        if (m["version"], m["schema"], m["scenario_version"], m["data_class"],
            m["tenant_id"], m["split"], m["source_sha"]) != (
                "public-feature-projection/1", "fictional-episode-events/2.0",
                "po-198-2026-11-29", "fictional_synthetic_only", "synthetic-lab",
                split, expected_source_sha) or m["generator_version"] not in PUBLIC_VERSIONS:
            raise ValueError("unsupported projection identity")
        if suite_version is not None and m["generator_version"] != suite_version:
            raise ValueError("mixed suite regime")
        suite_version = m["generator_version"]
        dataset = _hex(m["dataset_id"])
        manifest_sha = _hex(m["manifest_sha256"])
        if dataset in used_datasets:
            raise ValueError("dataset overlap")
        used_datasets.add(dataset)
        files = _object(m["files"], {"events.jsonl", "groups.jsonl"})
        window = _object(m["observation_window"], {"start", "end_exclusive"})
        start, end = _time(window["start"]), _time(window["end_exclusive"])
        if (not start < end or (previous_end is not None and start < previous_end)
                or _time(m["truth_join_not_before"]) < end
                or m["currency_minor_units"] != {"USD": 2}):
            raise ValueError("invalid chronological cutoff or currency")
        previous_end = end
        events = {}
        for row in _rows(event_raw, files["events.jsonl"]):
            e = _object(row, EVENT)
            key = _uuid(e["event_id"])
            occurred, available = _time(e["event_time"]), _time(e["available_at"])
            if (e["tenant_id"] != "synthetic-lab" or e["dataset_id"] != dataset
                    or e["event_type"] != "payment" or e["status"] != "settled"
                    or e["reversal_of"] is not None or e["currency"] != "USD"
                    or e["channel"] not in ("mobile", "internet", "branch")
                    or type(e["amount_minor"]) is not int
                    or not 0 < e["amount_minor"] <= 2**63 - 1
                    or not start <= occurred <= available < end or key in used_events):
                raise ValueError("unsupported or duplicate event")
            entities = {_uuid(e[name]) for name in IDENTITIES}
            if suite_version == "offline-mixed-public-2.3.0":
                # Replay requires canonical UTC payment timestamps and UUIDv5
                # identities, in addition to distinct debit/credit accounts.
                if any(UUID(e[name]).version != 5 for name in ("event_id", *IDENTITIES)):
                    raise ValueError("non-v5 payment identity in mixed fixture")
                if (occurred.isoformat() != e["event_time"]
                        or available.isoformat() != e["available_at"]):
                    raise ValueError("noncanonical payment timestamp in mixed fixture")
                if e["debit_account_id"] == e["credit_account_id"]:
                    raise ValueError("same debit and credit account in mixed fixture")
            used_events.add(key)
            events[key] = (e, occurred, available, entities)
        assignments = {}
        cohort_entities = set()
        entity_group = {}
        for row in _rows(group_raw, files["groups.jsonl"]):
            g = _object(row, GROUP)
            episode, group = _uuid(g["episode_id"]), _uuid(g["group_id"])
            ids, entities = _ids(g["event_ids"]), _ids(g["entity_ids"])
            if (g["tenant_id"] != "synthetic-lab" or g["dataset_id"] != dataset
                    or episode in used_episodes or group in used_groups
                    or not ids <= events.keys() or ids & assignments.keys()
                    or entities & used_entities):
                raise ValueError("cross-cohort or duplicate group identity")
            actual = set().union(*(events[key][3] for key in ids))
            # Directional suites declare the full persistent group, including
            # credit-only parties' customer/device/session IDs not present in
            # payment rows. All observed identities must belong to the group;
            # every declared identity (including dormant ones) remains subject
            # to group and cross-cohort isolation. None become predictors.
            full_group = suite_version in ("offline-flow-public-2.2.0",
                                           "offline-mixed-public-2.3.0")
            if not actual <= entities or (not full_group and entities != actual):
                raise ValueError("group entities do not reconcile to events")
            for entity in entities:
                if entity in entity_group and entity_group[entity] != group:
                    raise ValueError("linked entity split into different groups")
                entity_group[entity] = group
            used_episodes.add(episode)
            used_groups.add(group)
            cohort_entities.update(entities)
            assignments.update({key: (episode, group) for key in ids})
        if assignments.keys() != events.keys():
            raise ValueError("unassigned events")
        used_entities.update(cohort_entities)
        # Bounded reference implementation. Availability AND occurrence must
        # strictly precede the target cutoffs; neither ties nor late arrivals
        # can influence the earlier prediction. No truth or profile reads.
        history = defaultdict(list)
        rows = []
        for key, (e, occurred, available, _) in sorted(
                events.items(), key=lambda item: (item[1][2], item[0])):
            account = e["debit_account_id"]
            past = [(p, t) for p, t, a in history[account]
                    if t < occurred and a < available]
            values = [e["amount_minor"],
                      sum(t >= occurred - timedelta(hours=1) for p, t in past),
                      sum(p == e["credit_account_id"] for p, t in past),
                      len(past)]
            episode, group = assignments[key]
            rows.append(dict(event_id=key, episode_id=episode, group_id=group,
                             event_time=e["event_time"], available_at=e["available_at"],
                             values=values))
            history[account].append((e["credit_account_id"], occurred, available))
        result.append(dict(split=split, dataset_id=dataset,
                           generator_version=suite_version,
                           manifest_sha256=manifest_sha, projection_sha256=expected,
                           cutoff=end.isoformat(), truth_join_not_before=m["truth_join_not_before"],
                           rows=rows))
    frozen = canonical(dict(version="v2-pretruth-freeze/3", source_sha=expected_source_sha,
                            evaluator_source_sha=evaluator_source_sha,
                            feature_names=FEATURES, cohorts=result,
                            scope="public fixture plumbing only; no fit"))
    return frozen, digest(frozen)
