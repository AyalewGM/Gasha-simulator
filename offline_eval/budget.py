"""Protected public-fixture equal-budget accounting; no fitting or bank metrics."""
import math

from .contract import _json, _uuid
from .freeze_v2 import SPLITS, _hex, canonical, digest

ARMS = ("baseline", "candidate")
LABELS = ("confirmed_fraud", "confirmed_legitimate", "unknown")


def _bound(raw, expected):
    if type(raw) is not bytes or len(raw) > 32_000_000 or digest(raw) != _hex(expected):
        raise ValueError("unbound artifact")
    return _json(raw)


def freeze_budget(frozen, expected_frozen_sha, split, scores, budget):
    """Rank the entire shared universe before any truth is accepted.

    Supplied scores must cover every eligible event. IDs break exact score ties
    deterministically for this public control, never as predictors. No scores
    are computed here and no claim of production-rule identity is made.
    """
    f = _bound(frozen, expected_frozen_sha)
    if (f["version"] != "v2-pretruth-freeze/3"
            or f["scope"] != "public fixture plumbing only; no fit"
            or split not in SPLITS or set(scores) != set(ARMS)):
        raise ValueError("unsupported budget input")
    c = next(c for c in f["cohorts"] if c["split"] == split)
    ids = {_uuid(r["event_id"]) for r in c["rows"]}
    if len(ids) != len(c["rows"]) or type(budget) is not int or not 0 <= budget <= len(ids):
        raise ValueError("invalid budget/universe")
    arms = {}
    for name in ARMS:
        arm = scores[name]
        if set(arm) != ids or any(type(v) not in (int, float) or not math.isfinite(v)
                                  for v in arm.values()):
            raise ValueError("incomplete or invalid score coverage")
        ordered = sorted(ids, key=lambda k: (-arm[k], k))
        selected = ordered[:budget]
        boundary = arm[selected[-1]] if selected else None
        tied = sorted(k for k in ids if boundary is not None and arm[k] == boundary)
        arms[name] = dict(selected=selected, score_sha256=digest(canonical(arm)),
                          boundary_ties=tied, boundary_selected=len(set(selected) & set(tied)))
    raw = canonical(dict(version="public-equal-budget/1", split=split,
                         frozen_sha256=expected_frozen_sha,
                         manifest_sha256=c["manifest_sha256"],
                         universe_sha256=digest(canonical(sorted(ids))),
                         eligible=len(ids), budget=budget, arms=arms,
                         tie_policy="descending score then ascending event UUID",
                         scope="public fixture accounting only; no fit"))
    return raw, digest(raw)


def _ratio(n, d):
    return n / d if d else None


# PO #198: reporting-only mapping. Neither this mapping nor the protected
# truth ledger is available to ranking or feature construction.
FAMILY_UC = {"ATO-01": "UC-01", "ATO-02": "UC-01",
             "MM-01": "UC-02", "MM-02": "UC-02", "MM-03": "UC-02",
             "APP-01": "UC-03", "APP-02": "UC-03"}


def _target_slice(positives, negatives, unresolved, selections):
    """Confusion and paired deltas on mature targets at the original global K."""
    arms = {}
    for name in ARMS:
        selected = selections[name]
        tp, fp = len(positives & selected), len(negatives & selected)
        fn, tn = len(positives) - tp, len(negatives) - fp
        arms[name] = dict(tp=tp, fp=fp, tn=tn, fn=fn,
                          recall=_ratio(tp, len(positives)),
                          fpr=_ratio(fp, len(negatives)),
                          fnr=_ratio(fn, len(positives)),
                          conditional_known_precision=_ratio(tp, tp+fp),
                          f1=_ratio(2*tp, 2*tp+fp+fn))
    a, b = (selections[name] for name in ARMS)
    paired = {label: dict(both=len(ids & a & b),
                          baseline_only=len(ids & (a-b)),
                          candidate_only=len(ids & (b-a)),
                          neither=len(ids - (a | b)))
              for label, ids in ((LABELS[0], positives), (LABELS[1], negatives))}
    delta = {key: (arms["candidate"][key] - arms["baseline"][key]
                   if arms["candidate"][key] is not None and
                   arms["baseline"][key] is not None else None)
             for key in ("recall", "fpr", "fnr", "conditional_known_precision", "f1")}
    # These are descriptive paired point differences, not sampling inference.
    known = len(positives) + len(negatives)
    total = known + len(unresolved)
    return dict(declared_targets=total, unresolved_targets=len(unresolved),
                known_target_coverage=_ratio(known, total),
                mature_positives=len(positives), mature_negatives=len(negatives),
                arms=arms, paired=paired, candidate_minus_baseline=delta,
                uncertainty_status="NOT_EVALUABLE")


def _target_breakdown(rows, selections):
    families = {family: (set(), set(), set()) for family in FAMILY_UC}
    unknown_context = 0
    for event, row in rows.items():
        family, label = row["scenario_id"], row["label"]
        if family is None:
            if label != "unknown":
                raise ValueError("mature target missing protected scenario")
            unknown_context += 1
            continue
        if family not in FAMILY_UC:
            raise ValueError("unrecognized protected scenario")
        families[family][LABELS.index(label)].add(event)
    ucs = {uc: (set(), set(), set()) for uc in sorted(set(FAMILY_UC.values()))}
    for family, buckets in families.items():
        for dest, source in zip(ucs[FAMILY_UC[family]], buckets):
            dest.update(source)
    unknown_targets = sum(len(buckets[2]) for buckets in families.values())
    if unknown_targets + unknown_context != sum(r["label"] == "unknown" for r in rows.values()):
        raise ValueError("unknown target/context reconciliation failed")
    return dict(
        by_family={f: _target_slice(*ids, selections) for f, ids in families.items()},
        by_uc={uc: _target_slice(*ids, selections) for uc, ids in ucs.items()},
        unknown_targets=unknown_targets, unknown_context=unknown_context,
        scope="mature accuracy and declared target coverage; original global K; unknown/context workload global only",
        uncertainty_scope="descriptive paired differences only; subgroup intervals not computed")


def account_budget(ranking, expected_ranking_sha, ledger, expected_ledger_sha):
    """Join frozen selections to mature truth without changing alert budget."""
    r = _bound(ranking, expected_ranking_sha)
    t = _bound(ledger, expected_ledger_sha)
    if (r["version"] != "public-equal-budget/1"
            or r["scope"] != "public fixture accounting only; no fit"
            or t["version"] != "public-truth-ledger/1"
            or t["scope"] != "protected public fixture plumbing only; no fit"
            or any(r[k] != t[k] for k in ("split", "frozen_sha256", "manifest_sha256", "eligible"))):
        raise ValueError("ranking/truth mismatch")
    rows = {_uuid(x["event_id"]): x for x in t["rows"]}
    if (len(rows) != len(t["rows"]) or len(rows) != r["eligible"]
            or digest(canonical(sorted(rows))) != r["universe_sha256"]
            or any(x["label"] not in LABELS for x in rows.values())):
        raise ValueError("truth universe mismatch")
    counts = {label: sum(x["label"] == label for x in rows.values()) for label in LABELS}
    if counts != t["counts"]:
        raise ValueError("truth counts mismatch")
    k = r["budget"]
    arms, selected_by_arm = {}, {}
    for name in ARMS:
        arm = r["arms"][name]
        selected = set(arm["selected"])
        tied = set(arm["boundary_ties"])
        if (len(selected) != len(arm["selected"]) or len(selected) != k
                or not selected <= rows.keys() or not tied <= rows.keys()
                or len(tied) != len(arm["boundary_ties"])
                or len(selected & tied) != arm["boundary_selected"]):
            raise ValueError("invalid selected universe or ties")
        selected_by_arm[name] = selected
        tp, fp, u = (sum(rows[e]["label"] == label for e in selected) for label in LABELS)
        fn, tn = counts[LABELS[0]] - tp, counts[LABELS[1]] - fp
        # Tie sensitivity of positive count at the boundary, not an interval
        # for bank performance. All unknown selections still consume slots.
        boundary_slots = arm["boundary_selected"]
        tied_pos = sum(rows[e]["label"] == LABELS[0] for e in tied)
        fixed_pos = sum(rows[e]["label"] == LABELS[0] for e in selected - tied)
        families = {}
        for row in rows.values():
            family = row["scenario_id"]
            if family is None or row["label"] != LABELS[0]:
                continue
            item = families.setdefault(family, (set(), set()))
            episode = _uuid(row["episode_id"])
            item[0].add(episode)
            if row["event_id"] in selected:
                item[1].add(episode)
        arms[name] = dict(selected=k, tp=tp, fp=fp, tn=tn, fn=fn, unknown_selected=u,
                          known_label_coverage=_ratio(tp+fp, k),
                          conditional_known_precision=_ratio(tp, tp+fp),
                          possible_operational_precision=[_ratio(tp,k), _ratio(tp+u,k)],
                          recall=_ratio(tp,tp+fn), fpr=_ratio(fp,fp+tn),
                          fnr=_ratio(fn,tp+fn), f1=_ratio(2*tp,2*tp+fp+fn),
                          boundary_tie_count=len(tied), boundary_slots=boundary_slots,
                          tie_positive_count_range=[
                              fixed_pos+max(0,boundary_slots-(len(tied)-tied_pos)),
                              fixed_pos+min(boundary_slots,tied_pos)],
                          fraud_episodes_by_family={f: dict(eligible=len(all_e), detected=len(hit),
                                                           recall=_ratio(len(hit),len(all_e)))
                                                    for f,(all_e,hit) in families.items()})
    a,b = (selected_by_arm[name] for name in ARMS)
    paired = {label: dict(both=sum(rows[e]["label"] == label for e in a & b),
                          baseline_only=sum(rows[e]["label"] == label for e in a - b),
                          candidate_only=sum(rows[e]["label"] == label for e in b - a),
                          neither=sum(rows[e]["label"] == label for e in rows.keys() - (a | b)))
              for label in LABELS}
    # Shared unknowns cancel: the same event cannot resolve differently by arm.
    d = paired[LABELS[0]]["candidate_only"] - paired[LABELS[0]]["baseline_only"]
    uc, ub = paired["unknown"]["candidate_only"], paired["unknown"]["baseline_only"]
    raw = canonical(dict(version="public-budget-accounting/4", ranking_sha256=expected_ranking_sha,
                         truth_sha256=expected_ledger_sha, counts=counts, budget=k, arms=arms,
                         paired=paired, target_breakdown=_target_breakdown(rows, selected_by_arm),
                         mature_known_metric_scope="recall, fpr, fnr, f1 and conditional precision use mature known labels only",
                         candidate_minus_baseline_operational_precision_bounds=[
                             _ratio(d-ub,k), _ratio(d+uc,k)],
                         precision_bounds_kind="partial identification, not a confidence interval",
                         scope="public fixture accounting only; no fit or bank metrics"))
    return raw, digest(raw)
