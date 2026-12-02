"""Public-only pre-truth metric plan and validation-selected operating points.

The external runner must authenticate every expected digest and enforce access
order. This is arithmetic/contract scaffolding, not a restricted benchmark.
"""
from .budget import ARMS, LABELS, _bound, _ratio
from .contract import _time
from .freeze_v2 import SPLITS, _hex, canonical, digest
from .score_metrics import account_scores

SCOPE = "public fixture accounting only; no fit or bank metrics"


def freeze_metric_plan(frozen, expected_frozen_sha, config_shas,
                       probability_arms, max_fpr_bps, cutoffs):
    f = _bound(frozen, expected_frozen_sha)
    if (f["version"] != "v2-pretruth-freeze/3"
            or f["scope"] != "public fixture plumbing only; no fit"
            or [c["split"] for c in f["cohorts"]] != list(SPLITS)
            or set(config_shas) != set(ARMS) or set(cutoffs) != set(SPLITS)
            or len(set(probability_arms)) != len(probability_arms)
            or not set(probability_arms) <= set(ARMS)
            or type(max_fpr_bps) is not int or not 0 <= max_fpr_bps <= 10000):
        raise ValueError("invalid public metric plan")
    for value in config_shas.values():
        _hex(value)
    times = {s: _time(cutoffs[s]) for s in SPLITS}
    for i, cohort in enumerate(f["cohorts"]):
        split = cohort["split"]
        if times[split] < _time(cohort["truth_join_not_before"]):
            raise ValueError("premature truth cutoff")
        if i < 2:
            next_start = min(_time(row["event_time"])
                             for row in f["cohorts"][i+1]["rows"])
            if times[split] > next_start:
                raise ValueError("learning cutoff exceeds next cohort start")
    raw = canonical(dict(version="public-metric-plan/1", scope=SCOPE,
                         frozen_sha256=expected_frozen_sha, config_shas=config_shas,
                         probability_arms=sorted(probability_arms),
                         max_fpr_bps=max_fpr_bps,
                         cutoffs={s: times[s].isoformat() for s in SPLITS},
                         selection_policy="lowest feasible whole-score threshold on validation known labels"))
    return raw, digest(raw)


def _verified(plan, expected_plan_sha, split, ranking, rank_sha, ledger,
              ledger_sha, scores):
    p = _bound(plan, expected_plan_sha)
    r, t = _bound(ranking, rank_sha), _bound(ledger, ledger_sha)
    if (p["version"] != "public-metric-plan/1" or p["scope"] != SCOPE
            or r["split"] != split or t["split"] != split
            or r["frozen_sha256"] != p["frozen_sha256"]
            or _time(t["as_of"]) != _time(p["cutoffs"][split])):
        raise ValueError("plan, split or label cutoff mismatch")
    metrics, metrics_sha = account_scores(
        ranking, rank_sha, ledger, ledger_sha, scores, p["probability_arms"])
    return p, {row["event_id"]: row["label"] for row in t["rows"]}, metrics_sha


def _counts(scores, labels, threshold, status):
    pos = sum(y == LABELS[0] for y in labels.values())
    neg = sum(y == LABELS[1] for y in labels.values())
    if status == "NOT_EVALUABLE":
        return dict(status=status, known_positives=pos, known_negatives=neg,
                    recall_known=None, fpr_known=None, selected=None)
    selected = [k for k, score in scores.items()
                if threshold is not None and score >= threshold]
    tp = sum(labels[k] == LABELS[0] for k in selected)
    fp = sum(labels[k] == LABELS[1] for k in selected)
    unknown = len(selected)-tp-fp
    return dict(status=status, known_positives=pos, known_negatives=neg,
                tp=tp, fp=fp, fn=pos-tp, tn=neg-fp,
                recall_known=_ratio(tp,pos), fpr_known=_ratio(fp,neg),
                selected=len(selected), unknown_selected=unknown)


def _resolution(counts, cap):
    """Finite known-negative resolution, not inferential or operational FPR."""
    n = counts["known_negatives"]
    return dict(max_fpr_bps=cap, known_negative_denominator=n,
                attainable_false_positives=cap*n//10000 if n else None,
                one_false_positive_rate=_ratio(1,n),
                inferential_compliance="NOT_EVALUABLE",
                inferential_reason="selected fictional known labels; independent representative negatives not established")


def _selection_kind(choice):
    if choice["status"] == "NOT_EVALUABLE":
        return "NOT_EVALUABLE"
    return "NO_ALERT_THRESHOLD" if choice["threshold"] is None else "NONEMPTY_VALIDATION_SELECTION"


def _select(scores, labels, max_fpr_bps):
    pos = sum(y == LABELS[0] for y in labels.values())
    neg = sum(y == LABELS[1] for y in labels.values())
    if not pos or not neg:
        return dict(status="NOT_EVALUABLE", threshold=None)
    blocks = {}
    for key, score in scores.items():
        blocks[score] = blocks.get(score, 0) + (labels[key] == LABELS[1])
    fp = 0
    chosen = None
    # Whole tied blocks, no arbitrary tie-splitting. Integer cap arithmetic.
    for score in sorted(blocks, reverse=True):
        fp += blocks[score]
        if fp * 10000 > max_fpr_bps * neg:
            break
        chosen = score
    return dict(status="SELECTED", threshold=chosen)


def select_validation(plan, expected_plan_sha, ranking, rank_sha, ledger,
                      ledger_sha, scores):
    p, labels, metrics_sha = _verified(plan, expected_plan_sha, "validation",
                                      ranking, rank_sha, ledger, ledger_sha, scores)
    arms = {}
    for name in ARMS:
        choice = _select(scores[name], labels, p["max_fpr_bps"])
        counts = _counts(scores[name], labels, choice["threshold"], choice["status"])
        arms[name] = dict(**choice, validation_counts=counts,
                          threshold_kind=_selection_kind(choice),
                          validation_fpr_resolution=_resolution(counts, p["max_fpr_bps"]))
    raw = canonical(dict(version="public-validation-operating-point/2", scope=SCOPE,
                         plan_sha256=expected_plan_sha, validation_ranking_sha256=rank_sha,
                         validation_ledger_sha256=ledger_sha,
                         validation_score_metrics_sha256=metrics_sha, arms=arms))
    return raw, digest(raw)


def evaluate_test(plan, expected_plan_sha, selection, selection_sha,
                  ranking, rank_sha, ledger, ledger_sha, scores):
    p, labels, metrics_sha = _verified(plan, expected_plan_sha, "test",
                                      ranking, rank_sha, ledger, ledger_sha, scores)
    v = _bound(selection, selection_sha)
    if (v["version"] != "public-validation-operating-point/2" or v["scope"] != SCOPE
            or v["plan_sha256"] != expected_plan_sha or set(v["arms"]) != set(ARMS)):
        raise ValueError("selection/plan mismatch")
    arms = {}
    for name in ARMS:
        choice = v["arms"][name]
        if choice["status"] not in ("SELECTED", "NOT_EVALUABLE"):
            raise ValueError("invalid selection status")
        counts = _counts(scores[name], labels, choice["threshold"], choice["status"])
        rate = counts["fpr_known"]
        # Test FPR is observed, not constrained or silently reoptimized.
        arms[name] = dict(threshold=choice["threshold"], counts=counts,
                          threshold_kind=_selection_kind(choice),
                          test_fpr_resolution=_resolution(counts, p["max_fpr_bps"]),
                          test_fpr_within_validation_cap=None if rate is None else
                          counts["fp"] * 10000 <= p["max_fpr_bps"] * counts["known_negatives"])
    raw = canonical(dict(version="public-fixed-fpr-test/2", scope=SCOPE,
                         comparator_scope="validation-selected empirical known-label FPR; not equal alert budget",
                         test_selected_difference=(arms["candidate"]["counts"]["selected"] -
                                                   arms["baseline"]["counts"]["selected"]
                                                   if all(arms[a]["counts"]["selected"] is not None for a in ARMS)
                                                   else None),
                         plan_sha256=expected_plan_sha, selection_sha256=selection_sha,
                         test_ranking_sha256=rank_sha, test_ledger_sha256=ledger_sha,
                         test_score_metrics_sha256=metrics_sha, arms=arms))
    return raw, digest(raw)
