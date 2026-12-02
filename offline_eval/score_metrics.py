"""Bounded protected-runner metrics for frozen public fixture scores.

No estimator, fitting, threshold optimization or bank-performance claim.
"""
import math

from .budget import ARMS, LABELS, _bound, _ratio, account_budget
from .freeze_v2 import canonical, digest


def _known_summary(scores, labels, probabilities):
    known = [(scores[k], int(label == LABELS[0]))
             for k, label in labels.items() if label != "unknown"]
    positives = sum(y for _, y in known)
    negatives = len(known) - positives
    # Tie-group average precision: no identifier-dependent ranking within a tie.
    blocks = {}
    for score, y in known:
        pos, n = blocks.get(score, (0, 0))
        blocks[score] = pos + y, n + 1
    ap = None
    if positives and negatives:
        tp = seen = 0
        ap = 0.0
        for score in sorted(blocks, reverse=True):
            pos, n = blocks[score]
            tp += pos
            seen += n
            ap += (pos / positives) * (tp / seen)
    out = dict(mature_positives=positives, mature_negatives=negatives,
               unknown=len(labels)-len(known),
               average_precision_known=ap,
               known_cohort_prevalence=_ratio(positives, len(known)),
               constant_score_reference_ap=_ratio(positives, len(known)) if positives and negatives else None,
               average_precision_convention="stepwise tie-group AP; null for single-class cohort",
               probability_summary=None)
    if probabilities:
        if any(not 0 <= score <= 1 for score in scores.values()):
            raise ValueError("probability scores must lie in [0,1]")
        # Fixed equal-width bins; 1.0 belongs to the final bin.
        bins = [[] for _ in range(10)]
        for score, y in known:
            bins[min(9, int(score*10))].append((score, y))
        rows = [dict(lower=i/10, upper=(i+1)/10, count=len(items),
                     mean_prediction=_ratio(sum(s for s,_ in items),len(items)),
                     observed_rate=_ratio(sum(y for _,y in items),len(items)))
                for i, items in enumerate(bins)]
        ece = _ratio(sum(r["count"]*abs(r["mean_prediction"]-r["observed_rate"])
                         for r in rows if r["count"]),len(known))
        out["probability_summary"] = dict(
            brier_known=_ratio(sum((s-y)**2 for s,y in known),len(known)),
            ece_known=ece, bins=rows,
            scope="mature known cohort only; not population calibration")
    return out


def account_scores(ranking, expected_ranking_sha, ledger, expected_ledger_sha,
                   scores, probability_arms=()):
    """Verify pre-truth score digests, then describe only mature known labels.

    Probability semantics must be explicitly declared, not inferred from range.
    Such a declaration is not proof of calibrated or authorized probabilities.
    """
    account_budget(ranking, expected_ranking_sha, ledger, expected_ledger_sha)
    r = _bound(ranking, expected_ranking_sha)
    t = _bound(ledger, expected_ledger_sha)
    labels = {row["event_id"]:row["label"] for row in t["rows"]}
    if (set(scores) != set(ARMS) or not set(probability_arms) <= set(ARMS)):
        raise ValueError("invalid score arms")
    arms = {}
    for name in ARMS:
        arm = scores[name]
        if (set(arm) != labels.keys() or any(type(v) not in (int,float) or not math.isfinite(v)
                                             for v in arm.values())
                or digest(canonical(arm)) != r["arms"][name]["score_sha256"]):
            raise ValueError("scores do not match frozen digest or universe")
        # A score digest alone does not prove that the selected IDs or
        # boundary metadata were derived from those scores. Reconstruct the
        # declared deterministic ranking before combining score and budget
        # metrics, including the whole tied block and its allocated slots.
        ranked = r["arms"][name]
        k = r["budget"]
        if (type(k) is not int or not 0 <= k <= len(arm)
                or r["tie_policy"] != "descending score then ascending event UUID"):
            raise ValueError("invalid frozen ranking policy")
        expected = sorted(arm, key=lambda key: (-arm[key], key))[:k]
        boundary = arm[expected[-1]] if expected else None
        tied = sorted(key for key, score in arm.items()
                      if boundary is not None and score == boundary)
        if (ranked["selected"] != expected
                or ranked["boundary_ties"] != tied
                or ranked["boundary_selected"] != len(set(expected) & set(tied))):
            raise ValueError("frozen ranking disagrees with score order or boundary")
        arms[name] = _known_summary(arm, labels, name in probability_arms)
    raw = canonical(dict(version="public-known-score-accounting/1",
                         ranking_sha256=expected_ranking_sha,
                         truth_sha256=expected_ledger_sha, arms=arms,
                         scope="public fixture accounting only; no fit or bank metrics"))
    return raw, digest(raw)
