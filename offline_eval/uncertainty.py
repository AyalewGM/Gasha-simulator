"""Protected public matched-pair bootstrap: fixed selections, never reranking.

Only aggregate diagnostics leave this function. A supplied digest is not
independent attestation; this module does not authorize fitting or publication.
"""
import random
from collections import defaultdict

from .budget import ARMS, _bound, account_budget
from .contract import _object, _uuid
from .freeze_v2 import _hex, _rows, canonical, digest
from .truth_v2 import FAMILIES

VERSION = "offline-mixed-public-2.3.0"
STRATUM_FIELDS = {"tenant_id", "dataset_id", "episode_id", "stratum", "pair_id"}
STRATA = {"exact_indicator_match", "overlap"}


def _interval(values):
    # Conservative order-statistic endpoints; a constant bootstrap statistic
    # is insufficient to infer population uncertainty in this public design.
    if not values or min(values) == max(values):
        return None
    ordered = sorted(values)
    n = len(ordered) - 1
    return [ordered[n // 40], ordered[(39*n + 39)//40]]


def account_uncertainty(frozen, frozen_sha, ranking, ranking_sha, ledger,
                        ledger_sha, manifest, manifest_sha, strata,
                        *, seed=1701, replicates=1000):
    """Bootstrap paired differences conditional on the original frozen ranking.

    One linked fraud/control pair is one resampling unit; background groups
    form their own stratum. Whole units (including unknown context) are
    resampled within strata, with a common draw for both arms. The original
    equal-K selection is fixed; replicate alert counts may differ. This
    estimates neither reranked equal-K lift nor population/Bank uncertainty.
    """
    if (type(seed) is not int or not 0 <= seed < 2**63
            or type(replicates) is not int or not 200 <= replicates <= 2000):
        raise ValueError("invalid public bootstrap configuration")
    f, r, t = (_bound(raw, sha) for raw, sha in
               ((frozen, frozen_sha), (ranking, ranking_sha), (ledger, ledger_sha)))
    account_budget(ranking, ranking_sha, ledger, ledger_sha)
    if (f["version"] != "v2-pretruth-freeze/3"
            or f["scope"] != "public fixture plumbing only; no fit"
            or r["split"] != "test" or r["frozen_sha256"] != frozen_sha):
        raise ValueError("only bound public held-out test supported")
    c = next(x for x in f["cohorts"] if x["split"] == "test")
    if (type(manifest) is not bytes or len(manifest) > 65536
            or digest(manifest) != _hex(manifest_sha)
            or c["manifest_sha256"] != manifest_sha
            or r["manifest_sha256"] != manifest_sha):
        raise ValueError("unbound protected manifest")
    m = _bound(manifest, manifest_sha)
    if (m["generator_version"] != VERSION or c["generator_version"] != VERSION
            or t["generator_version"] != VERSION or m["split"] != "test"
            or m["source_sha"] != f["source_sha"]
            or m["dataset_id"] != c["dataset_id"]
            or m["tenant_id"] != "synthetic-lab"
            or m["data_class"] != "fictional_synthetic_only"):
        raise ValueError("unsupported protected regime")
    if digest(canonical(dict(dataset_id=m["dataset_id"], files=m["files"]))) != m["dataset_digest"]:
        raise ValueError("dataset digest mismatch")

    rows = {x["event_id"]: x for x in t["rows"]}
    episodes, group_owner, seen = defaultdict(list), {}, set()
    for row in c["rows"]:
        event, episode, group = (_uuid(row[k]) for k in ("event_id", "episode_id", "group_id"))
        if event in seen or event not in rows or rows[event]["episode_id"] != episode:
            raise ValueError("frozen/ledger group mismatch")
        seen.add(event)
        if group_owner.setdefault(group, episode) != episode:
            raise ValueError("shared group across episodes")
        episodes[episode].append((event, group))
    if seen != rows.keys() or any(len({g for _,g in es}) != 1 for es in episodes.values()):
        raise ValueError("incomplete universe or multiple groups per episode")

    targets = {}
    for episode, members in episodes.items():
        marked = [rows[event] for event,_ in members if rows[event]["scenario_id"] is not None]
        if marked:
            if len(marked) != 1 or marked[0]["scenario_id"] not in FAMILIES[VERSION]:
                raise ValueError("invalid scenario target")
            targets[episode] = marked[0]
        elif any(rows[event]["label"] != "unknown" for event,_ in members):
            raise ValueError("unattributed known label")

    pairs, covered = defaultdict(list), set()
    for row in _rows(strata, m["files"]["strata.jsonl"]):
        row = _object(row, STRATUM_FIELDS)
        episode, pair = _uuid(row["episode_id"]), _uuid(row["pair_id"])
        if (row["tenant_id"] != "synthetic-lab" or row["dataset_id"] != m["dataset_id"]
                or row["stratum"] not in STRATA or episode not in targets or episode in covered):
            raise ValueError("invalid protected pair membership")
        covered.add(episode)
        pairs[pair].append((episode, targets[episode]["scenario_id"], row["stratum"]))
    if covered != targets.keys():
        raise ValueError("missing protected pair membership")

    a, b = (set(r["arms"][arm]["selected"]) for arm in ARMS)

    def contribution(members):
        # (fraud count, legitimate count, fraud-hit delta, FP delta,
        #  total events, selected delta, unknown-selected delta).
        out = [0]*7
        for episode in members:
            for event,_ in episodes[episode]:
                label = rows[event]["label"]
                delta = int(event in b) - int(event in a)
                out[4] += 1
                out[5] += delta
                if label == "confirmed_fraud":
                    out[0] += 1
                    out[2] += delta
                elif label == "confirmed_legitimate":
                    out[1] += 1
                    out[3] += delta
                else:
                    out[6] += delta
        return tuple(out)

    units = defaultdict(list)
    immature = False
    for pair in sorted(pairs):
        members = pairs[pair]
        if len(members) != 2 or len({(f,s) for _,f,s in members}) != 1:
            raise ValueError("pair must link exactly two same-family same-stratum groups")
        ids = [e for e,_,_ in members]
        labels = {targets[e]["label"] for e in ids}
        if "unknown" in labels:
            immature = True
        elif labels != {"confirmed_fraud", "confirmed_legitimate"}:
            raise ValueError("pair lacks opposite mature labels")
        _, family, stratum = members[0]
        units[(family,stratum)].append(contribution(ids))
    for episode in sorted(episodes.keys() - covered):
        units[("background","unlabeled")].append(contribution([episode]))

    # Require both declared strata for each family and a distinct background
    # stratum in this pinned joint regime. Do not silently pool small strata.
    required = {(family,s) for family in FAMILIES[VERSION] for s in STRATA}
    required.add(("background","unlabeled"))
    counts = {"/".join(key): len(units[key]) for key in sorted(units)}
    supported = set(units) == required and all(len(v) >= 2 for v in units.values()) and not immature
    all_units = [u for key in sorted(units) for u in units[key]]
    def metrics(total):
        p,n,dp,dn,events,alerts,unknown = total
        return (dp/p if p else None, dn/n if n else None,
                alerts/events if events else None, unknown/events if events else None)
    names = ("known_recall_delta", "known_fpr_delta", "alert_rate_delta",
             "unknown_alert_rate_delta")
    observed = metrics([sum(x[i] for x in all_units) for i in range(7)])
    draws = [[] for _ in names]
    if supported:
        rng = random.Random(seed)
        for _ in range(replicates):
            total = [0]*7
            for key in sorted(units):
                pool = units[key]
                for _ in pool:
                    unit = pool[rng.randrange(len(pool))]
                    for i,v in enumerate(unit):
                        total[i] += v
            for values,value in zip(draws,metrics(total)):
                if value is not None:
                    values.append(value)
    reports = {}
    for name, point, values in zip(names, observed, draws):
        interval = _interval(values) if len(values) == replicates else None
        reports[name] = dict(observed=point, interval=interval,
                             status="PUBLIC_CONDITIONAL_DIAGNOSTIC" if interval is not None else "NOT_EVALUABLE")
    result = dict(version="public-matched-fixed-selection-bootstrap/1",
                  frozen_sha256=frozen_sha, ranking_sha256=ranking_sha,
                  ledger_sha256=ledger_sha, manifest_sha256=manifest_sha,
                  strata_sha256=digest(strata), units_by_stratum=counts,
                  units_total=len(all_units), seed=seed, replicates=replicates,
                  original_budget=r["budget"], nominal_percentile_level=0.95,
                  support_status="SUPPORTED_PUBLIC_DESIGN" if supported else "NOT_EVALUABLE",
                  estimand="candidate minus baseline fixed-selection rates; no reranking or replicate equal budget",
                  scope="public fixture conditional resampling only; no population inference or fit",
                  metrics=reports)
    raw = canonical(result)
    return raw, digest(raw)
