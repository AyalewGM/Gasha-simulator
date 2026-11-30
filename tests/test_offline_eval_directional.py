"""Constructed directional controls and pinned public generator reconciliation."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from datetime import timedelta

from offline_eval.contract import _time
from offline_eval.directional import DIRECTIONAL_FEATURES, freeze_directional
from offline_eval.freeze_v2 import SPLITS, canonical, digest, project_public_manifests
from test_offline_eval_freeze_v2 import SHA, fixtures, uid
from test_offline_eval_budget import GENERATOR_SHA, MANIFESTS, SUITE_SHA


def projected(data, hashes, sha=SHA):
    p = project_public_manifests({s: data[s][0] for s in SPLITS}, hashes, sha)
    return ({s: (p[s], *data[s][1:]) for s in SPLITS},
            {s: digest(p[s]) for s in SPLITS})


def flow_fixture():
    def mutate(split, m, events, groups):
        i = SPLITS.index(split)
        b = 100 * (i + 1)
        start = _time(m["observation_window"]["start"])
        a, c = uid(b+11), uid(b+12)
        # Incoming at exact lower edge, late incoming, target outgoing,
        # same-receipt outgoing. The second and fourth are invisible to target.
        for e, (t, av, d, cr) in zip(events, (
                (0, 1, c, a), (3500, 3700, c, a),
                (3600, 3605, a, c), (3601, 3605, a, c))):
            e.update(event_time=(start+timedelta(seconds=t)).isoformat(),
                     available_at=(start+timedelta(seconds=av)).isoformat(),
                     debit_account_id=d, credit_account_id=cr)
    data, hashes = fixtures(mutate)
    for s, (raw, e, g) in data.items():
        m = json.loads(raw)
        m["generator_version"] = "offline-flow-public-2.2.0"
        m["files"]["strata.jsonl"] = dict(sha256="e"*64, rows=1)
        m["dataset_digest"] = digest(canonical(dict(dataset_id=m["dataset_id"],
                                                     files=m["files"])))
        raw = canonical(m)
        data[s] = raw, e, g
        hashes[s] = digest(raw)
    return projected(data, hashes)


class DirectionalTests(unittest.TestCase):
    def test_roles_edges_delay_and_ties(self):
        c, h = flow_fixture()
        raw, sha = freeze_directional(c, h, SHA, SHA)
        self.assertEqual((raw, sha), freeze_directional(c, h, SHA, SHA))
        self.assertEqual(sha, digest(raw))
        obj = json.loads(raw)
        self.assertEqual(obj["feature_names"], list(DIRECTIONAL_FEATURES))
        rows = {r["event_id"]:r["values"] for r in obj["cohorts"][0]["rows"]}
        self.assertEqual(rows[uid(100)], [None]*8)
        self.assertEqual(rows[uid(101)], [None]*8)
        self.assertEqual(rows[uid(102)], [1,100,0,0,0,0,0,0])
        self.assertEqual(rows[uid(103)], [0,0,0,0,0,0,0,0])

    def test_wrong_regime_and_corrupt_bytes(self):
        c, h = projected(*fixtures())
        with self.assertRaisesRegex(ValueError, "directional fixture regime"):
            freeze_directional(c, h, SHA, SHA)
        c, h = flow_fixture()
        p, e, g = c["test"]
        c["test"] = p, e+b" ", g
        with self.assertRaises(ValueError):
            freeze_directional(c, h, SHA, SHA)

    @unittest.skipUnless(os.environ.get("PUBLIC_GENERATOR_SHA"), "pinned generator required")
    def test_pinned_public_directional_reference(self):
        from gasha_simulator.mixed import generate_suite
        from offline_eval.freeze_v2 import freeze_projected
        self.assertEqual(os.environ["PUBLIC_GENERATOR_SHA"], GENERATOR_SHA)
        evaluator = os.environ["EVALUATOR_SOURCE_SHA"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/"fixture"
            generate_suite(root, (11,22,33), GENERATOR_SHA)
            self.assertEqual(digest((root/"suite.json").read_bytes()), SUITE_SHA)
            data = {s: tuple((root/s/name).read_bytes() for name in
                             ("manifest.json","events.jsonl","groups.jsonl")) for s in SPLITS}
            c,h = projected(data, MANIFESTS, GENERATOR_SHA)
            raw, sha = freeze_directional(c,h,GENERATOR_SHA,evaluator)
            obj = json.loads(raw)
            self.assertEqual(obj["base_frozen_sha256"],
                             freeze_projected(c,h,GENERATOR_SHA,evaluator)[1])
            self.assertEqual([len(x["rows"]) for x in obj["cohorts"]], [6000,2000,2000])
            # Independently scan immutable payment rows for selected target
            # timestamps (no truth reads or target attribution).
            for cohort in obj["cohorts"]:
                s = cohort["split"]
                rows = [json.loads(line) for line in data[s][1].splitlines()]
                by_id = {r["event_id"]:r for r in rows}
                start = _time(json.loads(data[s][0])["observation_window"]["start"])
                parsed = [(r,_time(r["event_time"]),_time(r["available_at"])) for r in rows]
                for feature in cohort["rows"][::37]:
                    e = by_id[feature["event_id"]]
                    t, av = _time(e["event_time"]),_time(e["available_at"])
                    lo = t-timedelta(hours=1)
                    if lo < start:
                        expected = [None]*8
                    else:
                        prior = [r for r,rt,ra in parsed if lo <= rt < t and ra < av]
                        di = [r for r in prior if r["credit_account_id"] == e["debit_account_id"]]
                        do = [r for r in prior if r["debit_account_id"] == e["debit_account_id"]]
                        ci = [r for r in prior if r["credit_account_id"] == e["credit_account_id"]]
                        expected = [len(di),sum(r["amount_minor"] for r in di),
                                    len(do),sum(r["amount_minor"] for r in do),
                                    len({r["credit_account_id"] for r in do}),len(ci),
                                    len({r["debit_account_id"] for r in ci}),
                                    sum(r["amount_minor"] for r in ci)]
                    self.assertEqual(feature["values"],expected)
            print("PUBLIC DIRECTIONAL RECONCILIATION:", json.dumps(dict(
                suite_sha256=SUITE_SHA, base_frozen_sha256=obj["base_frozen_sha256"],
                directional_sha256=sha, events=10000, features=len(DIRECTIONAL_FEATURES))))
