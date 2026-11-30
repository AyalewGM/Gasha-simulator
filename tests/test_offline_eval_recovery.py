"""Author-side recovery checks; no labels or fitting in feature construction."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from datetime import timedelta

from offline_eval.contract import _time
from offline_eval.freeze_v2 import SPLITS, canonical, digest
from offline_eval.recovery import FEATURES, SCHEMA, freeze_recovery, project_journeys
from test_offline_eval_freeze_v2 import SHA, fixtures, uid
from test_offline_eval_directional import projected
from test_offline_eval_budget import GENERATOR_SHA, MANIFESTS, SUITE_SHA


def recovery_fixture(change=None):
    def mutate(split, m, events, groups):
        # Separate old and new device/session identities in one group.
        b = 100*(SPLITS.index(split)+1)
        for e in events[2:]:
            e.update(device_id=uid(b+15), session_id=uid(b+16))
        groups[0]["entity_ids"] += [uid(b+15), uid(b+16)]
    data, hashes = fixtures(mutate)
    journeys = {}
    for split, (raw, e, g) in data.items():
        m = json.loads(raw)
        b = 100*(SPLITS.index(split)+1)
        start = _time(m["observation_window"]["start"])
        def observation(i, kind, subtype, t, a, device, session):
            return dict(schema_version=SCHEMA, tenant_id="synthetic-lab",
                        dataset_id=m["dataset_id"], event_id=uid(b+30+i),
                        kind=kind, subtype=subtype,
                        occurred_at=(start+timedelta(seconds=t)).isoformat(),
                        received_at=(start+timedelta(seconds=a)).isoformat(),
                        customer_id=uid(b+10), account_id=uid(b+11),
                        device_id=uid(b+device), session_id=uid(b+session))
        records = [
            observation(0,"account_security","credential_changed",80,85,13,14),
            observation(1,"device_session","session_started",100,105,15,16)]
        if change and split == "train":
            change(records, start, b)
        jr = b"".join(map(canonical,records))
        m.update(generator_version="offline-mixed-public-2.3.0",journey_schema=SCHEMA)
        m["files"].update({"journeys.jsonl":dict(sha256=digest(jr),rows=len(records)),
                           "strata.jsonl":dict(sha256="e"*64,rows=1)})
        m["dataset_digest"] = digest(canonical(dict(dataset_id=m["dataset_id"],files=m["files"])))
        raw = canonical(m)
        data[split] = raw,e,g
        hashes[split] = digest(raw)
        journeys[split] = jr
    return inputs(data,hashes,journeys,SHA)


def inputs(data, hashes, journeys, source):
    c,h = projected(data,hashes,source)
    p = project_journeys({s:data[s][0] for s in SPLITS},hashes,source)
    return c,h,{s:(p[s],journeys[s]) for s in SPLITS},{s:digest(p[s]) for s in SPLITS}


class RecoveryTests(unittest.TestCase):
    def test_observed_chain_and_missing_telemetry(self):
        args = recovery_fixture()
        raw,sha = freeze_recovery(*args,SHA,SHA)
        self.assertEqual((raw,sha),freeze_recovery(*args,SHA,SHA))
        obj=json.loads(raw)
        self.assertEqual(obj["feature_names"],list(FEATURES))
        rows={r["event_id"]:r["values"] for r in obj["cohorts"][0]["rows"]}
        self.assertEqual(rows[uid(100)],[None]*4)
        self.assertEqual(rows[uid(101)],[None]*4)
        self.assertEqual(rows[uid(102)],[40,20,20,1])
        self.assertEqual(rows[uid(103)],[41,21,20,1])

    def test_receipt_tie_and_causal_reversal(self):
        for receipt,expected in ((125,[None,20,None,None]),(110,[40,20,None,None])):
            def change(records,start,b):
                records[0]["received_at"]=(start+timedelta(seconds=receipt)).isoformat()
            raw,_=freeze_recovery(*recovery_fixture(change),SHA,SHA)
            rows={r["event_id"]:r["values"] for r in json.loads(raw)["cohorts"][0]["rows"]}
            self.assertEqual(rows[uid(102)],expected)

    def test_invalid_and_duplicate_journey(self):
        for key,value in (("scenario_id","ATO-02"),("account_id",uid(211)),
                          ("event_id",uid(100)),("device_id",uid(113))):
            with self.subTest(key=key):
                def change(records,start,b):
                    records[1][key]=value
                with self.assertRaises(ValueError):
                    freeze_recovery(*recovery_fixture(change),SHA,SHA)
        c,h,j,jh=recovery_fixture()
        p,r=j["test"]
        j["test"]=p,r+b" "
        with self.assertRaises(ValueError):
            freeze_recovery(c,h,j,jh,SHA,SHA)

    @unittest.skipUnless(os.environ.get("PUBLIC_GENERATOR_SHA"),"pinned generator required")
    def test_pinned_public_observation_reference(self):
        from gasha_simulator.mixed import generate_suite
        self.assertEqual(os.environ["PUBLIC_GENERATOR_SHA"],GENERATOR_SHA)
        evaluator=os.environ["EVALUATOR_SOURCE_SHA"]
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/"fixture"
            generate_suite(root,(11,22,33),GENERATOR_SHA)
            self.assertEqual(digest((root/"suite.json").read_bytes()),SUITE_SHA)
            data={s:tuple((root/s/n).read_bytes() for n in
                          ("manifest.json","events.jsonl","groups.jsonl")) for s in SPLITS}
            journeys={s:(root/s/"journeys.jsonl").read_bytes() for s in SPLITS}
            raw,sha=freeze_recovery(*inputs(data,MANIFESTS,journeys,GENERATOR_SHA),
                                    GENERATOR_SHA,evaluator)
            obj=json.loads(raw)
            total=chains=0
            for cohort in obj["cohorts"]:
                s=cohort["split"]
                events={r["event_id"]:r for r in map(json.loads,data[s][1].splitlines())}
                observed=list(map(json.loads,journeys[s].splitlines()))
                for row in cohort["rows"]:
                    e=events[row["event_id"]]
                    t,a=_time(e["event_time"]),_time(e["available_at"])
                    prior=[r for r in observed if r["customer_id"]==e["debit_customer_id"]
                           and r["account_id"]==e["debit_account_id"]
                           and t-timedelta(hours=1)<=_time(r["occurred_at"])<t
                           and _time(r["received_at"])<a]
                    recover=[r for r in prior if r["kind"]=="account_security"]
                    session=[r for r in prior if r["kind"]=="device_session"
                             and r["device_id"]==e["device_id"] and r["session_id"]==e["session_id"]]
                    self.assertLessEqual(len(recover),1)
                    self.assertLessEqual(len(session),1)
                    expected=[None]*4
                    if recover:
                        expected[0]=(t-_time(recover[0]["occurred_at"])).total_seconds()
                    if session:
                        expected[1]=(t-_time(session[0]["occurred_at"])).total_seconds()
                    if recover and session:
                        expected[2]=(_time(session[0]["occurred_at"])-_time(recover[0]["occurred_at"])).total_seconds()
                        expected[3]=int(recover[0]["device_id"]!=session[0]["device_id"])
                        chains+=1
                    self.assertEqual(row["values"],expected)
                    total+=1
            self.assertEqual((total,chains),(10000,100))
            print("PUBLIC RECOVERY RECONCILIATION:",json.dumps(dict(
                suite_sha256=SUITE_SHA,base_frozen_sha256=obj["base_frozen_sha256"],
                recovery_sha256=sha,events=total,observed_chains=chains)))
