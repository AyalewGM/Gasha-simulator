# Joint public fixture (2.3)
 
Run from the simulator checkout:
 
```sh
python -m gasha_simulator.mixed --output /tmp/gasha-mixed --seeds 11 22 33 --source-sha "$(git rev-parse HEAD)"
python -m unittest discover -s tests -v
```
 
This is an additive public reproducibility control, not a representative fraud benchmark. One suite version spans all three splits; earlier 2.0 null, 2.1 overlap and 2.2 flow suites remain intact. Existing component builders are reused locally, then their rows rebound to the new dataset identity. UUIDs from those component controls can recur across **different suite versions** with the same source/seed; never pool those suites or use one as a held-out split of another.
 
Expected fixed MVP: 10,000 settled payments (6,000 train / 2,000 validation / 2,000 test), plus 200 separately stored journey observations. Seven scenario families, 700 labeled target payments: 350 fraud and 350 legitimate (each family 30+30 train, 10+10 validation and 10+10 test). The other 9,300 payments are unknown for evaluation, including 2,200 scenario context rows and 7,100 routine background payments. Background histories have recurring counterparties, variable amounts, mobile/internet/branch channels and receipt lag. They are not bank-calibrated; persistent histories of scenario groups are still short, and accounts across groups are intentionally disjoint.
 
ATO-02 includes two earlier recurring payments, credential/profile change, a new device session and a later payment to the recurring beneficiary. Both classes share the recovery/session indicators and overlap in amounts. This is an observed-change fixture, not evidence that a credential change constitutes an actual recovery or takeover. Half the pairs are exact matched controls. Legacy journey taxonomy on backend branch feat/epic4-bank-simulator (d2590aa8) was inspected for kind/subtype naming only; no code reuse, adapter or backend modification.
 
## Source and projections
 
- payments keep fictional-episode-events/2.0 fields; manifest generator version is offline-mixed-public-2.3.0. Journey observations have independent fictional-journey-events/1.0 schema, occurred_at/received_at, customer/account/device/session linkage and no truth fields. Groups' event_ids refer only to payments; journey observations link via the same dataset/account and group identities. The journey file is manifest-bound but not in the payment-only replay projection. No journey delivery is implied.
- Protected truth covers only target payments and matures 24 hours after target availability. Subject role is credit for MM-02/APP-02, debit for the rest. Background groups have no truth/strata records; never silently treat them as confirmed legitimate or exclude from an all-payment operational alert budget.
- Manifest binds source, seed, split, components, version, observation window, class counts and file digests. Projection exposes payment metadata only; no seed, truth, journey, profile or strata metadata. Caller-supplied provenance is not an attestation. No raw fixture files are committed.
- Evaluator PR #2 must explicitly recognize this regime, additional file and unlabeled background groups; journey feature support requires a separate explicit projection and point-in-time join. Do not implicitly reinterpret the 2.2 contract or claim journey signal lift.
 
The Security HIGH remains open: public seeds and source reconstruct labels, and directories owned by one identity are not physical isolation. Restricted benchmark randomness, independently bound runner manifests, denied reads under separated identities and distinct fit/evaluation views must precede model fitting. Strict replay provenance, local-only authorized adapter, Parquet, boundary/fault fixtures and independent installed-system QA remain separate unfinished work. No bank connectivity, payment intervention, model fitting, deployment or capacity claim.
