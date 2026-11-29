# Offline v2 source fixture — APP-01 only

PO and Security contracts are recorded in backend #198. This is additive; v1 remains unchanged.

```sh
python -m gasha_simulator.episodes --output /tmp/fictional-app01 --seeds 11 22 33 --source-sha "$(git rev-parse HEAD)"
python -m unittest discover -s tests -v
```

Three independent seed/dataset cohorts with disjoint chronological windows and whole customer/network groups: train 30+30, validation 10+10, test 10+10 confirmed fraud / matched legitimate episodes. Each episode has two normal payments to an established recipient and one higher-value first payment to a new recipient. Both classes share the paired raw amount indicators. This is intentionally non-separable label plumbing, not representative prevalence, predictive evidence or a fit-ready benchmark. Only the final target is labeled; history is context, not assumed negative. Labels are fictional intent, not inferred deception.

Source events contain debit/credit roles, event and availability time, settled status, currency minor units and device/session IDs. No episode/label/partition/scenario/profile fields. Separate truth, profiles, and group files contain protected metadata; do not provide these to replay/scoring. Truth matures 24h after episode completion availability. Manifests bind seed, version, caller source SHA (not attestation), observation window, sampling and file digests. Suite binds cohort manifest hashes. No overwrite; absent suite manifest means incomplete generation. Use isolated disposable storage; do not upload raw fixtures/truth. Physical permission isolation, trusted runner binding, frozen feature/split validation and denied-access tests remain outstanding.

300 expected events total, not the required 10k mixed benchmark. Remaining families ATO-01/02, MM-01/02/03, APP-02, background traffic, failure/reversal/delay boundary scenarios, Parquet, strict replay loading and local adapter integration remain incomplete. No v2 delivery adapter; v1 consumers must reject v2 rather than reinterpret it. No fit, bank data, bank connection, enforcement or actual Gasha non-interference claim.
