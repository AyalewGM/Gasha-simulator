# Public overlap fixture (not a restricted benchmark)

Retains the original APP-01 null control unchanged. Additive APP-01 overlapping
indicator and ATO-01 new-device/session payment fixtures: 600 events / 200
episodes expected, 50 positive and 50 legitimate per family, including 10+10
per family in test. Both classes have the same channel support and device/
beneficiary indicator patterns; half the pairs exactly match on observable
indicators. Remaining pairs use overlapping amount ranges. The protected
strata file binds matched pairs for offline evaluator use only. Only the final
target has a label; context remains unknown. Not a fit-ready benchmark.

Run on disposable storage:
```sh
python -m gasha_simulator.overlap --output /tmp/gasha-public-overlap --seeds 11 22 33 --source-sha "$(git rev-parse HEAD)"
python -m unittest discover -s tests -v
```

Full manifests, profiles, groups, strata and truth are runner-side metadata;
the events-only replay projection excludes seeds, class/scenario counts and
truth/group/profile/strata file references and binds the full manifest digest.
It is a format proposal, not an authorized replay adapter or attestation.
The projection and protected files remain under the same owner-only directory;
no cross-identity denied-access proof. Public deterministic fixtures remain
reconstructible even after redaction. Never use these seeds for a restricted
benchmark. The Security HIGH remains open: private high-entropy seed/label
randomness, protected runner, separate identities/filesystem mounts, externally
bound projection digests and negative access tests are required before fitting
or connected replay. Do not publish raw fixtures. No model changes; v2
evaluation integration requires Model Training contract reconciliation.

Remaining ATO-02 journey/recovery, MM-01/02/03 directional flows, APP-02 graph
episodes, background and full 10k-event mixed run, Parquet and isolated adapter
integration remain incomplete. No bank data, endpoint, enforcement or actual
Gasha outage/throughput evidence.
