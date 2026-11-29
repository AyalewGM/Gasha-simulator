# Public directional-flow controls (2.2)

Additive, fictional-only source fixtures; no model fit, bank traffic, transport, or claim of benchmark realism. Existing 2.0 and 2.1 suites remain unchanged. Do not silently mix versions in a train/validation/test suite.

```sh
python -m gasha_simulator.flows --output /tmp/gasha-public-flows --seeds 11 22 33 --source-sha "$(git rev-parse HEAD)"
python -m unittest discover -s tests -v
```

Expected (not measured capacity): 2,000 settled payment events, 400 labeled target episodes, 1,600 unlabeled context events. Each family has 30 fraud + 30 legitimate train, 10 + 10 validation, 10 + 10 test. The first half of pairs (even pair indices) retain matched topology, amount, channel and timing; odd pairs have deliberately overlapping fictional amount variation. Shared topology is a control, not proof of representative detection or graph-model lift.

| Family | Five-event source observation | Target subject role |
| --- | --- | --- |
| MM-01 | two inbound receipts then three outgoing payments | debit |
| MM-02 | five inbound payments from four distinct senders including a repeated sender | credit |
| MM-03 | one inbound receipt then four outgoing payments to distinct accounts | debit |
| APP-02 | one unrelated payment then four different senders pay the same recipient | credit |

Persistent account/customer/device/session identifiers are scoped to each episode and dataset. The group includes all participant entities, and profiles remain protected. Only the final payment has generator-declared truth, mature 24 hours after availability. Earlier context is unknown, not confirmed legitimate. For incoming scenarios the target subject is the receiving account; an evaluator that only accepts debit subjects must reject or explicitly adapt rather than misattribute labels. The 2.2 manifest has new generator version and sampling metadata; evaluator compatibility is not claimed.

All rows and manifest files are SHA-256 bound; the events-only replay projection omits seed, label and profile metadata. Public seeds and source still reconstruct this fixture; directories under one identity are not an access boundary. Restricted benchmark randomness, independent runner bindings, physical separation and denial tests remain prerequisites to any fit or held-out evidence. No raw fixture artifacts published.

ATO-02 journey events, representative background histories, full combined 10k-event mixed run, Parquet and authorized local-only replay remain outstanding. No change to backend #197 or deployment authority.
