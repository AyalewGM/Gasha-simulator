# Offline generator foundation (bounded, fictional only)

Coordination: AyalewGM/Gasha-backend#198, #146, #41. No real bank data, credentials, calibration, deployment, enforcement or network integration.

Run from the repository root with Python 3.12:
```sh
python -m unittest discover -s tests -v
python -m gasha_simulator.generate --output local-fixture --seed 42 --customers 1000 --events 10000 --days 90
```

Use a new output directory each time. The manifest is written last; reject partial directories. Keep generated outputs local (do not commit them). This is a bounded 10k-event legitimate-only fixture, not a mixed fraud dataset or model benchmark. The profile distribution is invented for plumbing tests; amounts and channels are not empirically representative. The profile IDs are dataset-scoped and deterministic; events are chronological, with repeated customers, accounts, devices and beneficiaries. Truth is stored separately by event UUID. Never use profiles, truth or the manifest as scoring inputs. JSONL first; Parquet, label maturity, validated hard negatives and scenario contracts are subsequent work.

The envelope mirrors the public synthetic reference adapter at backend main dfae38bb87cad709e386197c0054b36652dda245 (`src/gasha/ingestion/reference.py` and `contracts.py`). This is a source-shape alignment, not an executed adapter integration. Only shadow-mode payloads are emitted. No score, scenario ID, reason code or synthetic intelligence is injected into scoring payloads.

## Existing work inventory
Backend branch feat/epic4-bank-simulator (d2590aa83a52ba1c9e48e030ec27b8381eab6c58) is 910 commits behind main and one ahead at inspection, with no changed files in the compare. The old and current backend both have `src/gasha/poc/bank_simulator.py`, a small deterministic reference adapter fixture with scenario-specific identifiers and precomputed intelligence. Preserve it for backend integration tests; do not transplant those shortcuts into the ML dataset or modify the backend. Current main includes journey events. No simulator PRs or CI runs existed at the initial inspection.

## Gates and next work
PO: approve scenario definitions, feature availability, label semantics and legitimate lookalikes. Security: approve isolated synthetic-only environment, publication boundary, truth separation and local replay transport controls. Until those contracts are recorded, this PR is offline plumbing only. Do not publish proprietary calibration or bank-specific logic in this public repository. No real data even if the repository becomes private without separate authorization.
Next: add approved scenario episodes and hard negatives, Parquet with manifest validation, offline delivery/retry and fault injection, then explicitly authorized local-only REST/Kafka adapter contract tests. Model Training Engineer owns feature/training/evaluation code; independent QA reproduces, Security reviews isolation, Lead coordinates.

## Disconnected delivery exercise (not real Gasha integration)

Run after generating the local fixture:
```sh
python -m gasha_simulator.replay --dataset local-fixture --duplicate-every 100 --reorder-every 50 --fail-once-every 20
python -m gasha_simulator.replay --dataset local-fixture --outage
```

This intentionally in-process exercise verifies the scoring file's manifest hash and count and rejects unknown scoring fields, non-shadow mode and repeated original IDs. It never opens truth/profile files, uses no network or credentials, and prints counts and a pending-ID digest rather than payloads. The simulated bank acceptance set is established independently of the stub delivery path. One retry per failed delivery is permitted; complete receiver outage leaves all IDs pending. A separate recovery exercise replays the original immutable dataset from the beginning; there is no durable retry queue, broker or actual Gasha receiver, real settlement, or proof of runtime isolation or throughput. The stub deduplicates acknowledgments by event ID only. Synthetic labels and Parquet/REST/Kafka work remain gated. Manifest checks detect accidental corruption, not hostile forgery or source authorization.
