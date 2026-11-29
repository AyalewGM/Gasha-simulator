# Public mixed payment replay exercise

This is an additive disconnected exercise for the 2.3 suite. It does not
alter the generator contract or the evaluator's pinned input. Copy only
events.jsonl and replay-projection.json into a dedicated disposable directory.
Use the expected projection SHA-256 from a separately controlled run record:

```sh
python -m gasha_simulator.mixed_replay --dataset /tmp/public-payments \
  --projection-sha256 "$EXPECTED_PROJECTION_SHA256" \
  --duplicate-every 7 --reorder-every 11 --fail-once-every 13
```

No truth, profiles, groups, journeys or full manifest are read. The reader
requires POSIX no-follow directory walking, bounded regular single-link files,
duplicate-key rejection, exact projection/row allowlists, SHA-256 and count
reconciliation, canonical UUID/time, tenant/dataset and settled USD positive
minor-unit validation. It refuses unsupported semantics rather than inventing
a mapping. It sorts by availability before injecting deterministic reordering.
Run with --outage for total failure; a subsequent clean invocation exercises
recovery as a fresh stub run, not a durable queue restart.

The caller's expected hash is not a trusted attestation; actual independently
controlled run records and physical denial under separate identities remain
required. The public deterministic label reconstruction HIGH and connected
replay provenance MEDIUM remain open pending independent review and installed
environment evidence. No REST/Kafka, bank access, Gasha receiver, intervention,
settlement, model fit, or throughput claim. Parquet and authorized local
transport remain separate work, with the latter gated by #197 and Security.
