# Public fictional generation stress batch

The existing 10k mixed fixture and pinned evaluation contract are unchanged.
A batch is a collection of independent 10k suites, not a merged dataset,
new scenario, or larger train/test benchmark. Each suite has the existing
30-day-per-split chronology and distinct public seeds; each shard is generated
sequentially. The version 1.1 batch index is published last, after internal canonical metadata,
file hashes, row counts and shard summaries are reconciled and synced. A synced
private pending file is linked atomically to the final name without overwrite;
interrupted writes are not a completion record. The index binds individual suite
hashes, source SHA and aggregate counts and remains in the protected generation
root. This is local generation integrity, not authenticated origin or a trusted
external batch reader. Power-loss recovery on other filesystems is untested.
Do not hand it to replay, scoring, fitting, or an analyst.

```sh
python -m gasha_simulator.scale --output /tmp/new-public-batch --base-seed 100 --shards 2 --source-sha "$(git rev-parse HEAD)"
```

Run only in a disposable fictional-only environment, with a new output path.
The CLI allows up to 10 shards (100k events); automated regression exercises two
shards twice, verifies hashes and disjoint group/entity/event identities, and
checks incomplete/invalid batches, partial index writes and corrupt shards.
The Linux CI stress step requests ten independent shards twice at the same
source SHA and seed in separate fresh roots, compares all output files and
directories byte-for-byte, and reports aggregate counts, digest, elapsed time,
peak process RSS and logical output bytes for each run. A mismatch fails CI;
no fixture rows or artifacts are published. These
are generation diagnostics only when the step actually passes, not throughput
of the installed fraud platform or an independent benchmark. No cross-shard
ordering, single 10k-customer population, 1M events, eighth scenario, network
replay, or benchmark fitting is claimed. Existing Security and PO gates apply.
