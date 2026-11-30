# Public fictional generation stress batch

The existing 10k mixed fixture and pinned evaluation contract are unchanged.
A batch is a collection of independent 10k suites, not a merged dataset,
new scenario, or larger train/test benchmark. Each suite has the existing
30-day-per-split chronology and distinct public seeds; each shard is generated
sequentially. The batch index is written last, binds individual suite hashes,
source SHA and aggregate counts, and remains in the protected generation root.
Do not hand it to replay, scoring, fitting, or an analyst.

```sh
python -m gasha_simulator.scale --output /tmp/new-public-batch --base-seed 100 --shards 2 --source-sha "$(git rev-parse HEAD)"
```

Run only in a disposable fictional-only environment, with a new output path.
The CLI allows up to 10 shards (100k events requested); automated regression
exercises two shards twice, verifies hashes and disjoint group/entity/event
identities, and checks incomplete/invalid batches. Larger requested sizes are
not measured throughput or demonstrated installed capacity. No cross-shard
ordering, single 10k-customer population, 1M events, eighth scenario, network
replay, or benchmark fitting is claimed. Existing Security and PO gates apply.
