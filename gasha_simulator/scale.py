"""Public fictional generation stress batches, NOT a pooled benchmark.

Each shard is an unchanged 10k mixed suite, generated sequentially.
No transport or model fitting.
"""
import argparse
import json
import re
from pathlib import Path

from .episodes import digest
from .generate import encoded
from .mixed import VERSION, generate_suite

VERSION_SCALE = "public-mixed-shards/1.0"
MAX_SHARDS = 10
SCOPE = "public fictional generation stress only; not a pooled cohort or connected replay"


def generate_batch(output, base_seed, shards, source_sha):
    if type(shards) is not int or not 1 <= shards <= MAX_SHARDS:
        raise ValueError("shards must be 1..10")
    if type(base_seed) is not int or not 0 <= base_seed <= 2**63 - 3 * shards:
        raise ValueError("seed range exceeds the 63-bit public seed space")
    if not isinstance(source_sha, str) or not re.fullmatch("[0-9a-f]{40}", source_sha):
        raise ValueError("full source SHA required")
    root = Path(output)
    root.mkdir(mode=0o700, parents=False, exist_ok=False)
    summaries = []
    totals = dict(event_count=0, journey_count=0, truth_count=0, background_count=0)
    for i in range(shards):
        name = f"shard-{i:03d}"
        seeds = tuple(base_seed + 3 * i + j for j in range(3))
        suite = generate_suite(root / name, seeds, source_sha)
        counts = {key: sum(c[key] for c in suite["cohorts"].values()) for key in totals}
        if counts["event_count"] != 10000:
            raise ValueError("unexpected shard size")
        for key, count in counts.items():
            totals[key] += count
        summaries.append(dict(path=name, suite_sha256=digest(suite), **counts))
    batch = dict(version=VERSION_SCALE, generator_version=VERSION,
                 source_sha=source_sha, scope=SCOPE, shard_count=shards,
                 base_seed=base_seed, shards=summaries, totals=totals)
    # Written last, under the protected generation root; not replay input.
    with (root / "batch.json").open("xb") as stream:
        stream.write(encoded(batch))
    return batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--base-seed", required=True, type=int)
    parser.add_argument("--shards", required=True, type=int)
    parser.add_argument("--source-sha", required=True)
    args = parser.parse_args()
    try:
        batch = generate_batch(args.output, args.base_seed, args.shards, args.source_sha)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(dict(scope=SCOPE, shard_count=batch["shard_count"],
                          batch_sha256=digest(batch), **batch["totals"]), sort_keys=True))


if __name__ == "__main__":
    main()
