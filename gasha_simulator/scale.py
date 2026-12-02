"""Public fictional generation stress batches, NOT a pooled benchmark.

Each shard is an unchanged 10k mixed suite, generated sequentially.
No transport or model fitting.
"""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path

from .episodes import digest
from .generate import encoded
from .mixed import FILES, PAYMENT_COUNTS, VERSION, generate_suite

VERSION_SCALE = "public-mixed-shards/1.1"
MAX_SHARDS = 10
SCOPE = "public fictional generation stress only; not a pooled cohort or connected replay"


def _sync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _canonical_record(path):
    # Only internal files under a freshly created private generation root.
    # Bound metadata reads and reject noncanonical JSON (including duplicate keys).
    with path.open("rb") as stream:
        data = stream.read(1024 * 1024 + 1)
        if len(data) > 1024 * 1024:
            raise ValueError("oversized generation metadata")
        value = json.loads(data)
        if not isinstance(value, dict) or encoded(value) != data:
            raise ValueError("noncanonical generation metadata")
        os.fsync(stream.fileno())
    return value


def _verify_shard(folder, suite, seeds, source_sha):
    if (_canonical_record(folder / "suite.json") != suite
            or suite["source_sha"] != source_sha
            or suite["generator_version"] != VERSION
            or set(suite["cohorts"]) != set(PAYMENT_COUNTS)):
        raise ValueError("shard suite mismatch")
    for (split, expected_payments), seed in zip(PAYMENT_COUNTS.items(), seeds):
        cohort = folder / split
        summary = suite["cohorts"][split]
        manifest = _canonical_record(cohort / "manifest.json")
        projection = _canonical_record(cohort / "replay-projection.json")
        if (digest(manifest) != summary["manifest_sha256"]
                or digest(projection) != summary["projection_sha256"]
                or manifest["dataset_id"] != summary["dataset_id"]
                or manifest["dataset_digest"] != summary["dataset_digest"]
                or digest(dict(dataset_id=manifest["dataset_id"],
                               files=manifest["files"])) != summary["dataset_digest"]
                or manifest["seed"] != seed or manifest["split"] != split
                or manifest["source_sha"] != source_sha
                or set(manifest["files"]) != set(FILES)):
            raise ValueError("shard manifest mismatch")
        for name in FILES:
            checksum = hashlib.sha256()
            rows = 0
            with (cohort / name).open("rb") as stream:
                for line in stream:
                    if not line.endswith(b"\n"):
                        raise ValueError("incomplete shard row")
                    checksum.update(line)
                    rows += 1
                os.fsync(stream.fileno())
            if manifest["files"][name] != dict(sha256=checksum.hexdigest(), rows=rows):
                raise ValueError("shard file hash/count mismatch")
        if (summary["event_count"] != expected_payments
                or summary["event_count"] != manifest["files"]["events.jsonl"]["rows"]
                or summary["journey_count"] != manifest["files"]["journeys.jsonl"]["rows"]
                or summary["truth_count"] != manifest["files"]["truth.jsonl"]["rows"]
                or summary["background_count"] != manifest["sampling_design"]["background_payments"]):
            raise ValueError("shard summary count mismatch")
        _sync_directory(cohort)
    _sync_directory(folder)


def _write_index(stream, batch):
    stream.write(encoded(batch))
    stream.flush()
    os.fsync(stream.fileno())


def _publish_index(root, batch):
    # Publish only complete bytes, without replacing an existing final record.
    # POSIX same-directory hard link is atomic; the private temporary name
    # is never a completion marker. A hard crash can leave that name behind.
    temporary = root / ".batch.json.pending"
    final = root / "batch.json"
    created = linked = False
    try:
        with temporary.open("xb") as stream:
            created = True
            _write_index(stream, batch)
        # Persist the shard entries and the fresh root before publishing.
        _sync_directory(root)
        _sync_directory(root.parent)
        os.link(temporary, final)
        linked = True
        temporary.unlink()
        _sync_directory(root)
    except BaseException as error:
        # Retract only this invocation's entries; preserve a preexisting final
        # or pending file. Cleanup is best effort, not crash recovery.
        for path, owned in ((final, linked), (temporary, created)):
            if owned:
                try:
                    path.unlink(missing_ok=True)
                except OSError as cleanup_error:
                    error.add_note(f"batch publication cleanup failed: {cleanup_error}")
        if created:
            try:
                _sync_directory(root)
            except OSError as cleanup_error:
                error.add_note(f"batch publication cleanup sync failed: {cleanup_error}")
        raise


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
        _verify_shard(root / name, suite, seeds, source_sha)
        counts = {key: sum(c[key] for c in suite["cohorts"].values()) for key in totals}
        if counts["event_count"] != 10000:
            raise ValueError("unexpected shard size")
        for key, count in counts.items():
            totals[key] += count
        summaries.append(dict(path=name, suite_sha256=digest(suite), **counts))
    batch = dict(version=VERSION_SCALE, generator_version=VERSION,
                 source_sha=source_sha, scope=SCOPE, shard_count=shards,
                 base_seed=base_seed, shards=summaries, totals=totals)
    # All shard bytes and counts reconciled; index published last.
    _publish_index(root, batch)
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
