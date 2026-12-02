"""Export validated 2.3 public payment projections; no truth or transport."""
import argparse
import hashlib
import json
import os
from pathlib import Path

from .mixed_replay import load_payments, _root

# Preserve the exact source representation, including canonical UTC timestamp
# strings and UUIDs. Do not infer columns from the input or add provenance
# metadata containing protected manifest contents.
_COLUMNS = (
    "tenant_id", "dataset_id", "event_id", "event_type", "event_time",
    "available_at", "channel", "debit_customer_id", "debit_account_id",
    "credit_account_id", "amount_minor", "currency", "status", "reversal_of",
    "device_id", "session_id",
)
_EXPORT_VERSION = "public-payment-parquet/1.0"


def payment_schema():
    import pyarrow as pa
    return pa.schema([
        pa.field(name, pa.int64() if name == "amount_minor" else pa.string(),
                 nullable=name == "reversal_of")
        for name in _COLUMNS
    ])


def export_payments(directory, expected_projection_sha256, output_directory):
    """Export one validated cohort to a NEW file in a controlled output dir.

    The caller must provide separate existing input/output directories. The
    receipt proves byte consistency only, not independent runner authority.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    projection, rows = load_payments(directory, expected_projection_sha256)
    table = pa.Table.from_pylist(rows, schema=payment_schema())
    sink = pa.BufferOutputStream()
    pq.write_table(table, sink, compression="NONE", version="2.6",
                   use_dictionary=False, row_group_size=2048)
    raw = sink.getvalue().to_pybytes()
    restored = pq.read_table(pa.BufferReader(raw))
    if not restored.schema.equals(table.schema, check_metadata=True) or not restored.equals(table):
        raise ValueError("Parquet round-trip mismatch")

    # No path chosen by an input event, no overwrite, and no symlink traversal.
    input_fd = _root(directory)
    try:
        output_fd = _root(output_directory)
        try:
            a, b = os.fstat(input_fd), os.fstat(output_fd)
            if (a.st_dev, a.st_ino) == (b.st_dev, b.st_ino):
                raise ValueError("separate output directory required")
            name = "payments.parquet"
            fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                         0o600, dir_fd=output_fd)
            # Caller controls this disposable output directory exclusively.
            try:
                with os.fdopen(fd, "wb") as stream:
                    stream.write(raw)
                    stream.flush()
                    os.fsync(stream.fileno())
            except BaseException:
                os.unlink(name, dir_fd=output_fd)
                raise
        finally:
            os.close(output_fd)
    finally:
        os.close(input_fd)

    return {
        "export_version": _EXPORT_VERSION,
        "data_class": "fictional_synthetic_only",
        "dataset_id": projection["dataset_id"],
        "projection_sha256": expected_projection_sha256,
        "payment_sha256": projection["events"]["sha256"],
        "parquet_sha256": hashlib.sha256(raw).hexdigest(),
        "rows": table.num_rows,
        "columns": list(_COLUMNS),
        "pyarrow_version": pa.__version__,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--projection-sha256", required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    args = parser.parse_args()
    try:
        receipt = export_payments(args.dataset, args.projection_sha256,
                                  args.output_directory)
    except ImportError:
        parser.error("install the pinned public-export dependency first")
    except (ValueError, OSError, TypeError, KeyError):
        parser.error("invalid public projection or unsafe/unavailable output")
    print(json.dumps(receipt, sort_keys=True))


if __name__ == "__main__":
    main()
