# Bounded public payment Parquet export

Install the pinned optional dependency in an isolated Python 3.12 environment:
```sh
python -m pip install -r requirements-public-export.txt
mkdir -m 700 /tmp/public-parquet-output
python -m gasha_simulator.parquet_export --dataset /tmp/public-payments \
  --projection-sha256 "$EXPECTED_PROJECTION_SHA256" \
  --output-directory /tmp/public-parquet-output
```

Use a disposable output directory controlled exclusively by the caller, separate
from the input. The command creates payments.parquet without overwriting any
existing file and emits a JSON receipt with projection, source payment and
output SHA-256, count, columns and writer version. It reads only the two
validated payment projection files using mixed_replay.load_payments. It never
loads truth, full manifests, profiles, journeys or groups. The Parquet schema
is explicit: minor amounts are signed int64; UUIDs, canonical UTC timestamps
and remaining source strings are retained losslessly; reversal_of is nullable.
It preserves source row order rather than promising replay ordering. No inferred
columns or label metadata. Round-trip verification precedes output creation.

Byte reproducibility is scoped to the pinned writer/environment and identical
inputs, not arbitrary Arrow versions. The 10k suite is bounded, in-memory,
not a million-row streaming export. No bank data, no upload, no network replay,
no independent attestation or physical permission isolation claim. Restricted
benchmark HIGH and connected replay MEDIUM remain open. The caller must retain
receipts in its authorized run record; SHA-256 alone is not proof of authority.
