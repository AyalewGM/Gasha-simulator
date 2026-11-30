# Public shared-population generation fixture

This separate background-only schema exercises a single persistent fictional
population, rather than multiplying independent mixed-suite shards. It is not
a training cohort, labeled scenario benchmark, connected replay input, or bank
calibration. It does not modify the pinned mixed suite or its evaluation schema.

```sh
python -m gasha_simulator.population --output /tmp/new-public-population --seed 42 --customers 10000 --events 100000 --days 90 --source-sha "$(git rev-parse HEAD)"
```

The configuration supports 4–10,000 customers, up to 100,000 payments and up to
90 days. The seed determines a fixed fictional population, recurring beneficiary
links to other accounts in that population, one device per customer, daily
digital session identities, channel/amount variation and chronological event
times with delayed availability. Shuffled full customer cycles ensure coverage;
these distributions are constructed, not empirically realistic banking behavior.
Every payment is settled, USD-denominated, and outcome-unknown. There are no
scenario targets, partitions, journeys, reversals, balance or settlement
simulation. The connected graph is intentionally not a train/test split.

The source-only manifest binds full source SHA, config, version, observation
window, counts and digests. Separate profiles and an empty truth file are kept
under the private generation root; there is no replay projection or suite
index. Manifest publication is last after internal hash/count reconciliation
and file fsync. The generator syncs the data directory and its parent before
linking the final manifest without replacement, then syncs the final directory
before returning success. A reported publication error triggers best-effort
removal of the producer's own manifest link and pending file. This is not a
power-loss or crash-recovery guarantee: a failed cleanup or abrupt process
termination can leave a visible manifest, and consumers must require an
independently controlled successful-run record, not mere file presence.
Hashes do not authenticate source origin. No raw fixture artifacts should be
published; aggregate test diagnostics only.

Tests request the full 10k-customer/90-day/100k-payment population, validate
account/beneficiary and event/time/count invariants, and verify smaller
same-seed byte identity, distinct-seed isolation and failed-publication
behavior. These are targets until the actual CI run passes. One million
payments, mixed scenarios in this shared population, Parquet conversion and
connected transport require further design and verification. Existing seven
scenario fixtures and independent QA/Security/PO gates are unchanged.
