# Public replay identity isolation check

Run only on an ephemeral Linux CI host, with no customer data or credentials:

```sh
sudo env FIXTURE_SOURCE_SHA="$(git rev-parse HEAD)" /usr/bin/python3 scripts/check_public_replay_isolation.py
```

The test runner generates the public 2.3 control suite under a root-owned 0700
directory. It copies only the two payment projection files for each cohort
to root-owned read-only directories and passes the runner-derived digests to
a separate UID/GID 65534 child without supplementary groups, inherited file
descriptors (apart from standard streams), or inherited environment secrets.
The child checks actual PermissionError on listing the restricted root,
reading the existing full suite and cohort truth/profile/group/strata/journey/
manifest and original payment files, writing projected files, and creating
a file in a projection directory. The child also exercises 10k payments
under deterministic faults and total stub outage. Only aggregate counts
are logged; no fixture artifacts are uploaded. A permission failure or
unexpected successful access fails CI rather than skipping the check.

Scope: Linux discretionary-access-control scaffolding for disconnected replay
only. Root in this disposable test acts as fixture generator and runner,
not an independent trusted benchmark authority. The public seed/source can
reconstruct truth; there is no network namespace or egress proof, restricted
randomness, training/validation/test identity separation, independent
attestation, durable queue or installed Gasha transport. Security and QA
must separately verify those gates; this test authorizes neither fitting
nor connected replay. Never run as root on a bank or production host.
