"""Disposable Linux public-fixture DAC check; NOT a restricted benchmark runner.

Invoke as root only on a disposable, fictional-only CI host. The child has
no inherited supplementary groups or descriptors, and receives a read-only
two-file payment projection plus a runner-derived digest, never the seed.
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

SPLITS = ("train", "validation", "test")
PAYMENT_FILES = ("events.jsonl", "replay-projection.json")
PROTECTED = ("truth.jsonl", "groups.jsonl", "profiles.jsonl", "strata.jsonl",
             "journeys.jsonl", "manifest.json")
UID = GID = 65534

CHILD = r"""
import json
import os
from pathlib import Path
import sys
sys.path.insert(0, sys.argv[1])
from gasha_simulator.mixed_replay import exercise
from gasha_simulator.replay import Faults

if (os.getuid(), os.geteuid(), os.getgid(), os.getegid(), os.getgroups()) != (
        65534, 65534, 65534, 65534, []):
    raise RuntimeError("unexpected replay identity")
source = Path(sys.argv[2])
projected = Path(sys.argv[3])
digests = json.loads(sys.argv[4])
denied = 0

def deny(operation):
    global denied
    try:
        result = operation()
    except PermissionError:
        denied += 1
        return
    if isinstance(result, int):
        os.close(result)
    raise RuntimeError("expected actual permission denial")

deny(lambda: list(source.iterdir()))
deny(lambda: (source / "suite.json").read_bytes())
total = 0
for split in ("train", "validation", "test"):
    for name in ("truth.jsonl", "groups.jsonl", "profiles.jsonl",
                 "strata.jsonl", "journeys.jsonl", "manifest.json",
                 "events.jsonl", "replay-projection.json"):
        deny(lambda: (source / split / name).read_bytes())
    root = projected / split
    if {p.name for p in root.iterdir()} != {"events.jsonl", "replay-projection.json"}:
        raise RuntimeError("unexpected public projection contents")
    for name in ("events.jsonl", "replay-projection.json"):
        deny(lambda: os.open(root / name, os.O_WRONLY))
    deny(lambda: os.open(root / "unexpected", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
    result = exercise(root, digests[split], Faults(7, 11, 13))
    outage = exercise(root, digests[split], Faults(outage=True))
    n = result["simulated_bank_accepted"]
    if (result["stub_unique_acknowledged"] != n
            or result["stub_pending_unique"] != 0
            or outage["simulated_bank_accepted"] != n
            or outage["stub_pending_unique"] != n
            or outage["stub_unique_acknowledged"] != 0):
        raise RuntimeError("disconnected replay reconciliation failed")
    total += n
if total != 10000 or denied != 35:
    raise RuntimeError("unexpected coverage")
print(json.dumps({"payments": total, "actual_permission_denials": denied,
                  "identity": "unprivileged-no-supplementary-groups",
                  "scope": "public-disconnected-dac-only"}, sort_keys=True))
"""


def main():
    if not sys.platform.startswith("linux") or os.geteuid() != 0:
        raise SystemExit("requires disposable Linux root runner; never production")
    checkout = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(checkout))
    from gasha_simulator.mixed import generate_suite
    source_sha = os.environ["FIXTURE_SOURCE_SHA"]
    with tempfile.TemporaryDirectory(prefix="gasha-public-dac-", dir="/tmp") as tmp:
        root = Path(tmp)
        root.chmod(0o755)
        source = root / "restricted"
        suite = generate_suite(source, (11, 22, 33), source_sha)
        source.chmod(0o700)
        if source.stat().st_uid != 0 or (source.stat().st_mode & 0o777) != 0o700:
            raise RuntimeError("unexpected restricted ownership or mode")
        code = root / "code"
        code.mkdir(mode=0o755)
        shutil.copytree(checkout / "gasha_simulator", code / "gasha_simulator",
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        for p in code.rglob("*"):
            p.chmod(0o555 if p.is_dir() else 0o444)
        code.chmod(0o555)
        projected = root / "projected"
        projected.mkdir(mode=0o755)
        digests = {}
        for split in SPLITS:
            dest = projected / split
            dest.mkdir(mode=0o755)
            for name in PROTECTED + PAYMENT_FILES:
                if not (source / split / name).is_file():
                    raise RuntimeError("denial probe source does not exist")
            for name in PAYMENT_FILES:
                target = dest / name
                shutil.copyfile(source / split / name, target)
                target.chmod(0o444)
            dest.chmod(0o555)
            digests[split] = suite["cohorts"][split]["projection_sha256"]
        projected.chmod(0o555)
        result = subprocess.run(
            [sys.executable, "-I", "-B", "-c", CHILD, str(code), str(source),
             str(projected), json.dumps(digests)],
            user=UID, group=GID, extra_groups=[], umask=0o077, cwd="/",
            env={"PATH": "/usr/bin:/bin"}, stdin=subprocess.DEVNULL,
            capture_output=True, text=True, check=True, timeout=90, close_fds=True)
        print(result.stdout.strip())


if __name__ == "__main__":
    main()
