#!/usr/bin/env python
"""Is this deployment still the same code as the development tree it came from?

`deploy/` is a copy, not a symlink or an import of `condition/`, so that it can
be handed over, archived or checked out on its own. The cost of that is drift:
someone fixes a bug in `condition/src/` and this copy quietly keeps the old
behaviour, or the reverse. This script makes drift visible instead of silent.

    python sync_check.py            # compare against ../ and against MANIFEST
    python sync_check.py --write    # re-record MANIFEST.json after a deliberate sync

Two independent comparisons are reported:

  * **manifest** -- has anything in this folder changed since it was recorded?
    Answers "is what I am about to run the version whose numbers the README
    quotes?" without needing the development tree present at all.
  * **upstream** -- does each file still match `../<same path>`? Answers "has
    the development tree moved on?". Skipped if `../src/condition` is absent,
    which is the normal case for a standalone handover.

`src/condition/paths.py` is expected to differ from upstream: the deployment
copy takes its data root from CONDITION_ROOT and carries the input GeoPackage's
site default explicitly. It is compared against the manifest only, and the
reason is printed rather than assumed. `README.md` is not compared at all -- it
is this folder's own document, not a copy of the one above it.

Exit code 0 = clean, 1 = something differs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
UPSTREAM = HERE.parent
MANIFEST = HERE / "MANIFEST.json"

# Written for this folder and unrelated to the upstream file of the same name.
# Not a copy, so never compared to one.
DEPLOY_ONLY = {"README.md"}

# Files whose content is deliberately not the upstream one. Value = why.
EXPECTED_DIFF = {
    "src/condition/paths.py": "relocatable data root (CONDITION_ROOT) + explicit "
                              "site default for the input GeoPackage",
}

# What the manifest covers: the runnable package, not the outputs it produces.
PATTERNS = ("src/condition/*.py", "scripts/*.py", "scripts/*.html",
            "tests/*.py", "docs/*.md", "pyproject.toml", "run_all.sh",
            "sync_check.py", "README.md")


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def tracked() -> list[Path]:
    out: list[Path] = []
    for pat in PATTERNS:
        out += sorted(HERE.glob(pat))
    return [p for p in out if p.is_file()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", action="store_true",
                    help="record the current state as the manifest")
    args = ap.parse_args()

    files = tracked()
    now = {str(p.relative_to(HERE)): sha256(p) for p in files}

    if args.write:
        import subprocess
        try:
            commit = subprocess.run(
                ["git", "-C", str(HERE), "rev-parse", "HEAD"],
                capture_output=True, text=True, check=True).stdout.strip()
        except Exception:
            commit = None
        MANIFEST.write_text(json.dumps(
            {"source": "condition/ development tree",
             "git_commit": commit,
             "expected_diff": EXPECTED_DIFF,
             "files": now}, indent=1, sort_keys=True) + "\n")
        print(f"recorded {len(now)} files -> {MANIFEST.name}"
              + (f" at {commit[:8]}" if commit else ""))
        return

    bad = 0

    # 1. against the manifest
    if MANIFEST.exists():
        rec = json.loads(MANIFEST.read_text())["files"]
        changed = [f for f in now if f in rec and now[f] != rec[f]]
        added = [f for f in now if f not in rec]
        gone = [f for f in rec if f not in now]
        if changed or added or gone:
            bad = 1
            print("CHANGED SINCE MANIFEST:")
            for f in changed:
                print(f"  modified  {f}")
            for f in added:
                print(f"  new       {f}")
            for f in gone:
                print(f"  missing   {f}")
            print("  -> re-run the pipeline before quoting the README's numbers,")
            print("     then `python sync_check.py --write`.")
        else:
            print(f"manifest: {len(now)} files unchanged")
    else:
        print(f"manifest: {MANIFEST.name} absent -- run --write to create it")

    # 2. against the development tree, when it is there
    if (UPSTREAM / "src" / "condition").is_dir():
        drift, expected = [], []
        for f in now:
            up = UPSTREAM / f
            if f in DEPLOY_ONLY or not up.exists():
                continue                      # deploy-only file (runner, this README)
            if sha256(up) != now[f]:
                (expected if f in EXPECTED_DIFF else drift).append(f)
        for f in expected:
            print(f"upstream: {f} differs as designed ({EXPECTED_DIFF[f]})")
        if drift:
            bad = 1
            print("UPSTREAM DRIFT -- ../ has changed and this copy has not:")
            for f in drift:
                print(f"  {f}")
            print("  -> re-copy, re-run, `--write`; or fix ../ if the change was made here.")
        else:
            print("upstream: no unexpected drift from ../")
    else:
        print("upstream: development tree not present, manifest check only")

    raise SystemExit(bad)


if __name__ == "__main__":
    main()
