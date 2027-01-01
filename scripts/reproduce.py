"""Fast reproduction path for MOSAIC (scripts/reproduce.py).

Runs two cheap steps and prints a summary of the artefacts they produce:

  1. Research-core tests: the pytest files under tests/ that exercise the
     research package (environment.research, a.k.a. the `mosaic` core).
     The step is skipped with an explanation if the research package or
     the test files are not present.
  2. A short causal-controller experiment: scripts/run_causal_controller.py
     run as a subprocess with a small episode count (that script accepts
     the episode count as its only positional argument; default 20).

Safety: this script never invokes any Phase 6-10 runner
(scripts/run_phase6.py .. scripts/run_phase10.py, scripts/analyze_phase10.py,
scripts/aggregate_phase6.py). Before and after the run it fingerprints
experiments/phase6 .. experiments/phase10 (path, size, mtime) and reports
whether they are untouched; a change there fails the run. The only
experiment output written is the causal-controller summary at
experiments/causal_controller/summary.json, regenerated at the small
episode count. Tests run with the pyproject coverage addopts disabled so
no .coverage file is rewritten.

Usage:  python scripts/reproduce.py [--episodes N] [--skip-tests] [--skip-causal]
Exit code is 0 when every executed step passed and the protected Phase 6-10
artefacts are unchanged; 1 otherwise. Skipped steps do not fail the run.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Pytest files that test the research core (environment.research / mosaic).
RESEARCH_TEST_FILES = [
    "tests/test_mosaic.py",
    "tests/test_amplification.py",
    "tests/test_causal_controller.py",
    "tests/test_debiased.py",
    "tests/test_eig.py",
    "tests/test_ipw.py",
    "tests/test_long_sessions.py",
    "tests/test_probing.py",
    "tests/test_unified.py",
]
RESEARCH_PACKAGE_CANDIDATES = ("environment.benchmark", "mosaic.benchmark")

# Phase 6-10 result trees that this script must never modify.
PROTECTED_DIRS = [f"experiments/phase{i}" for i in range(6, 11)]

CAUSAL_SCRIPT = "scripts/run_causal_controller.py"
CAUSAL_SUMMARY = "experiments/causal_controller/summary.json"

PYTEST_TIMEOUT_SEC = 1800
CAUSAL_TIMEOUT_SEC = 1200


def fingerprint(directories: list[str]) -> dict[str, tuple[int, int]]:
    """Map each file under the given dirs to (size, mtime_ns)."""
    result: dict[str, tuple[int, int]] = {}
    for rel in directories:
        base = ROOT / rel
        if not base.exists():
            continue
        for path in sorted(base.rglob("*")):
            if path.is_file():
                stat = path.stat()
                result[str(path.relative_to(ROOT))] = (stat.st_size, stat.st_mtime_ns)
    return result


def research_package() -> str | None:
    """Return the importable research-package module name, or None."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    for candidate in RESEARCH_PACKAGE_CANDIDATES:
        try:
            importlib.import_module(candidate)
            return candidate
        except Exception:
            continue
    return None


def run_step(label: str, cmd: list[str], timeout: int) -> bool:
    """Run one subprocess step, echoing a trimmed tail of its output."""
    print(f"\n=== {label} ===")
    print("$ " + " ".join(cmd))
    started = time.time()
    try:
        proc = subprocess.run(
            cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout
        )
    except subprocess.TimeoutExpired:
        print(f"FAILED: timed out after {timeout}s")
        return False
    except OSError as exc:
        print(f"FAILED: could not start subprocess: {exc}")
        return False
    tail = (proc.stdout + proc.stderr).strip().splitlines()[-15:]
    if tail:
        print("\n".join(tail))
    elapsed = time.time() - started
    status = "OK" if proc.returncode == 0 else f"FAILED (exit {proc.returncode})"
    print(f"--- {label}: {status} in {elapsed:.0f}s")
    return proc.returncode == 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--episodes", type=int, default=3,
        help="episodes per policy/scenario for the causal-controller run (default: 3)")
    parser.add_argument("--skip-tests", action="store_true",
                        help="skip the research-core pytest subset")
    parser.add_argument("--skip-causal", action="store_true",
                        help="skip the causal-controller experiment")
    args = parser.parse_args()

    print(f"MOSAIC fast reproduction (root: {ROOT})")
    before = fingerprint(PROTECTED_DIRS)
    print(f"Protected Phase 6-10 artefacts: {len(before)} files fingerprinted; "
          "they will be re-checked at the end.")

    artefacts: list[str] = []
    failures: list[str] = []

    # Step 1: research-core tests, only if the package and tests are present.
    if args.skip_tests:
        print("\n=== Research-core tests ===\nSKIPPED (--skip-tests)")
    else:
        package = research_package()
        test_files = [f for f in RESEARCH_TEST_FILES if (ROOT / f).is_file()]
        if package is None:
            print("\n=== Research-core tests ===\nSKIPPED: research package not "
                  f"importable (tried {', '.join(RESEARCH_PACKAGE_CANDIDATES)})")
        elif not test_files:
            print("\n=== Research-core tests ===\nSKIPPED: no research-core test "
                  "files found under tests/")
        else:
            cmd = [sys.executable, "-m", "pytest", *test_files,
                   "-o", "addopts=", "-p", "no:cacheprovider", "-q"]
            if not run_step(f"Research-core tests via {package} "
                            f"({len(test_files)} files)", cmd, PYTEST_TIMEOUT_SEC):
                failures.append("research-core tests")

    # Step 2: short causal-controller experiment (small episode count).
    if args.skip_causal:
        print("\n=== Causal-controller experiment ===\nSKIPPED (--skip-causal)")
    elif not (ROOT / CAUSAL_SCRIPT).is_file():
        print(f"\n=== Causal-controller experiment ===\nSKIPPED: {CAUSAL_SCRIPT} not present")
    else:
        cmd = [sys.executable, CAUSAL_SCRIPT, str(args.episodes)]
        if run_step(f"Causal-controller experiment ({args.episodes} episodes)",
                    cmd, CAUSAL_TIMEOUT_SEC):
            summary = ROOT / CAUSAL_SUMMARY
            if summary.is_file():
                stat = summary.stat()
                digest = hashlib.sha256(summary.read_bytes()).hexdigest()[:12]
                artefacts.append(f"{CAUSAL_SUMMARY} "
                                 f"({stat.st_size} bytes, sha256:{digest})")
            else:
                failures.append(f"causal-controller run did not produce {CAUSAL_SUMMARY}")
        else:
            failures.append("causal-controller experiment")

    # Safety check: Phase 6-10 artefacts must be untouched.
    after = fingerprint(PROTECTED_DIRS)
    protected_ok = before == after
    print("\n=== Safety check: Phase 6-10 artefacts ===")
    if protected_ok:
        print(f"UNCHANGED: all {len(after)} files under "
              f"{', '.join(PROTECTED_DIRS)} untouched.")
    else:
        changed = sorted(set(before) ^ set(after)) + sorted(
            k for k in before if k in after and before[k] != after[k])
        print(f"CHANGED ({len(changed)} files): {changed[:10]}")
        failures.append("protected Phase 6-10 artefacts changed")

    # Summary.
    print("\n=== Summary ===")
    if artefacts:
        print("Artefacts produced:")
        for artefact in artefacts:
            print(f"  - {artefact}")
    else:
        print("Artefacts produced: none (see step log above)")
    if failures:
        print("Failures: " + "; ".join(failures))
        return 1
    print("All executed steps passed; skipped steps are noted above.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
