"""Regenerate the committed site/data/ assets from the offline generators.

Single reproducibility entry point. Discovers every ``offline/gen_*.py`` and runs
it in a fresh interpreter (exactly as the per-generator docstrings document), then
reports which committed assets changed. Each generator stays independently runnable;
this only orchestrates them.

Always use the local venv interpreter so the pinned deps in requirements.txt apply:

    .venv/Scripts/python.exe offline/regenerate_all.py            # all assets
    .venv/Scripts/python.exe offline/regenerate_all.py shapley    # one or more by name
    .venv/Scripts/python.exe offline/regenerate_all.py --list     # list known generators
"""
from __future__ import annotations

import hashlib
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

OFFLINE = Path(__file__).parent
DATA = OFFLINE.parent / "site" / "data"


@dataclass
class Result:
    """Outcome of running one generator.

    Attributes:
        name: Demo name (the ``<name>`` in ``gen_<name>.py``).
        ok: Whether the generator exited 0.
        status: Human label for the asset change: ``new``, ``changed``,
            ``unchanged``, or ``-`` when the run failed.
        size: Size in bytes of the asset after the run, or 0 if missing.
        output: Captured stdout+stderr from the generator.
    """

    name: str
    ok: bool
    status: str
    size: int
    output: str


def _digest(path: Path) -> str | None:
    """Return the SHA-256 hex digest of ``path``, or None if it does not exist."""
    if not path.exists():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def discover() -> dict[str, Path]:
    """Map each demo name to its generator script, sorted by name.

    Returns:
        Mapping of ``<name>`` to the ``offline/gen_<name>.py`` path.
    """
    gens = sorted(OFFLINE.glob("gen_*.py"))
    return {p.stem[len("gen_") :]: p for p in gens}


def run_one(name: str, script: Path) -> Result:
    """Run a single generator in a fresh interpreter and classify its asset change.

    Args:
        name: Demo name.
        script: Path to the generator script.

    Returns:
        The :class:`Result` for this generator.
    """
    asset = DATA / f"{name}.json"
    before = _digest(asset)

    proc = subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        cwd=str(OFFLINE.parent),
    )
    output = (proc.stdout + proc.stderr).strip()

    if proc.returncode != 0:
        return Result(name, ok=False, status="-", size=0, output=output)

    after = _digest(asset)
    if after is None:
        status = "MISSING"  # generator succeeded but wrote no asset of this name
    elif before is None:
        status = "new"
    elif before != after:
        status = "changed"
    else:
        status = "unchanged"
    size = asset.stat().st_size if asset.exists() else 0
    return Result(name, ok=True, status=status, size=size, output=output)


def main(argv: list[str]) -> int:
    """Run the requested generators and print a summary.

    Args:
        argv: CLI arguments after the script name. Empty means all; ``--list``
            prints the known generators; otherwise a subset of demo names.

    Returns:
        Process exit code: 0 if every requested generator succeeded, else 1.
    """
    known = discover()

    if "--list" in argv:
        for name, script in known.items():
            print(f"{name:<24} {script.relative_to(OFFLINE.parent)}")
        return 0

    if argv:
        unknown = [a for a in argv if a not in known]
        if unknown:
            print(f"unknown generator(s): {', '.join(unknown)}")
            print(f"known: {', '.join(known)}")
            return 1
        selected = {name: known[name] for name in argv}
    else:
        selected = known

    print(f"regenerating {len(selected)} asset(s) into {DATA.relative_to(OFFLINE.parent)}\n")
    results: list[Result] = []
    for name, script in selected.items():
        print(f"  running gen_{name}.py ...", flush=True)
        results.append(run_one(name, script))

    print("\nsummary:")
    for r in results:
        flag = "OK  " if r.ok else "FAIL"
        size = f"{r.size:>8} B" if r.size else "       -"
        print(f"  [{flag}] {r.name:<24} {r.status:<10} {size}")

    failures = [r for r in results if not r.ok]
    if failures:
        print(f"\n{len(failures)} generator(s) failed:\n")
        for r in failures:
            print(f"--- gen_{r.name}.py ---\n{r.output}\n")
        return 1

    changed = [r for r in results if r.status in ("changed", "new")]
    print(
        f"\nall {len(results)} ok"
        + (f"; {len(changed)} asset(s) changed: {', '.join(r.name for r in changed)}"
           if changed else "; no assets changed")
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
