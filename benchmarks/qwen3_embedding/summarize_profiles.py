# SPDX-License-Identifier: Apache-2.0
"""Device-time summary per capture, summed over every graph that ran.

A packed run executes a different graph (NEFF) per prompts-per-step value, so
one capture can hold several NEFFs. For each ``profiles/<tag>/len<N>/`` this runs
``neuron-explorer`` once per non-barrier NEFF and writes ``summary.json`` with
the sums (the format ``summarize.py`` and ``compare.py`` read), keeping each
NEFF's own summary as ``summary_<neff>.json``.

    python summarize_profiles.py                    # every tag under profiles/
    python summarize_profiles.py --tags fix-tp8-b4
"""

from __future__ import annotations

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
SUMMED = ("total_exec_time", "cc_op_time", "tensor_engine_active_time", "dma_active_time")


def combine(parts: list[dict]) -> dict:
    """Sum the time fields; MFU weighted by each graph's execution time."""
    out = {k: sum(p.get(k, 0.0) for p in parts) for k in SUMMED}
    total = out["total_exec_time"]
    out["mfu_estimated_percent"] = (
        sum(p.get("mfu_estimated_percent", 0.0) * p.get("total_exec_time", 0.0) for p in parts)
        / total if total else 0.0
    )
    out["neffs"] = len(parts)
    return out


def explorer_summary(neff: Path, ntff: Path) -> dict | None:
    cmd = ["neuron-explorer", "view", "-n", str(neff), "-s", str(ntff),
           "--output-format", "summary-json", "--ignore-system-profile"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        return None
    try:
        return next(iter(json.loads(r.stdout).values()))
    except (json.JSONDecodeError, StopIteration):
        return None


def summarize_capture(d: Path) -> str:
    ntffs = sorted(d.rglob("*.ntff"))
    neffs = [p for p in sorted((d / "neffs").rglob("*.neff")) if not p.name.startswith("barrier")]
    if not ntffs or not neffs:
        return f"{d}: no ntff/neff"
    parts = []
    for neff in neffs:
        s = explorer_summary(neff, ntffs[0])
        if s and s.get("total_exec_time"):
            (d / f"summary_{neff.stem}.json").write_text(json.dumps(s, indent=2))
            parts.append(s)
    if not parts:
        return f"{d}: neuron-explorer gave no summary"
    (d / "summary.json").write_text(json.dumps({"all_neffs": combine(parts)}, indent=2))
    return f"{d}: {len(parts)} graph(s), {combine(parts)['total_exec_time'] * 1e3:.1f} ms on device"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--profiles-dir", type=Path, default=HERE / "profiles")
    p.add_argument("--tags", nargs="*", help="default: every tag")
    a = p.parse_args()
    tags = a.tags or sorted(x.name for x in a.profiles_dir.iterdir() if x.is_dir())
    caps = [d for t in tags for d in sorted((a.profiles_dir / t).glob("len*"))]
    with ThreadPoolExecutor(max_workers=16) as pool:
        for line in pool.map(summarize_capture, caps):
            print(line)


if __name__ == "__main__":
    main()
