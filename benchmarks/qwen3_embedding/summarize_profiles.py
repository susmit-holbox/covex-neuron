# SPDX-License-Identifier: Apache-2.0
"""Device-time summary per capture, over every graph that ran.

A packed run executes a different graph (NEFF) per prompts-per-step value, so
one capture can hold several NEFFs, and ``neuron-explorer view -n <neff> -s
<ntff>`` then fails with "NEFF/NTFF mismatch". Session-directory mode
(``view -d <capture>``) matches the NEFFs itself, so this runs it once per
``profiles/<tag>/len<N>/`` and writes ``summary.json`` (the format
``summarize.py`` and ``compare.py`` read). Several device sessions in one
capture are summed.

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
    out["sessions"] = len(parts)
    return out


def explorer_sessions(capture: Path) -> list[dict]:
    """Device-profile summaries of one capture directory (one per device session)."""
    cmd = ["neuron-explorer", "view", "-d", str(capture),
           "--output-format", "summary-json", "--ignore-system-profile"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        return []
    try:
        return [v for k, v in json.loads(r.stdout).items() if k.startswith("device_profile")]
    except json.JSONDecodeError:
        return []


def summarize_capture(d: Path) -> str:
    if not any(d.rglob("*.ntff")):
        return f"{d}: no ntff"
    parts = [s for s in explorer_sessions(d) if s.get("total_exec_time")]
    if not parts:
        return f"{d}: neuron-explorer gave no summary"
    total = combine(parts)
    (d / "summary.json").write_text(json.dumps({"all_sessions": total}, indent=2))
    return f"{d}: {len(parts)} session(s), {total['total_exec_time'] * 1e3:.1f} ms on device"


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
