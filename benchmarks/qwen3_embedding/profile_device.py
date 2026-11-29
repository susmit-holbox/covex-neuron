# SPDX-License-Identifier: Apache-2.0
"""Capture one Neuron Runtime profile per prompt length.

Needs a server started with ``PROFILE=1 ./serve.sh`` (mounts /start_profile and
/stop_profile; see docs/guides/how-to-profile-workloads.md). For each length:
warm up, start profiling, send a few requests one at a time, stop profiling,
then move the files the runtime wrote into ``<profile-dir>/len<N>/``.

``--batch B`` (packing branches) sends ``4 x B`` prompts at once as separate
requests, so the queue stays full and most profiled steps hold B prompts (the
first step only gets what has arrived). ``capture.json`` records the prompt
count, so per-prompt device time is (device time of all graphs) / prompts.
At most ``MAX_STEPS`` steps are profiled per length: on Trn2 a capture of 16-32
2048-token steps lost instruction traces and undercounted device time.

    PROFILE=1 TAG=main ./serve.sh &
    python profile_device.py --profile-dir profiles/main --lengths 32 512 2048
    neuron-explorer view -d profiles/main/len512     # inspect one shape
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from workloads import MODEL, PROMPT_LENGTHS, bucket_for, make_token_prompts


MAX_STEPS = 8


def prompts_to_profile(length: int, batch: int, max_tokens: int = 2048) -> int:
    """4 x batch prompts, but no more than MAX_STEPS full steps' worth."""
    per_step = max(1, min(batch, max_tokens // length))
    return min(4 * max(1, batch), MAX_STEPS * per_step)


def _post(base: str, path: str, **kw) -> requests.Response:
    r = requests.post(f"{base}{path}", timeout=600, **kw)
    r.raise_for_status()
    return r


def _embed(base: str, model: str, prompts: list[list[int]]) -> float:
    t0 = time.perf_counter()
    _post(base, "/v1/embeddings", json={"model": model, "input": prompts})
    return time.perf_counter() - t0


def batches(prompts: list[list[int]], size: int) -> list[list[list[int]]]:
    """Split prompts into requests of ``size`` prompts each (last may be short)."""
    return [prompts[i : i + size] for i in range(0, len(prompts), size)]


def send(base: str, model: str, prompts: list[list[int]], batch: int) -> list[float]:
    """One prompt per request: in order for batch 1, all at once for packing."""
    if batch <= 1:
        return [_embed(base, model, [t]) for t in prompts]
    with ThreadPoolExecutor(max_workers=len(prompts)) as pool:
        return list(pool.map(lambda t: _embed(base, model, [t]), prompts))


def _snapshot(root: Path) -> set[Path]:
    return {p for p in root.iterdir()} if root.exists() else set()


def capture(
    base: str, model: str, root: Path, length: int, n: int, warmup: int, batch: int = 1
) -> dict:
    send(base, model, make_token_prompts(max(warmup, batch), length, seed=1), batch)

    before = _snapshot(root)
    _post(base, "/start_profile")
    lat = send(base, model, make_token_prompts(n, length, seed=0), batch)
    _post(base, "/stop_profile")
    time.sleep(2)  # let the runtime finish writing

    dest = root / f"len{length}"
    dest.mkdir(parents=True, exist_ok=True)
    moved = []
    for p in sorted(_snapshot(root) - before):
        if p == dest or p.name.startswith("len"):
            continue
        shutil.move(str(p), dest / p.name)
        moved.append(p.name)
    info = {
        "prompt_len": length,
        "bucket": bucket_for(length),
        "requests": n,  # prompts profiled: step_breakdown divides by this
        "max_prompts_per_step": batch,
        "latency_ms": [x * 1e3 for x in lat],
        "files": moved,
    }
    (dest / "capture.json").write_text(json.dumps(info, indent=2))
    return info


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--base-url", default="http://localhost:8000")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--profile-dir", required=True, help="same as the server's PROFILE_DIR")
    p.add_argument("--lengths", type=int, nargs="+", default=PROMPT_LENGTHS)
    p.add_argument("--requests", type=int, default=0,
                   help="prompts profiled (0 = 4 x batch, capped at %d steps)" % MAX_STEPS)
    p.add_argument("--max-tokens", type=int, default=2048, help="token budget per step")
    p.add_argument("--batch", type=int, default=1, help="prompts packed per step (server setting)")
    p.add_argument("--warmup", type=int, default=4)
    a = p.parse_args()

    root = Path(a.profile_dir)
    for length in a.lengths:
        n = a.requests or prompts_to_profile(length, a.batch, a.max_tokens)
        info = capture(a.base_url, a.model, root, length, n, a.warmup, a.batch)
        mean = sum(info["latency_ms"]) / len(info["latency_ms"])
        print(f"len={length:5d} batch={a.batch} n={n}  {mean:7.1f} ms/request"
              f"  files={info['files']}")


if __name__ == "__main__":
    main()
