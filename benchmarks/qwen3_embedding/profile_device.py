# SPDX-License-Identifier: Apache-2.0
"""Capture one Neuron Runtime profile per prompt length.

Needs a server started with ``PROFILE=1 ./serve.sh`` (mounts /start_profile and
/stop_profile; see docs/guides/how-to-profile-workloads.md). For each length:
warm up, start profiling, send a few requests one at a time, stop profiling,
then move the files the runtime wrote into ``<profile-dir>/len<N>/``.

    PROFILE=1 TAG=main ./serve.sh &
    python profile_device.py --profile-dir profiles/main --lengths 32 512 2048
    neuron-explorer view -d profiles/main/len512     # inspect one shape
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import requests

from workloads import MODEL, PROMPT_LENGTHS, bucket_for, make_token_prompts


def _post(base: str, path: str, **kw) -> requests.Response:
    r = requests.post(f"{base}{path}", timeout=600, **kw)
    r.raise_for_status()
    return r


def _embed(base: str, model: str, tokens: list[int]) -> float:
    t0 = time.perf_counter()
    _post(base, "/v1/embeddings", json={"model": model, "input": [tokens]})
    return time.perf_counter() - t0


def _snapshot(root: Path) -> set[Path]:
    return {p for p in root.iterdir()} if root.exists() else set()


def capture(base: str, model: str, root: Path, length: int, n: int, warmup: int) -> dict:
    for tokens in make_token_prompts(warmup, length, seed=1):
        _embed(base, model, tokens)

    before = _snapshot(root)
    _post(base, "/start_profile")
    lat = [_embed(base, model, t) for t in make_token_prompts(n, length, seed=0)]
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
        "requests": n,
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
    p.add_argument("--requests", type=int, default=4)
    p.add_argument("--warmup", type=int, default=4)
    a = p.parse_args()

    root = Path(a.profile_dir)
    for length in a.lengths:
        info = capture(a.base_url, a.model, root, length, a.requests, a.warmup)
        mean = sum(info["latency_ms"]) / len(info["latency_ms"])
        print(f"len={length:5d} bucket={info['bucket']:5d}  {mean:7.1f} ms/req  files={info['files']}")


if __name__ == "__main__":
    main()
