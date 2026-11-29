# SPDX-License-Identifier: Apache-2.0
"""Online latency sweep against a running ``/v1/embeddings`` server.

For each (prompt length, concurrency) it sends a fixed number of single-prompt
requests, keeping ``concurrency`` in flight, and records latency percentiles
and throughput. It also reads the scheduler's padding histogram
(``vllm_neuron:num_batched_tokens_padding``) from ``/metrics`` before and after
each point, giving the measured real-vs-padded token ratio.

    ./serve.sh &                                    # start the server first
    python bench_online.py --tag main
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import statistics
import time
from pathlib import Path

import aiohttp

import env_info
from workloads import CONCURRENCY, MODEL, PROMPT_LENGTHS, make_token_prompts

RESULTS = Path(__file__).resolve().parent / "results"
_PAD_METRIC = "vllm_neuron:num_batched_tokens_padding"
_METRIC_LINE = re.compile(r"^([a-zA-Z_:][\w:]*)(\{[^}]*\})?\s+([0-9.eE+-]+)$")


def parse_padding(metrics_text: str) -> dict[str, float]:
    """Sum the padding histogram over all buckets: total padded tokens and steps."""
    total = {"padded_tokens": 0.0, "steps": 0.0}
    for line in metrics_text.splitlines():
        m = _METRIC_LINE.match(line.strip())
        if not m:
            continue
        name, value = m.group(1), float(m.group(3))
        if name == f"{_PAD_METRIC}_sum":
            total["padded_tokens"] += value
        elif name == f"{_PAD_METRIC}_count":
            total["steps"] += value
    return total


def percentile(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    s = sorted(values)
    k = (len(s) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


async def _metrics(session: aiohttp.ClientSession, base: str) -> dict[str, float]:
    try:
        async with session.get(f"{base}/metrics") as r:
            return parse_padding(await r.text())
    except aiohttp.ClientError:
        return {"padded_tokens": float("nan"), "steps": float("nan")}


async def run_point(
    session: aiohttp.ClientSession,
    base: str,
    model: str,
    length: int,
    concurrency: int,
    num_requests: int,
    seed: int,
) -> dict:
    prompts = make_token_prompts(num_requests, length, seed)
    sem = asyncio.Semaphore(concurrency)
    latencies: list[float] = []
    errors = 0

    async def one(tokens: list[int]) -> None:
        nonlocal errors
        async with sem:
            t0 = time.perf_counter()
            try:
                async with session.post(
                    f"{base}/v1/embeddings", json={"model": model, "input": [tokens]}
                ) as r:
                    body = await r.json()
                    if r.status != 200 or not body.get("data"):
                        errors += 1
                        return
            except aiohttp.ClientConnectionError:
                errors += 1  # counted, so one dropped connection can't end the sweep
                return
            latencies.append(time.perf_counter() - t0)

    before = await _metrics(session, base)
    t0 = time.perf_counter()
    await asyncio.gather(*(one(p) for p in prompts))
    wall = time.perf_counter() - t0
    after = await _metrics(session, base)

    padded = after["padded_tokens"] - before["padded_tokens"]
    steps = after["steps"] - before["steps"]
    real = (num_requests - errors) * length
    ms = [x * 1e3 for x in latencies]
    return {
        "prompt_len": length,
        "concurrency": concurrency,
        "num_requests": num_requests,
        "errors": errors,
        "wall_s": wall,
        "embeddings_per_s": (num_requests - errors) / wall,
        "real_tokens_per_s": real / wall,
        "latency_ms": {
            "mean": statistics.fmean(ms) if ms else float("nan"),
            "p50": percentile(ms, 0.50),
            "p90": percentile(ms, 0.90),
            "p99": percentile(ms, 0.99),
        },
        "steps": steps,
        "prompts_per_step": (num_requests - errors) / steps if steps else float("nan"),
        "padded_tokens": padded,
        "padding_waste": 1 - real / padded if padded else float("nan"),
    }


async def sweep(args) -> list[dict]:
    timeout = aiohttp.ClientTimeout(total=args.timeout)
    # Close idle connections before the server's 5 s keep-alive does, so a
    # request is never sent on a socket the server is closing.
    conn = aiohttp.TCPConnector(limit=max(args.concurrency) + 4, keepalive_timeout=2)
    rows = []
    async with aiohttp.ClientSession(timeout=timeout, connector=conn) as s:
        for length in args.lengths:
            # Warm the bucket this length lands in before timing it.
            await run_point(s, args.base_url, args.model, length, 1, args.warmup, args.seed + 1)
            for c in args.concurrency:
                n = max(args.min_requests, c * args.requests_per_slot)
                row = await run_point(s, args.base_url, args.model, length, c, n, args.seed)
                rows.append(row)
                lat = row["latency_ms"]
                print(
                    f"len={length:5d} conc={c:3d} n={n:4d}  {row['embeddings_per_s']:8.1f} emb/s"
                    f"  p50={lat['p50']:8.1f}ms p99={lat['p99']:8.1f}ms"
                    f"  prompts/step={row['prompts_per_step']:.2f}"
                    f"  padding={row['padding_waste']:.0%}  err={row['errors']}",
                    flush=True,
                )
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--base-url", default="http://localhost:8000")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--lengths", type=int, nargs="+", default=PROMPT_LENGTHS)
    p.add_argument("--concurrency", type=int, nargs="+", default=CONCURRENCY)
    p.add_argument("--requests-per-slot", type=int, default=8)
    p.add_argument("--min-requests", type=int, default=32)
    p.add_argument("--warmup", type=int, default=8)
    p.add_argument("--timeout", type=float, default=600)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default="run")
    a = p.parse_args()

    rows = asyncio.run(sweep(a))
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"online_{a.tag}.json"
    out.write_text(
        json.dumps(
            {"kind": "online", "tag": a.tag, "args": vars(a), "env": env_info.collect(), "rows": rows},
            indent=2,
        )
    )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
