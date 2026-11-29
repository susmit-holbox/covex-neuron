# SPDX-License-Identifier: Apache-2.0
"""Offline throughput sweep for Qwen3-Embedding-8B with ``LLM.embed()``.

Builds one engine (one compile), then for each prompt length: warms up, embeds
a batch of exact-length token prompts, and records embeddings/s, real tokens/s,
time per prompt and bucket padding. Results go to ``results/offline_<tag>.json``.

The first ``--save-embeddings`` vectors per length go to
``results/emb/<tag>/len<N>.npy`` (same prompts in every run), so a packed run can
be checked against an unpacked one with ``check_embeddings.py``.

    python bench_offline.py --tp 8 --tag main
    python bench_offline.py --tp 8 --tag fix-b4 --variant fix --max-prefills-per-batch 4
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

import env_info
from workloads import (
    MODEL,
    PROMPT_LENGTHS,
    TOKEN_BUCKETS,
    bucket_for,
    default_num_prompts,
    make_token_prompts,
)

RESULTS = Path(__file__).resolve().parent / "results"


def effective_max_num_seqs(max_num_seqs: int, max_prefills_per_batch: int) -> int:
    """The scheduler clamps prefills per step to max_num_seqs, so raise it to fit."""
    return max(max_num_seqs, max_prefills_per_batch)


def build_llm(args):
    from vllm import LLM

    buckets = [b for b in TOKEN_BUCKETS if b <= args.max_tokens]
    max_num_seqs = effective_max_num_seqs(args.max_num_seqs, args.max_prefills_per_batch)
    neuron_config = {
        "num_batched_tokens_buckets": buckets,
        "num_seqs_buckets": [max_num_seqs],
    }
    if args.max_prefills_per_batch:
        # Only understood by branches that carry feat/multi-prefill-per-step.
        neuron_config["max_prefills_per_batch"] = args.max_prefills_per_batch
    t0 = time.perf_counter()
    llm = LLM(
        model=args.model,
        runner="pooling",
        dtype="bfloat16",
        tensor_parallel_size=args.tp,
        max_model_len=args.max_tokens,
        max_num_batched_tokens=args.max_tokens,
        max_num_seqs=max_num_seqs,
        enable_prefix_caching=False,
        additional_config={"neuron_config": neuron_config},
    )
    return llm, time.perf_counter() - t0, neuron_config


def _check_embeddings(outputs) -> dict:
    vec = outputs[0].outputs.embedding
    return {"dim": len(vec), "l2_norm": math.sqrt(sum(x * x for x in vec))}


def save_embeddings(outputs, path: Path, count: int) -> None:
    rows = [o.outputs.embedding for o in outputs[:count]]
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, np.asarray(rows, dtype=np.float32))


def run_point(
    llm, length: int, num_prompts: int, warmup: int, seed: int, emb_path: Path | None, keep: int
) -> dict:
    from vllm.inputs import TokensPrompt

    def prompts(n, s):
        return [TokensPrompt(prompt_token_ids=p) for p in make_token_prompts(n, length, s)]

    llm.embed(prompts(warmup, seed + 1), use_tqdm=False)
    batch = prompts(num_prompts, seed)
    t0 = time.perf_counter()
    outputs = llm.embed(batch, use_tqdm=False)
    wall = time.perf_counter() - t0
    if emb_path is not None and keep:
        save_embeddings(outputs, emb_path, keep)

    bucket = bucket_for(length)
    return {
        "prompt_len": length,
        "num_prompts": num_prompts,
        "wall_s": wall,
        "embeddings_per_s": num_prompts / wall,
        "real_tokens_per_s": num_prompts * length / wall,
        "ms_per_prompt": wall / num_prompts * 1e3,
        # Assumes one prefill per step (fork main); packing branches pad less.
        "bucket": bucket,
        "padding_waste_if_unpacked": (bucket - length) / bucket,
        "sanity": _check_embeddings(outputs),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default=MODEL)
    p.add_argument("--tp", type=int, default=8)
    p.add_argument("--max-tokens", type=int, default=2048, help="largest bucket = max len")
    p.add_argument("--max-num-seqs", type=int, default=4)
    p.add_argument("--max-prefills-per-batch", type=int, default=0)
    p.add_argument("--lengths", type=int, nargs="+", default=PROMPT_LENGTHS)
    p.add_argument("--num-prompts", type=int, default=0, help="0 = auto per length")
    p.add_argument("--warmup", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default="run")
    p.add_argument("--variant", default="main", help="code under test: main, susmit, fix, ...")
    p.add_argument("--save-embeddings", type=int, default=32, help="vectors kept per length")
    a = p.parse_args()

    llm, startup_s, neuron_config = build_llm(a)
    rows = []
    for length in a.lengths:
        if length > a.max_tokens:
            continue
        n = a.num_prompts or default_num_prompts(length)
        emb_path = RESULTS / "emb" / a.tag / f"len{length}.npy"
        row = run_point(llm, length, n, a.warmup, a.seed, emb_path, a.save_embeddings)
        rows.append(row)
        print(
            f"len={length:5d}  n={n:5d}  {row['embeddings_per_s']:8.1f} emb/s"
            f"  {row['real_tokens_per_s']:10,.0f} tok/s  {row['ms_per_prompt']:7.2f} ms/prompt"
            f"  pad(unpacked)={row['padding_waste_if_unpacked']:.0%}",
            flush=True,
        )

    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"offline_{a.tag}.json"
    out.write_text(
        json.dumps(
            {
                "kind": "offline",
                "tag": a.tag,
                "variant": a.variant,
                "args": vars(a),
                "neuron_config": neuron_config,
                "startup_s": startup_s,
                "env": env_info.collect(),
                "rows": rows,
            },
            indent=2,
        )
    )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
