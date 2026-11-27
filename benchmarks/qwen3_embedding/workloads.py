# SPDX-License-Identifier: Apache-2.0
"""Shared settings for the Qwen3-Embedding-8B prefill benchmarks.

Everything the other scripts agree on lives here: the model shape, the bucket
list, the sweep grids, and a prompt builder that produces token sequences of an
exact length (so a "512-token" run really is 512 tokens).
"""

from __future__ import annotations

import bisect
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

MODEL = "Qwen/Qwen3-Embedding-8B"

# Prefill buckets from docs/tutorials/tutorial-qwen3-embedding-8b.md. The largest
# bucket must equal --max-num-batched-tokens (see the repo CLAUDE.md).
TOKEN_BUCKETS = [128, 256, 512, 1024, 2048, 4096]

# Prompt lengths to sweep: query, sentence, an off-bucket passage (300 -> 512
# bucket, shows padding), passage, long document.
PROMPT_LENGTHS = [32, 128, 300, 512, 2048]

# Concurrency levels for the online sweep.
CONCURRENCY = [1, 4, 16, 64]

# Token ids drawn for synthetic prompts. Qwen3's vocab has ~151k entries; the
# special tokens sit above 151643, so stay well below that.
_TOKEN_ID_RANGE = (1_000, 100_000)


@dataclass(frozen=True)
class ModelShape:
    """The numbers that set kernel shapes and FLOPs for a Qwen3 dense model."""

    hidden: int = 4096
    layers: int = 36
    q_heads: int = 32
    kv_heads: int = 8
    head_dim: int = 128
    intermediate: int = 12288
    vocab: int = 151_665
    bytes_per_param: int = 2  # BF16

    @classmethod
    def from_hf_config(cls, path: str | Path) -> "ModelShape":
        """Read the shape from a HuggingFace config.json."""
        cfg = json.loads(Path(path).read_text())
        return cls(
            hidden=cfg["hidden_size"],
            layers=cfg["num_hidden_layers"],
            q_heads=cfg["num_attention_heads"],
            kv_heads=cfg["num_key_value_heads"],
            head_dim=cfg.get("head_dim", cfg["hidden_size"] // cfg["num_attention_heads"]),
            intermediate=cfg["intermediate_size"],
            vocab=cfg["vocab_size"],
        )

    def per_rank(self, tp: int) -> dict[str, int]:
        """Shapes one tensor-parallel rank sees (what a kernel actually runs on)."""
        return {
            "q_heads": self.q_heads // tp,
            "kv_heads": max(1, self.kv_heads // tp),
            "intermediate": self.intermediate // tp,
            "hidden": self.hidden,
        }

    def to_dict(self) -> dict:
        return asdict(self)


QWEN3_EMBEDDING_8B = ModelShape()


def bucket_for(num_tokens: int, buckets: list[int] = TOKEN_BUCKETS) -> int:
    """Smallest bucket that holds ``num_tokens`` (what the compiled graph runs at)."""
    i = bisect.bisect_left(buckets, num_tokens)
    if i == len(buckets):
        raise ValueError(f"{num_tokens} tokens exceed the largest bucket {buckets[-1]}")
    return buckets[i]


def padding_waste(num_tokens: int, buckets: list[int] = TOKEN_BUCKETS) -> float:
    """Fraction of the bucket that is padding, e.g. 300 tokens in 512 -> 0.414."""
    b = bucket_for(num_tokens, buckets)
    return (b - num_tokens) / b


def make_token_prompts(num_prompts: int, length: int, seed: int = 0) -> list[list[int]]:
    """``num_prompts`` random token-id sequences of exactly ``length`` tokens.

    Token ids (not text) are used so the length is exact and no tokenizer is
    needed on the client. Embedding speed does not depend on which tokens are
    used, only on how many.
    """
    rng = random.Random(seed)
    lo, hi = _TOKEN_ID_RANGE
    return [[rng.randrange(lo, hi) for _ in range(length)] for _ in range(num_prompts)]


def default_num_prompts(length: int, target_tokens: int = 262_144) -> int:
    """Enough prompts for a stable throughput number (~256k tokens per point)."""
    return max(64, min(4096, target_tokens // length))
