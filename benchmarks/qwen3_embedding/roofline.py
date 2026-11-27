# SPDX-License-Identifier: Apache-2.0
"""Roofline estimate for one Qwen3 prefill layer on one tensor-parallel rank.

For each op on the prefill (CTE) path in ``vllm_neuron/model/qwen3/model.py`` it
counts FLOPs and HBM bytes, then estimates time as
``max(FLOPs / peak_flops, bytes / peak_bandwidth)``. The gap between this
estimate and a measured profile is what points at a kernel worth writing.

No hardware needed:
    python roofline.py --tokens 512 --seq-len 512 --tp 8 --lnc 1
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass

from workloads import QWEN3_EMBEDDING_8B, ModelShape, bucket_for


@dataclass(frozen=True)
class Hardware:
    """Peak numbers for ONE physical NeuronCore-v3 (Trn2 chip / 8).

    Spec sheet: Trn2 chip = 667 TFLOPS dense BF16, 2.9 TB/s HBM, 8 NeuronCores.
    The vector/scalar figure is a rough order-of-magnitude guess for
    element-wise work (norms, softmax exp); treat those rows as approximate.
    Collectives use an assumed effective bandwidth; also approximate.
    """

    name: str = "trn2"
    bf16_tflops: float = 667 / 8
    hbm_gbps: float = 2900 / 8
    vector_gelems: float = 1000 / 8  # element-ops per second (G), rough
    collective_gbps: float = 100.0  # effective per-rank, rough

    def scaled(self, lnc: int) -> "Hardware":
        """A logical core of ``lnc`` physical cores has ``lnc``x the resources."""
        return Hardware(
            self.name,
            self.bf16_tflops * lnc,
            self.hbm_gbps * lnc,
            self.vector_gelems * lnc,
            self.collective_gbps,
        )


TRN2 = Hardware()


@dataclass
class OpCost:
    op: str
    engine: str  # tensor | vector | scalar | dma | collective
    flops: float
    bytes: float
    est_us: float = 0.0
    bound: str = ""

    def finish(self, hw: Hardware) -> "OpCost":
        if self.engine == "collective":
            self.est_us = self.bytes / (hw.collective_gbps * 1e9) * 1e6
            self.bound = "link"
            return self
        mem_us = self.bytes / (hw.hbm_gbps * 1e9) * 1e6
        if self.engine == "tensor":
            cmp_us = self.flops / (hw.bf16_tflops * 1e12) * 1e6
        else:
            cmp_us = self.flops / (hw.vector_gelems * 1e9) * 1e6
        self.est_us = max(mem_us, cmp_us)
        self.bound = "compute" if cmp_us >= mem_us else "memory"
        return self


def layer_costs(
    shape: ModelShape,
    tokens: int,
    seq_len: int,
    tp: int,
    lnc: int = 1,
    hw: Hardware = TRN2,
    num_seqs: int = 1,
) -> list[OpCost]:
    """Per-rank cost of one decoder layer for a prefill step.

    Args:
        tokens: tokens in the step as compiled (the bucket size, padding included).
            Linear layers pay for every one of them, padding or not.
        seq_len: tokens per sequence; attention cost grows with seq_len^2.
        tp: tensor-parallel size. lnc: physical cores per rank.
        num_seqs: prompts packed into this step. Fork main schedules one
            prefill per step (``max_prefills_per_batch = 1``).
    """
    b = shape.bytes_per_param
    h = shape.hidden
    r = shape.per_rank(tp)
    q_dim = r["q_heads"] * shape.head_dim
    kv_dim = r["kv_heads"] * shape.head_dim
    qkv_dim = q_dim + 2 * kv_dim
    inter = r["intermediate"]
    t = tokens
    n_seqs = num_seqs
    sp_t = t // tp  # sequence-parallel slice for norms / residual

    ops = [
        # Norm + residual run on the sequence-parallel slice (plain torch today).
        OpCost("input_rmsnorm", "vector", 4 * sp_t * h, 2 * sp_t * h * b),
        OpCost("allgather_attn_in", "collective", 0, (tp - 1) * sp_t * h * b),
        # Fused QKV + QK-norm + RoPE (nkilib qkv).
        OpCost(
            "qkv_proj",
            "tensor",
            2 * t * h * qkv_dim,
            h * qkv_dim * b + t * h * b + t * qkv_dim * b,
        ),
        # Paged KV-cache write (index_put_). Never read back by an embedding model.
        OpCost("kv_cache_write", "dma", 0, 2 * t * kv_dim * b),
        # Causal attention (nkilib attention_cte): QK^T and PV, half the square.
        OpCost(
            "attention_matmul",
            "tensor",
            n_seqs * 2 * 2 * (seq_len * seq_len / 2) * shape.head_dim * r["q_heads"],
            t * (q_dim + 2 * kv_dim + q_dim) * b,
        ),
        OpCost(
            "attention_softmax",
            "scalar",
            n_seqs * 3 * (seq_len * seq_len / 2) * r["q_heads"],
            0,
        ),
        OpCost("o_proj", "tensor", 2 * t * q_dim * h, q_dim * h * b + t * q_dim * b + t * h * b),
        OpCost("reducescatter_attn_out", "collective", 0, (tp - 1) * sp_t * h * b),
        OpCost("post_attn_rmsnorm_residual", "vector", 5 * sp_t * h, 3 * sp_t * h * b),
        OpCost("allgather_mlp_in", "collective", 0, (tp - 1) * sp_t * h * b),
        # SwiGLU MLP (nkilib mlp, CTE mode): gate+up, silu*mul, down.
        OpCost(
            "mlp_gate_up",
            "tensor",
            2 * t * h * 2 * inter,
            2 * h * inter * b + t * h * b + t * 2 * inter * b,
        ),
        OpCost("mlp_silu_mul", "scalar", 4 * t * inter, 3 * t * inter * b),
        OpCost("mlp_down", "tensor", 2 * t * inter * h, inter * h * b + t * inter * b + t * h * b),
        OpCost("reducescatter_mlp_out", "collective", 0, (tp - 1) * sp_t * h * b),
        OpCost("residual_add", "vector", sp_t * h, 3 * sp_t * h * b),
    ]
    rank_hw = hw.scaled(lnc)
    return [o.finish(rank_hw) for o in ops]


def model_estimate(
    shape: ModelShape,
    tokens: int,
    seq_len: int,
    tp: int,
    lnc: int = 1,
    hw: Hardware = TRN2,
    num_seqs: int = 1,
) -> dict:
    """Whole forward pass (all layers) for one prefill step, plus op shares.

    ``tokens`` is the compiled (bucket) size; ``seq_len * num_seqs`` real
    tokens fill it and the rest is padding.
    """
    real_tokens = seq_len * num_seqs
    if real_tokens > tokens:
        raise ValueError(f"{num_seqs} x {seq_len} tokens do not fit a {tokens}-token step")
    ops = layer_costs(shape, tokens, seq_len, tp, lnc, hw, num_seqs)
    layer_us = sum(o.est_us for o in ops)
    step_s = layer_us * shape.layers / 1e6
    return {
        "tokens": tokens,
        "seq_len": seq_len,
        "num_seqs": num_seqs,
        "tp": tp,
        "lnc": lnc,
        "step_ms": step_s * 1e3,
        "real_tokens": real_tokens,
        "padding_waste": (tokens - real_tokens) / tokens,
        "real_tokens_per_s": real_tokens / step_s,
        "embeddings_per_s": num_seqs / step_s,
        "ops": [
            {**asdict(o), "share": o.est_us / layer_us if layer_us else 0.0} for o in ops
        ],
    }


def _print_table(est: dict) -> None:
    print(
        f"T={est['tokens']}  seq_len={est['seq_len']} x {est['num_seqs']}  TP={est['tp']}"
        f"  LNC={est['lnc']}  ->  step {est['step_ms']:.2f} ms,"
        f" {est['real_tokens_per_s']:,.0f} real tok/s, {est['embeddings_per_s']:,.1f} emb/s,"
        f" padding {est['padding_waste']:.0%}"
    )
    print(f"{'op':30s} {'engine':10s} {'GFLOP':>9s} {'MB':>8s} {'us':>8s} {'share':>6s}  bound")
    for o in est["ops"]:
        print(
            f"{o['op']:30s} {o['engine']:10s} {o['flops'] / 1e9:9.2f} {o['bytes'] / 1e6:8.2f}"
            f" {o['est_us']:8.1f} {o['share']:6.1%}  {o['bound']}"
        )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seq-len", type=int, default=512, help="tokens per sequence")
    p.add_argument("--num-seqs", type=int, default=1, help="prompts packed per step (main: 1)")
    p.add_argument("--tokens", type=int, help="tokens per step (default: smallest bucket)")
    p.add_argument("--tp", type=int, default=8)
    p.add_argument("--lnc", type=int, default=1)
    p.add_argument("--config", help="HF config.json to read the model shape from")
    p.add_argument("--json", action="store_true", help="print JSON instead of a table")
    a = p.parse_args()
    shape = ModelShape.from_hf_config(a.config) if a.config else QWEN3_EMBEDDING_8B
    tokens = a.tokens or bucket_for(a.seq_len * a.num_seqs)
    est = model_estimate(shape, tokens, a.seq_len, a.tp, a.lnc, num_seqs=a.num_seqs)
    print(json.dumps(est, indent=2)) if a.json else _print_table(est)


if __name__ == "__main__":
    main()
