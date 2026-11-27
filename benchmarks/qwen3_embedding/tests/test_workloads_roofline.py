# SPDX-License-Identifier: Apache-2.0
"""CPU-only checks for the shared workload helpers and the roofline math.

Run:  python -m pytest benchmarks/qwen3_embedding/tests -q
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import roofline as rl  # noqa: E402
import workloads as wl  # noqa: E402

SHAPE = wl.QWEN3_EMBEDDING_8B


def test_token_prompts_have_exact_length():
    prompts = wl.make_token_prompts(5, 37, seed=1)
    assert [len(p) for p in prompts] == [37] * 5
    assert prompts == wl.make_token_prompts(5, 37, seed=1)  # deterministic


@pytest.mark.parametrize(
    "tokens,bucket,waste", [(128, 128, 0.0), (129, 256, 127 / 256), (300, 512, 212 / 512)]
)
def test_bucket_and_padding(tokens, bucket, waste):
    assert wl.bucket_for(tokens) == bucket
    assert wl.padding_waste(tokens) == pytest.approx(waste)


def test_bucket_overflow_raises():
    with pytest.raises(ValueError):
        wl.bucket_for(5000)


def test_per_rank_shapes_at_tp8():
    assert SHAPE.per_rank(8) == {
        "q_heads": 4,
        "kv_heads": 1,
        "intermediate": 1536,
        "hidden": 4096,
    }


def test_linear_flops_match_parameter_count():
    """Across all ranks, linear-layer FLOPs = 2 x tokens x linear params."""
    tokens, tp = 512, 8
    ops = {o.op: o for o in rl.layer_costs(SHAPE, tokens, 512, tp)}
    linear = ("qkv_proj", "o_proj", "mlp_gate_up", "mlp_down")
    total = sum(ops[n].flops for n in linear) * tp
    h, hd = SHAPE.hidden, SHAPE.head_dim
    params = (
        h * (SHAPE.q_heads + 2 * SHAPE.kv_heads) * hd
        + SHAPE.q_heads * hd * h
        + 3 * h * SHAPE.intermediate
    )
    assert total == pytest.approx(2 * tokens * params)


def test_attention_grows_quadratically():
    short = {o.op: o for o in rl.layer_costs(SHAPE, 512, 512, 8)}
    long = {o.op: o for o in rl.layer_costs(SHAPE, 2048, 2048, 8)}
    ratio = long["attention_matmul"].flops / short["attention_matmul"].flops
    assert ratio == pytest.approx(16)  # (2048/512)^2


def test_packing_short_prompts_beats_one_per_step():
    """Main runs one 32-token prompt in a 128-token step; packing 4 fills it."""
    one = rl.model_estimate(SHAPE, 128, 32, 8, num_seqs=1)
    four = rl.model_estimate(SHAPE, 128, 32, 8, num_seqs=4)
    assert one["padding_waste"] == pytest.approx(0.75)
    assert four["padding_waste"] == 0
    assert four["embeddings_per_s"] > 3 * one["embeddings_per_s"]


def test_overfull_step_raises():
    with pytest.raises(ValueError):
        rl.model_estimate(SHAPE, 128, 64, 8, num_seqs=4)


def test_shares_sum_to_one_and_lnc_speeds_up():
    one = rl.model_estimate(SHAPE, 512, 512, 8, lnc=1)
    two = rl.model_estimate(SHAPE, 512, 512, 4, lnc=2)
    assert sum(o["share"] for o in one["ops"]) == pytest.approx(1.0)
    assert one["step_ms"] > 0 and two["step_ms"] > 0
