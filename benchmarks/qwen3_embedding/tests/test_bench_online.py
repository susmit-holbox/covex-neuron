# SPDX-License-Identifier: Apache-2.0
"""Run the online sweep against a fake /v1/embeddings server (no Neuron needed).

The fake server mimics fork main: one prompt per step, padded up to its bucket,
and counts padding in the same Prometheus histogram the real scheduler exports.
"""

import asyncio
import sys
from argparse import Namespace
from pathlib import Path

import pytest
from aiohttp import web

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import bench_online as bo  # noqa: E402
from workloads import bucket_for  # noqa: E402


def _fake_app() -> web.Application:
    state = {"padded": 0, "steps": 0}

    async def embeddings(request):
        body = await request.json()
        tokens = body["input"][0]
        state["padded"] += bucket_for(len(tokens))
        state["steps"] += 1
        await asyncio.sleep(0.001)
        return web.json_response({"data": [{"embedding": [0.0] * 8}]})

    async def metrics(request):
        name = "vllm_neuron:num_batched_tokens_padding"
        text = (
            f'{name}_sum{{model_name="m",bucket_name="prefill_s128"}} {state["padded"]}\n'
            f'{name}_count{{model_name="m",bucket_name="prefill_s128"}} {state["steps"]}\n'
        )
        return web.Response(text=text)

    app = web.Application()
    app.router.add_post("/v1/embeddings", embeddings)
    app.router.add_get("/metrics", metrics)
    return app


def test_parse_padding_sums_buckets():
    text = (
        'vllm_neuron:num_batched_tokens_padding_sum{bucket_name="a"} 256.0\n'
        'vllm_neuron:num_batched_tokens_padding_sum{bucket_name="b"} 512.0\n'
        'vllm_neuron:num_batched_tokens_padding_count{bucket_name="a"} 2.0\n'
        "# HELP something else\n"
    )
    assert bo.parse_padding(text) == {"padded_tokens": 768.0, "steps": 2.0}


def test_percentile():
    assert bo.percentile([1, 2, 3, 4, 5], 0.5) == 3
    assert bo.percentile([10.0], 0.99) == 10.0


def test_sweep_against_fake_server(unused_tcp_port):
    async def go():
        runner = web.AppRunner(_fake_app())
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", unused_tcp_port).start()
        try:
            args = Namespace(
                base_url=f"http://127.0.0.1:{unused_tcp_port}",
                model="m",
                lengths=[32, 300],
                concurrency=[1, 4],
                requests_per_slot=2,
                min_requests=8,
                warmup=2,
                timeout=30,
                seed=0,
            )
            return await bo.sweep(args)
        finally:
            await runner.cleanup()

    rows = asyncio.run(go())
    assert len(rows) == 4 and all(r["errors"] == 0 for r in rows)
    short = next(r for r in rows if r["prompt_len"] == 32)
    assert short["padding_waste"] == pytest.approx(0.75)  # 32 of 128
    assert short["prompts_per_step"] == pytest.approx(1.0)
    long = next(r for r in rows if r["prompt_len"] == 300)
    assert long["padding_waste"] == pytest.approx(212 / 512)


@pytest.fixture
def unused_tcp_port():
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]
