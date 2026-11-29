# SPDX-License-Identifier: Apache-2.0
"""Step breakdown from a (fake) neuron-explorer summary. CPU only."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import summarize  # noqa: E402


def test_step_breakdown_divides_by_requests(tmp_path, monkeypatch):
    d = tmp_path / "t" / "len128"
    d.mkdir(parents=True)
    # Illustrative numbers: 4 requests, 48 ms on device of which 12 ms collectives.
    (d / "summary.json").write_text(json.dumps({"device_profile_x": {
        "total_exec_time": 0.048, "cc_op_time": 0.012, "tensor_engine_active_time": 0.02,
        "dma_active_time": 0.03, "mfu_estimated_percent": 0.03}}))
    (d / "capture.json").write_text(json.dumps({"requests": 4}))
    monkeypatch.setattr(summarize, "PROFILES", tmp_path)
    offline = [{"rows": [{"prompt_len": 128, "ms_per_prompt": 20.0}]}]

    (row,) = summarize.step_breakdown("t", offline)

    assert row["device_ms"] == pytest.approx(12.0)
    assert row["cc_ms"] == pytest.approx(3.0)
    assert row["compute_ms"] == pytest.approx(9.0)
    assert row["outside_ms"] == pytest.approx(8.0)


def test_step_breakdown_skips_lengths_without_offline_run(tmp_path, monkeypatch):
    (tmp_path / "t" / "len32").mkdir(parents=True)
    monkeypatch.setattr(summarize, "PROFILES", tmp_path)
    assert summarize.step_breakdown("t", []) == []
