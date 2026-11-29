# SPDX-License-Identifier: Apache-2.0
"""Summing device time over the graphs of one capture. CPU only, illustrative numbers."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import summarize_profiles as sp  # noqa: E402


def test_combine_sums_times_and_weights_mfu():
    # A 1-prompt step graph (10 ms, MFU 2%) and a 3-prompt step graph (30 ms, MFU 6%).
    parts = [
        {"total_exec_time": 0.010, "cc_op_time": 0.003, "mfu_estimated_percent": 2.0},
        {"total_exec_time": 0.030, "cc_op_time": 0.009, "mfu_estimated_percent": 6.0},
    ]
    out = sp.combine(parts)
    assert out["total_exec_time"] == pytest.approx(0.040)
    assert out["cc_op_time"] == pytest.approx(0.012)
    assert out["mfu_estimated_percent"] == pytest.approx(5.0)
    assert out["neffs"] == 2
