# SPDX-License-Identifier: Apache-2.0
"""Request batching for packed-step profiles. CPU only."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import profile_device  # noqa: E402


def test_batches_split_prompts_per_request():
    groups = profile_device.batches([[1], [2], [3], [4], [5]], 2)
    assert [len(g) for g in groups] == [2, 2, 1]


def test_profiled_steps_are_capped():
    # 4/step at 32 tokens: 16 prompts = 4 steps. At 2048 tokens only 1 fits per step.
    assert profile_device.prompts_to_profile(32, 4) == 16
    assert profile_device.prompts_to_profile(2048, 8) == profile_device.MAX_STEPS
    assert profile_device.prompts_to_profile(128, 1) == 4
