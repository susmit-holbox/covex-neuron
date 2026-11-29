# SPDX-License-Identifier: Apache-2.0
"""Request batching for packed-step profiles. CPU only."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import profile_device  # noqa: E402


def test_batches_split_prompts_per_request():
    groups = profile_device.batches([[1], [2], [3], [4], [5]], 2)
    assert [len(g) for g in groups] == [2, 2, 1]
