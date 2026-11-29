# SPDX-License-Identifier: Apache-2.0
"""Packed-vs-unpacked embedding comparison. CPU only."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import check_embeddings as ce  # noqa: E402


def _save(root: Path, tag: str, length: int, rows: np.ndarray) -> None:
    (root / tag).mkdir(parents=True, exist_ok=True)
    np.save(root / tag / f"len{length}.npy", rows.astype(np.float32))


def test_identical_runs_match(tmp_path):
    rows = np.random.default_rng(0).normal(size=(8, 16))
    _save(tmp_path, "ref", 128, rows)
    _save(tmp_path, "test", 128, rows)
    (r,) = ce.compare(tmp_path / "ref", tmp_path / "test")
    assert r["min_cos"] == pytest.approx(1.0)


def test_one_corrupted_prompt_is_found(tmp_path):
    """A prompt that 'saw' another prompt's tokens gets a different vector."""
    rng = np.random.default_rng(0)
    ref = rng.normal(size=(8, 16))
    test = ref.copy()
    test[5] = 0.5 * ref[5] + rng.normal(size=16)
    _save(tmp_path, "ref", 32, ref)
    _save(tmp_path, "test", 32, test)
    (r,) = ce.compare(tmp_path / "ref", tmp_path / "test")
    assert r["worst_prompt"] == 5
    assert r["min_cos"] < 0.999


def test_only_common_lengths_are_compared(tmp_path):
    rows = np.ones((2, 4))
    _save(tmp_path, "ref", 32, rows)
    _save(tmp_path, "ref", 2048, rows)
    _save(tmp_path, "test", 2048, rows)
    assert [r["prompt_len"] for r in ce.compare(tmp_path / "ref", tmp_path / "test")] == [2048]
