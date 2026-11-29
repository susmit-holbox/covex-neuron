# SPDX-License-Identifier: Apache-2.0
"""Run-matrix report from fake runs. CPU only. Numbers are illustrative."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import compare  # noqa: E402


def _run(results: Path, tag: str, variant: str, tp: int, per_step: int, tps128: float) -> None:
    results.mkdir(parents=True, exist_ok=True)
    (results / f"offline_{tag}.json").write_text(json.dumps({
        "tag": tag, "variant": variant,
        "args": {"tp": tp, "max_prefills_per_batch": per_step},
        "env": {"env": {"NEURON_LOGICAL_NC_CONFIG": "2"}},
        "rows": [{"prompt_len": 128, "embeddings_per_s": tps128 / 128,
                  "real_tokens_per_s": tps128}],
    }))


def test_matrix_chips_speedup_and_chip_only(tmp_path):
    results, profiles = tmp_path / "results", tmp_path / "profiles"
    _run(results, "main-tp8-b1", "main", 8, 0, 6000.0)
    _run(results, "fix-tp8-b4", "fix", 8, 4, 18000.0)
    _run(results, "main-tp4-b1", "main", 4, 0, 4000.0)
    d = profiles / "fix-tp8-b4" / "len128"
    d.mkdir(parents=True)
    # 8 prompts of 128 tokens took 0.064 s of device time -> 16,000 tok/s.
    (d / "summary.json").write_text(json.dumps({"x": {"total_exec_time": 0.064}}))
    (d / "capture.json").write_text(json.dumps({"requests": 8}))

    rows = compare.collect(results, profiles)
    compare.add_speedup(rows, "main")
    by_tag = {r["tag"]: r for r in rows}

    assert by_tag["main-tp8-b1"]["config"].chips == 2
    assert by_tag["main-tp4-b1"]["config"].chips == 1
    assert by_tag["fix-tp8-b4"]["tps_per_chip"] == pytest.approx(9000.0)
    assert by_tag["fix-tp8-b4"]["speedup"] == pytest.approx(3.0)
    assert by_tag["main-tp4-b1"]["speedup"] == pytest.approx(1.0)  # vs its own chip count
    assert by_tag["fix-tp8-b4"]["chip_only_tps"] == pytest.approx(16000.0)
    assert by_tag["main-tp8-b1"]["chip_only_tps"] is None


def test_report_flags_embedding_mismatch(tmp_path):
    results = tmp_path / "results"
    _run(results, "main-tp8-b1", "main", 8, 0, 6000.0)
    (results / "emb_check_main-tp8-b1_vs_susmit-tp8-b4.json").write_text(json.dumps({
        "ref": "main-tp8-b1", "test": "susmit-tp8-b4", "pass": False,
        "rows": [{"min_cos": 0.91}, {"min_cos": 0.99}],
    }))
    rows = compare.collect(results, tmp_path / "profiles")
    compare.add_speedup(rows, "main")
    md = compare.report(rows, compare.emb_checks(results), "main")
    assert "| susmit-tp8-b4 | main-tp8-b1 | 0.910000 | **MISMATCH** |" in md


def test_truncated_capture_gives_no_chip_only(tmp_path):
    d = tmp_path / "t" / "len2048"
    d.mkdir(parents=True)
    (d / "summary.json").write_text(json.dumps({"x": {"total_exec_time": 0.7, "truncated": True}}))
    assert compare.chip_only_tps(tmp_path, "t", 2048) is None
