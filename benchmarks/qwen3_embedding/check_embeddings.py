# SPDX-License-Identifier: Apache-2.0
"""Check that two runs gave the same embeddings for the same prompts.

Packing several prompts into one step must not change any prompt's vector.
``bench_offline.py`` saves the first vectors per length to
``results/emb/<tag>/len<N>.npy`` (same prompts in every run); this compares a
reference run (one prompt per step) with a test run, prompt by prompt.

    python check_embeddings.py main-tp8-b1 fix-tp8-b4
    python check_embeddings.py main-tp8-b1 susmit-tp8-b4 --min-cos 0.999

Exits 1 if any prompt's cosine similarity falls below ``--min-cos``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

EMB = Path(__file__).resolve().parent / "results" / "emb"


def cosine_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosine similarity of row i of ``a`` with row i of ``b``."""
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    num = (a * b).sum(axis=1)
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return num / np.maximum(den, 1e-30)


def compare(ref_dir: Path, test_dir: Path) -> list[dict]:
    """One row per prompt length saved by both runs."""
    rows = []
    for ref_file in sorted(ref_dir.glob("len*.npy"), key=lambda p: int(p.stem[3:])):
        test_file = test_dir / ref_file.name
        if not test_file.exists():
            continue
        a, b = np.load(ref_file), np.load(test_file)
        n = min(len(a), len(b))
        cos = cosine_rows(a[:n], b[:n])
        rows.append(
            {
                "prompt_len": int(ref_file.stem[3:]),
                "prompts": n,
                "min_cos": float(cos.min()),
                "mean_cos": float(cos.mean()),
                "worst_prompt": int(cos.argmin()),
                "max_abs_diff": float(np.abs(a[:n] - b[:n]).max()),
            }
        )
    return rows


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("ref", help="tag of the reference run (one prompt per step)")
    p.add_argument("test", help="tag of the run to check")
    p.add_argument("--min-cos", type=float, default=0.999)
    p.add_argument("--emb-dir", type=Path, default=EMB)
    a = p.parse_args()

    rows = compare(a.emb_dir / a.ref, a.emb_dir / a.test)
    if not rows:
        print(f"no common lengths under {a.emb_dir}/{{{a.ref},{a.test}}}", file=sys.stderr)
        return 1
    ok = all(r["min_cos"] >= a.min_cos for r in rows)
    for r in rows:
        flag = "ok" if r["min_cos"] >= a.min_cos else "MISMATCH"
        print(
            f"len={r['prompt_len']:5d}  n={r['prompts']:3d}  min cos={r['min_cos']:.6f}"
            f"  mean={r['mean_cos']:.6f}  max|diff|={r['max_abs_diff']:.2e}  {flag}"
        )
    out = a.emb_dir.parent / f"emb_check_{a.ref}_vs_{a.test}.json"
    out.write_text(json.dumps({"ref": a.ref, "test": a.test, "min_cos": a.min_cos,
                               "pass": ok, "rows": rows}, indent=2))
    print(f"{'PASS' if ok else 'FAIL'}  wrote {out}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
