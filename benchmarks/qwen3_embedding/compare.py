# SPDX-License-Identifier: Apache-2.0
"""Side-by-side TPS for every run: code variant x chips x prompts per step x length.

Reads ``results/offline_*.json`` (``bench_offline.py``), the device profiles in
``profiles/<tag>/len<N>/`` and the embedding checks ``results/emb_check_*.json``,
then writes ``results/matrix.md`` and ``results/matrix_tps.png``.

    python compare.py
    python compare.py --baseline main --results-dir ... --profiles-dir ...

TPS here is real input tokens per second (embeddings have no output tokens):

* end to end: prompt tokens / wall clock of ``LLM.embed()``
* per chip:   end to end / chips used (chips = TP x LNC / 8 physical cores)
* chip-only:  prompt tokens / device busy time per prompt (Neuron profile), i.e.
              what a kernel-only timing of the same graph would report
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402

from summarize import INK, INK_2, SERIES, _plain_log_axis, _style  # noqa: E402

HERE = Path(__file__).resolve().parent
PHYSICAL_CORES_PER_CHIP = 8  # Trn2


@dataclass(frozen=True, order=True)
class Config:
    variant: str
    chips: float
    per_step: int  # max prompts packed into one step (1 = fork main behaviour)

    @property
    def label(self) -> str:
        chips = f"{self.chips:g} chip" + ("s" if self.chips != 1 else "")
        return f"{self.variant} · {chips} · {self.per_step}/step"


def config_of(run: dict) -> Config:
    args = run["args"]
    lnc = int(run.get("env", {}).get("env", {}).get("NEURON_LOGICAL_NC_CONFIG") or 2)
    return Config(
        variant=run.get("variant", "main"),
        chips=args["tp"] * lnc / PHYSICAL_CORES_PER_CHIP,
        per_step=max(1, args.get("max_prefills_per_batch") or 1),
    )


def chip_only_tps(profiles: Path, tag: str, length: int) -> float | None:
    """Prompt tokens per second of device busy time, from the profile of one length.

    A summary marked ``"truncated": true`` (the profiler dropped traces, so device
    time is undercounted) gives no number.
    """
    d = profiles / tag / f"len{length}"
    if not (d / "summary.json").exists():
        return None
    summary = next(iter(json.loads((d / "summary.json").read_text()).values()))
    if summary.get("truncated"):
        return None
    cap = d / "capture.json"
    prompts = json.loads(cap.read_text())["requests"] if cap.exists() else 4
    return length * prompts / summary["total_exec_time"]


def collect(results: Path, profiles: Path) -> list[dict]:
    """One row per (run, prompt length). Runs sharing a config are told apart by tag."""
    rows = []
    for path in sorted(results.glob("offline_*.json")):
        run = json.loads(path.read_text())
        cfg = config_of(run)
        for r in run["rows"]:
            chip_only = chip_only_tps(profiles, run["tag"], r["prompt_len"])
            rows.append({
                "config": cfg, "tag": run["tag"], "prompt_len": r["prompt_len"],
                "emb_per_s": r["embeddings_per_s"], "tps": r["real_tokens_per_s"],
                "tps_per_chip": r["real_tokens_per_s"] / cfg.chips,
                "chip_only_tps": chip_only,
            })
    tags_per_config: dict[Config, set[str]] = {}
    for r in rows:
        tags_per_config.setdefault(r["config"], set()).add(r["tag"])
    for r in rows:
        shared = len(tags_per_config[r["config"]]) > 1
        r["label"] = f"{r['config'].label} ({r['tag']})" if shared else r["config"].label
    return rows


def add_speedup(rows: list[dict], baseline: str) -> None:
    """Speedup vs the baseline variant at one prompt per step, same chips and length.

    If several baseline runs exist (e.g. a smoke run), the one with most lengths wins.
    """
    candidates = [r for r in rows
                  if r["config"].variant == baseline and r["config"].per_step == 1]
    lengths_per_tag: dict[str, int] = {}
    for r in candidates:
        lengths_per_tag[r["tag"]] = lengths_per_tag.get(r["tag"], 0) + 1
    base = {}
    for r in sorted(candidates, key=lambda r: lengths_per_tag[r["tag"]]):
        base[(r["config"].chips, r["prompt_len"])] = r["tps"]
    for r in rows:
        ref = base.get((r["config"].chips, r["prompt_len"]))
        r["speedup"] = r["tps"] / ref if ref else None


def emb_checks(results: Path) -> dict[str, dict]:
    """Test tag -> {pass, min_cos, ref} from check_embeddings.py outputs."""
    out = {}
    for p in sorted(results.glob("emb_check_*.json")):
        c = json.loads(p.read_text())
        out[c["test"]] = {"pass": c["pass"], "ref": c["ref"],
                          "min_cos": min(r["min_cos"] for r in c["rows"])}
    return out


def pivot(rows: list[dict], key: str, fmt: str) -> list[str]:
    lengths = sorted({r["prompt_len"] for r in rows})
    labels = [lab for _, lab in sorted({(r["config"], r["label"]) for r in rows
                                        if r.get(key) is not None})]
    cell = {(r["label"], r["prompt_len"]): r.get(key) for r in rows}
    lines = ["| Config | " + " | ".join(f"{n} tok" for n in lengths) + " |",
             "|---|" + "---:|" * len(lengths)]
    for lab in labels:
        vals = [cell.get((lab, n)) for n in lengths]
        lines.append(f"| {lab} | "
                     + " | ".join("–" if v is None else format(v, fmt) for v in vals) + " |")
    return lines


def chart(rows: list[dict], path: Path) -> None:
    """TPS per chip vs prompt length, one panel per chip count, one line per config."""
    def key(c: Config) -> tuple[str, int]:
        return c.variant, c.per_step

    chip_counts = sorted({r["config"].chips for r in rows})
    # Fixed order, baseline first, so a config keeps its colour across panels and runs.
    series = sorted({key(r["config"]) for r in rows}, key=lambda s: (s[0] != "main", s))
    color = {s: SERIES[i % len(SERIES)] for i, s in enumerate(series)}
    fig, axes = plt.subplots(1, len(chip_counts), figsize=(5.2 * len(chip_counts), 3.8),
                             dpi=150, sharey=True, squeeze=False)
    for ax, chips in zip(axes[0], chip_counts):
        for s in series:
            pts = sorted((r["prompt_len"], r["tps_per_chip"]) for r in rows
                         if r["config"].chips == chips and key(r["config"]) == s)
            if pts:
                ax.plot(*zip(*pts), marker="o", markersize=4, linewidth=2, color=color[s],
                        label=f"{s[0]} · {s[1]}/step")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        _plain_log_axis(ax, "y")
        ax.tick_params(which="minor", length=0)
        ax.set_xticks(sorted({r["prompt_len"] for r in rows}))
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        _style(ax, f"{chips:g} chip" + ("s" if chips != 1 else ""), "prompt length (tokens)",
               "real tokens/s per chip" if ax is axes[0][0] else "")
    axes[0][-1].legend(frameon=False, fontsize=8, labelcolor=INK)
    fig.suptitle("Throughput per chip (end to end)", x=0.01, ha="left", color=INK)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def report(rows: list[dict], checks: dict[str, dict], baseline: str) -> str:
    md = ["# Qwen3-Embedding-8B: run matrix", "",
          "TPS = real input tokens per second. Configs read `variant · chips · prompts per step`.",
          "", "![tps per chip](matrix_tps.png)", "",
          "## TPS end to end", "", *pivot(rows, "tps", ",.0f"), "",
          "## TPS per chip", "", *pivot(rows, "tps_per_chip", ",.0f"), "",
          "## Chip-only TPS (device busy time from the profile)", "",
          *pivot(rows, "chip_only_tps", ",.0f"), "",
          f"## Speedup vs {baseline} at 1/step on the same chips", "",
          *pivot(rows, "speedup", ".2f"), ""]
    if checks:
        md += ["## Embeddings match one prompt per step?", "",
               "| Run | Reference | Worst cosine | Result |", "|---|---|---:|---|"]
        for tag, c in checks.items():
            md.append(f"| {tag} | {c['ref']} | {c['min_cos']:.6f} | "
                      f"{'pass' if c['pass'] else '**MISMATCH**'} |")
        md.append("")
    md += ["Chip-only is measured on rank 0 for the whole TP group; dividing it by chips "
           "gives chip-only per chip. Speed numbers only count when the embedding check passes.",
           ""]
    return "\n".join(md)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--baseline", default="main")
    p.add_argument("--results-dir", type=Path, default=HERE / "results")
    p.add_argument("--profiles-dir", type=Path, default=HERE / "profiles")
    a = p.parse_args()

    rows = collect(a.results_dir, a.profiles_dir)
    if not rows:
        raise SystemExit(f"no offline runs in {a.results_dir}")
    add_speedup(rows, a.baseline)
    chart(rows, a.results_dir / "matrix_tps.png")
    out = a.results_dir / "matrix.md"
    out.write_text(report(rows, emb_checks(a.results_dir), a.baseline))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
