# SPDX-License-Identifier: Apache-2.0
"""Turn ``results/*.json`` into ``results/report.md`` plus PNG charts.

Works with whatever is present: with no measurements it still writes the
roofline estimate, so it can be checked on a laptop.

    python summarize.py                      # all results/*.json
    python summarize.py --tag lnc2           # one experiment only
    python summarize.py --tp 8 --lnc 2       # roofline settings to compare against

If ``profiles/<tag>/len<N>/summary.json`` exists (``neuron-explorer view
--output-format summary-json``, written by ``run_all.sh``), the report also
splits each measured step into device compute, collectives and time spent
outside the device.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402

from roofline import model_estimate  # noqa: E402
from workloads import PROMPT_LENGTHS, QWEN3_EMBEDDING_8B, bucket_for  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
PROFILES = HERE / "profiles"

# Validated categorical palette (dataviz skill reference, light mode), fixed order.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
# Text on a fill: white only where it clears contrast (blue, green); dark ink elsewhere.
ON_FILL = {"#257de0": "white", "#008a17": "white"}

# Roofline ops folded into a few groups so the stacked bar stays readable.
OP_GROUPS = {
    "MLP": ["mlp_gate_up", "mlp_silu_mul", "mlp_down"],
    "QKV + O proj": ["qkv_proj", "o_proj"],
    "Attention": ["attention_matmul", "attention_softmax"],
    "Collectives": [
        "allgather_attn_in",
        "reducescatter_attn_out",
        "allgather_mlp_in",
        "reducescatter_mlp_out",
    ],
    "Norms + residual": ["input_rmsnorm", "post_attn_rmsnorm_residual", "residual_add"],
    "KV-cache write": ["kv_cache_write"],
}


def _style(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", color=INK, fontsize=12, pad=10)
    ax.set_xlabel(xlabel, color=INK_2)
    ax.set_ylabel(ylabel, color=INK_2)
    ax.tick_params(colors=INK_2, length=0)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)


def _plain_log_axis(ax, axis: str = "y") -> None:
    fmt = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}" if v >= 1 else f"{v:g}")
    target = ax.yaxis if axis == "y" else ax.xaxis
    target.set_major_locator(matplotlib.ticker.LogLocator(base=10, subs=(1, 2, 5)))
    target.set_major_formatter(fmt)
    target.set_minor_formatter(matplotlib.ticker.NullFormatter())


def _label_end(ax, x, y, text):
    ax.annotate(text, (x, y), xytext=(6, 0), textcoords="offset points", va="center",
                color=INK, fontsize=9)


def load(kind: str, tag: str | None = None) -> list[dict]:
    runs = [json.loads(p.read_text()) for p in sorted(RESULTS.glob(f"{kind}_*.json"))]
    return [r for r in runs if tag is None or r.get("tag") == tag]


def step_breakdown(tag: str, offline: list[dict]) -> list[dict]:
    """Split each measured step using the device profile of the same length.

    wall    = offline ms per prompt (one prompt per step on fork main)
    device  = NEFF execution time on the profiled core, per request
    cc      = collective ops inside that execution
    outside = wall - device: host scheduling, launch, input/output copies, syncs
    """
    wall = {r["prompt_len"]: r["ms_per_prompt"] for run in offline for r in run["rows"]}
    rows = []
    for d in sorted((PROFILES / tag).glob("len*"), key=lambda p: int(p.name[3:])):
        summ, cap = d / "summary.json", d / "capture.json"
        n = int(d.name[3:])
        if not summ.exists() or n not in wall:
            continue
        s = next(iter(json.loads(summ.read_text()).values()))
        reqs = json.loads(cap.read_text())["requests"] if cap.exists() else 4
        device = s["total_exec_time"] * 1e3 / reqs
        cc = s["cc_op_time"] * 1e3 / reqs
        rows.append({
            "prompt_len": n, "wall_ms": wall[n], "device_ms": device, "cc_ms": cc,
            "compute_ms": device - cc, "outside_ms": max(0.0, wall[n] - device),
            "tensor_active_ms": s["tensor_engine_active_time"] * 1e3 / reqs,
            "dma_active_ms": s["dma_active_time"] * 1e3 / reqs,
            "mfu": s["mfu_estimated_percent"],
        })
    return rows


BREAKDOWN_PARTS = [
    ("compute_ms", "Device: compute + data movement"),
    ("cc_ms", "Device: collectives"),
    ("outside_ms", "Outside the device (host, launch, sync)"),
]


def chart_breakdown(rows: list[dict], tag: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 3.6), dpi=150)
    labels = [f"{r['prompt_len']} tok" for r in rows]
    left = [0.0] * len(rows)
    for i, (key, name) in enumerate(BREAKDOWN_PARTS):
        vals = [r[key] for r in rows]
        ax.barh(labels, vals, left=left, color=SERIES[i], edgecolor="white", linewidth=2,
                height=0.6, label=name)
        for j, v in enumerate(vals):
            if v / rows[j]["wall_ms"] >= 0.12:
                ax.text(left[j] + v / 2, j, f"{v:.1f}", ha="center", va="center",
                        color=ON_FILL.get(SERIES[i], INK), fontsize=8)
        left = [a + b for a, b in zip(left, vals)]
    for j, r in enumerate(rows):
        ax.text(left[j], j, f"  {r['wall_ms']:.1f} ms", va="center", color=INK, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, max(left) * 1.15)
    _style(ax, f"Where one measured step goes ({tag})", "ms per step (one prompt per step)", "")
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper center",
              bbox_to_anchor=(0.5, -0.2), labelcolor=INK)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def roofline_rows(tp: int, lnc: int, lengths: list[int]) -> list[dict]:
    rows = []
    for n in lengths:
        main = model_estimate(QWEN3_EMBEDDING_8B, bucket_for(n), n, tp, lnc, num_seqs=1)
        packed_seqs = max(1, bucket_for(n) // n)
        packed = model_estimate(QWEN3_EMBEDDING_8B, bucket_for(n), n, tp, lnc, num_seqs=packed_seqs)
        rows.append({"prompt_len": n, "main": main, "packed": packed})
    return rows


def chart_throughput(roof, offline, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
    xs = [r["prompt_len"] for r in roof]
    series = [("Estimate, 1 prompt/step", [r["main"]["embeddings_per_s"] for r in roof], xs, "--")]
    series.append(("Estimate, packed", [r["packed"]["embeddings_per_s"] for r in roof], xs, ":"))
    for run in offline:
        rows = run["rows"]
        series.insert(0, (f"Measured ({run['tag']})", [r["embeddings_per_s"] for r in rows],
                          [r["prompt_len"] for r in rows], "-"))
    labelled: list[float] = []
    for i, (name, ys, x, ls) in enumerate(series):
        c = SERIES[i % len(SERIES)]
        ax.plot(x, ys, ls, color=c, linewidth=2, marker="o", markersize=5, label=name)
        if all(abs(ys[0] - v) / v > 0.15 for v in labelled):
            ax.annotate(f"{ys[0]:,.0f}", (x[0], ys[0]), xytext=(-8, 0),
                        textcoords="offset points", ha="right", va="center",
                        color=INK, fontsize=9)
            labelled.append(ys[0])
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(xs, [str(x) for x in xs])
    ax.set_xlim(xs[0] / 1.6, xs[-1] * 1.25)
    _plain_log_axis(ax)
    _style(ax, "Embeddings per second vs prompt length", "prompt length (tokens)",
           "embeddings / s (log)")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def chart_latency(online, path: Path) -> bool:
    if not online:
        return False
    run = online[-1]
    by_len = defaultdict(list)
    for r in run["rows"]:
        by_len[r["prompt_len"]].append(r)
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
    labelled: list[float] = []
    for i, (n, rows) in enumerate(sorted(by_len.items())):
        rows.sort(key=lambda r: r["concurrency"])
        x = [r["concurrency"] for r in rows]
        y = [r["latency_ms"]["p50"] for r in rows]
        ax.plot(x, y, color=SERIES[i], linewidth=2, marker="o", markersize=5, label=f"{n} tok")
        # Lines that end on top of each other keep only the legend, not a clashing label.
        if all(abs(y[-1] - v) / v > 0.15 for v in labelled):
            _label_end(ax, x[-1], y[-1], f"{n} tok")
            labelled.append(y[-1])
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    xs = sorted({r["concurrency"] for r in run["rows"]})
    ax.set_xticks(xs, [str(x) for x in xs])
    _plain_log_axis(ax)
    _style(ax, f"Median latency vs concurrency ({run['tag']})", "requests in flight",
           "p50 latency, ms (log)")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return True


def group_shares(est: dict) -> dict[str, float]:
    share = {o["op"]: o["share"] for o in est["ops"]}
    return {g: sum(share[o] for o in ops) for g, ops in OP_GROUPS.items()}


def chart_op_share(roof, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 3.6), dpi=150)
    labels = [f"{r['prompt_len']} tok" for r in roof]
    left = [0.0] * len(roof)
    for i, g in enumerate(OP_GROUPS):
        vals = [group_shares(r["main"])[g] * 100 for r in roof]
        ax.barh(labels, vals, left=left, color=SERIES[i], edgecolor="white", linewidth=2,
                height=0.6, label=g)
        for j, v in enumerate(vals):
            if v >= 8:
                ax.text(left[j] + v / 2, j, f"{v:.0f}%", ha="center", va="center",
                        color=ON_FILL.get(SERIES[i], INK), fontsize=8)
        left = [a + b for a, b in zip(left, vals)]
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    _style(ax, "Estimated share of layer time by op group", "% of one layer", "")
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center",
              bbox_to_anchor=(0.5, -0.18), labelcolor=INK)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def chart_padding(roof, online, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 3.6), dpi=150)
    xs = [r["prompt_len"] for r in roof]
    groups = [("1 prompt/step (est.)", [r["main"]["padding_waste"] * 100 for r in roof])]
    if online:
        meas = {}
        for r in online[-1]["rows"]:
            if r["concurrency"] == max(x["concurrency"] for x in online[-1]["rows"]):
                meas[r["prompt_len"]] = r["padding_waste"] * 100
        groups.append((f"Measured, max concurrency ({online[-1]['tag']})",
                       [meas.get(x, float("nan")) for x in xs]))
    w = 0.8 / len(groups)
    for i, (name, vals) in enumerate(groups):
        pos = [k + (i - (len(groups) - 1) / 2) * w for k in range(len(xs))]
        ax.bar(pos, vals, width=w * 0.92, color=SERIES[i], label=name)
        for p, v in zip(pos, vals):
            if v == v:
                ax.text(p, v + 1.5, f"{v:.0f}%", ha="center", color=INK, fontsize=8)
    ax.set_xticks(range(len(xs)), [f"{x} tok" for x in xs])
    ax.set_ylim(0, 100)
    _style(ax, "Padding waste per prefill step", "prompt length", "% of bucket that is padding")
    if len(groups) > 1:
        ax.legend(frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _md_table(header: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def main() -> None:
    global RESULTS, PROFILES
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--tp", type=int, default=8)
    p.add_argument("--lnc", type=int, default=2)
    p.add_argument("--lengths", type=int, nargs="+", default=PROMPT_LENGTHS)
    p.add_argument("--tag", help="only use runs with this tag (default: all)")
    p.add_argument("--results-dir", type=Path, default=RESULTS)
    p.add_argument("--profiles-dir", type=Path, default=PROFILES)
    a = p.parse_args()
    RESULTS, PROFILES = a.results_dir, a.profiles_dir

    RESULTS.mkdir(exist_ok=True)
    offline, online = load("offline", a.tag), load("online", a.tag)
    roof = roofline_rows(a.tp, a.lnc, a.lengths)
    breakdown = step_breakdown(a.tag, offline) if a.tag else []

    chart_throughput(roof, offline, RESULTS / "throughput.png")
    has_latency = chart_latency(online, RESULTS / "latency.png")
    chart_op_share(roof, RESULTS / "op_share.png")
    chart_padding(roof, online, RESULTS / "padding.png")
    if breakdown:
        chart_breakdown(breakdown, a.tag, RESULTS / "step_breakdown.png")

    title = f"TP={a.tp}, LNC={a.lnc}" + (f", tag {a.tag}" if a.tag else "")
    md = [f"# Qwen3-Embedding-8B prefill report ({title})", ""]
    md += ["## Throughput", "", "![throughput](throughput.png)", ""]
    rows = []
    for r in roof:
        n = r["prompt_len"]
        meas = [x for run in offline for x in run["rows"] if x["prompt_len"] == n]
        rows.append([
            n, bucket_for(n),
            f"{meas[-1]['embeddings_per_s']:,.1f}" if meas else "-",
            f"{meas[-1]['ms_per_prompt']:.2f}" if meas else "-",
            f"{r['main']['embeddings_per_s']:,.1f}",
            f"{r['packed']['embeddings_per_s']:,.1f}",
            f"{r['main']['padding_waste']:.0%}",
        ])
    md += [_md_table(["prompt tok", "bucket", "measured emb/s", "measured ms/prompt",
                      "est. emb/s (1/step)", "est. emb/s (packed)", "padding (1/step)"], rows), ""]
    if has_latency:
        md += ["## Latency", "", "![latency](latency.png)", ""]
        md += [_md_table(
            ["prompt tok", "concurrency", "emb/s", "p50 ms", "p99 ms", "prompts/step", "padding"],
            [[r["prompt_len"], r["concurrency"], f"{r['embeddings_per_s']:,.1f}",
              f"{r['latency_ms']['p50']:.1f}", f"{r['latency_ms']['p99']:.1f}",
              f"{r['prompts_per_step']:.2f}", f"{r['padding_waste']:.0%}"]
             for r in online[-1]["rows"]]), ""]
    if breakdown:
        md += ["## Where a measured step goes (device profile)", "",
               "![step breakdown](step_breakdown.png)", ""]
        md += [_md_table(
            ["prompt tok", "bucket", "step ms", "device ms", "collectives ms",
             "outside device ms", "TensorEngine busy ms", "MFU"],
            [[r["prompt_len"], bucket_for(r["prompt_len"]), f"{r['wall_ms']:.1f}",
              f"{r['device_ms']:.1f}", f"{r['cc_ms']:.1f}",
              f"{r['outside_ms']:.1f} ({r['outside_ms'] / r['wall_ms']:.0%})",
              f"{r['tensor_active_ms']:.1f}", f"{r['mfu']:.1%}"] for r in breakdown]), ""]
        md += ["Device numbers come from one profiled core (neuron-explorer summary), "
               "divided by the requests in the capture. Collectives can overlap compute.", ""]
    md += ["## Where time should go (estimate)", "", "![op share](op_share.png)", ""]
    md += [_md_table(["prompt tok"] + list(OP_GROUPS),
                     [[r["prompt_len"]] + [f"{v:.0%}" for v in group_shares(r["main"]).values()]
                      for r in roof]), ""]
    md += ["## Padding", "", "![padding](padding.png)", ""]
    if offline or online:
        env = (offline or online)[-1]["env"]
        md += ["## Environment", "", "```json", json.dumps(env, indent=2), "```", ""]
    (RESULTS / "report.md").write_text("\n".join(md))
    print(f"wrote {RESULTS / 'report.md'}")


if __name__ == "__main__":
    main()
