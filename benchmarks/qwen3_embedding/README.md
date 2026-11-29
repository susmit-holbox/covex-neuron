# Qwen3-Embedding-8B prefill benchmarks

Tools to measure and profile Qwen3-Embedding-8B on Trn2 before any kernel work.
Nothing here changes `vllm_neuron/`; the scripts only drive a stock server or
`LLM.embed()`.

| Step | Script | Needs Trainium |
|---|---|---|
| Expected cost per op | `roofline.py` | no |
| Throughput sweep | `bench_offline.py` | yes |
| Latency vs concurrency | `bench_online.py` (+ `serve.sh`) | yes |
| Device profile per shape | `profile_device.py` | yes |
| Tables and charts | `summarize.py` | no |
| All of the above | `run_all.sh` | yes |
| Packed vs one-at-a-time embeddings | `check_embeddings.py` | no (reads saved vectors) |
| TPS matrix across runs | `compare.py` | no |
| Variants x chips x prompts per step | `run_matrix.sh` | yes |

Every result file embeds `env_info.py` output (git commit, SDK versions,
instance type), so only compare runs whose environments match.

## On a laptop

```bash
python roofline.py --seq-len 512 --tp 8                 # per-op estimate
python roofline.py --seq-len 32 --num-seqs 4            # 4 short prompts packed in one step
python -m pytest tests -q                               # includes a fake-server sweep
python summarize.py                                     # estimate-only report
```

## On a Trn2 instance (Neuron DLAMI, SDK 2.33)

```bash
source /opt/aws_neuronx_venv_pytorch_inference_vllm_*/bin/activate
pip install --no-deps -e .           # this fork, from the repo root
cd benchmarks/qwen3_embedding
TAG=main TP=8 LNC=2 ./run_all.sh     # 2 chips (16 cores) at LNC=2; Qwen3 kernels need LNC=2
```

Outputs land in `results/` (JSON, `report.md`, PNGs), `profiles/<tag>/len<N>/`
(`.ntff` for Neuron Explorer) and `logs/`.

### Packing A/B matrix

`run_matrix.sh` switches the installed fork between code variants with
`git checkout`, so run it from a copy of this folder:

```bash
cp -r benchmarks/qwen3_embedding ~/bench && cd ~/bench
REPO=~/vllm-neuron REFS="main=<ref> susmit=<ref> fix=<ref>" ./run_matrix.sh
```

Tags read `<variant>-tp<TP>-b<prompts per step>`; chips = TP x LNC / 8. Every
packed run is checked against `main-tp<TP>-b1` with `check_embeddings.py`
(cosine >= 0.999 per prompt). `compare.py` then writes `results/matrix.md`:
TPS end to end, per chip, chip-only (device busy time from the profile) and
speedup vs main on the same chips.

## Settings that matter

- **One prefill per step on fork main** (`max_prefills_per_batch = 1` in
  `vllm_neuron/vllm/core/scheduler.py`). Short prompts therefore run alone in
  their bucket; `bench_online.py` reports measured padding from
  `vllm_neuron:num_batched_tokens_padding`.
- **Buckets** `[128, 256, 512, 1024, 2048]`, largest = `--max-num-batched-tokens`.
- **Prefix caching off**: unique synthetic prompts gain nothing from it, and it
  switches attention to the segmented path.
- **Own compile cache per tag** (`VLLM_CACHE_ROOT`), so experiments never share NEFFs.
- To compare a packing branch: `EXTRA_NEURON_CONFIG='"max_prefills_per_batch": 4,'`
  for `serve.sh`, or `--max-prefills-per-batch 4` for `bench_offline.py`.

## Caveats

- `roofline.py` peaks are spec-sheet numbers per NeuronCore (Trn2: 667 TFLOPS
  BF16, 2.9 TB/s per chip, 8 cores). Vector-engine and collective bandwidths are
  rough guesses; read those rows as order-of-magnitude.
- Synthetic prompts are random token ids. Speed depends on length, not content;
  use MTEB for accuracy.
- **LNC=2 only for Qwen3 on fork main.** The QKV kernel launch is hard-coded to
  a grid of 2 (`vllm_neuron/functional/attention/qkv.py`, `wrapped_kernel[2]`),
  so LNC=1 fails to compile with `NCC_EVRF066`.
- **No EFA needed.** `NEURON_SKIP_EFA_AFFINITY=1` is set by default, because a
  single-instance run launched without an EFA interface otherwise refuses to start.
