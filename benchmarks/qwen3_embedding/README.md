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
| Tables and plots | `summarize.py` | no |

Every result file embeds `env_info.py` output (git commit, SDK versions,
instance type), so only compare runs whose environments match.
