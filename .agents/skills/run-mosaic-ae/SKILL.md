---
name: run-mosaic-ae
description: Execute, monitor, troubleshoot, and plot the ASPLOS '27 Artifact Evaluation suite for Mosaic across 4x A800-80GB and 1x RTX 4090 (24 GB) testbeds. Use when running AE preflight checks, smoke tests, core/burst/online/full suites, individual figure scripts (Fig. 8-15), or reference-overlay plotting.
---

# Run Mosaic ASPLOS '27 Artifact Evaluation

This skill documents the operational workflow and resource-isolation invariants for running the Mosaic AE suite (`ae/`). For complete standalone installation instructions (`lmsysorg/sglang:v0.5.9` + `uv`) and claim tables, see `ae/README.md` (code: <https://github.com/mosaic-ae-2027/Mosaic>, baselines: <https://github.com/mosaic-ae-2027/VectorLiteRAG-baseline> and <https://github.com/mosaic-ae-2027/HedraRAG-baseline>, data: <https://huggingface.co/datasets/mosaic-ae/Mosaic-AE-Data>).

## 1. Operational Invariants (Read Before Launching Any Run)

1. **File-Descriptor Limit**: Always set `ulimit -n 65535` in the active shell before running high-concurrency burst workloads (`500` Search-R1 sessions or `100` SWE-bench sessions).
2. **Exclusive GPU & Multi-Reviewer Etiquette**:
   - Performance benchmarks require exclusive GPU and port access.
   - On the shared AEC `4x A800` server (`/opt/mosaic-ae`), check `nvidia-smi` and `/opt/mosaic-ae/SCHEDULE.md` before starting a run, and isolate outputs under a per-reviewer directory (`export AE_RESULTS_ROOT=/opt/mosaic-ae/runs/reviewer1`).
3. **No Concurrent CPU-FAISS Jobs on One Host**:
   - Retrieval workloads (`Search-R1`, `Deep Research`, and `Fig. 14a` IVF microbenchmark) perform AVX2/OpenMP cold-cluster scans over the memory-mapped 80 GB IVF index. Never run two retrieval jobs concurrently on the same machine, or DRAM bandwidth contention will inflate latencies.
   - Pure-GPU workloads without FAISS (`OpenCode`, `BFCL`, `mini-swe-agent`) may run concurrently across disjoint GPUs and ports when host DRAM has sufficient headroom for CPU KV caches (`80 GB/rank` on single-component tasks; `USE_HICACHE=0` on `OpenCode`).
4. **Long-Running Execution**: Run `--mode core|burst|online|full` inside `tmux` (or detached `nohup setsid`) so SSH disconnects do not terminate multi-hour sweeps.

## 2. Step-by-Step Workflow

### Step 1: Environment Preflight (`~1 min`)

On `4x A800-80GB`:
```bash
ulimit -n 65535
export AE_RESULTS_ROOT="${AE_RESULTS_ROOT:-results/ae}"
source ae/env.sh
bash ae/check_env.sh --platform a800
```

On `1x RTX 4090 (24 GB)`:
```bash
ulimit -n 65535
export AE_RESULTS_ROOT="${AE_RESULTS_ROOT:-results/ae}"
source ae/env_4090.sh
bash ae/check_env.sh --platform rtx4090
```

Confirm the summary ends with `Failures: 0` before proceeding.

### Step 2: Kick-the-Tires Functional Smoke Test (`~10-20 min`)

```bash
# 4x A800 (~20 min):
bash ae/run_all.sh --platform a800 --mode smoke

# 1x RTX 4090 (~10 min, after `source ae/env_4090.sh`):
bash ae/run_all.sh --platform rtx4090 --mode smoke
```

Verify exit code `0` and generated figures/tables in `${AE_RESULTS_ROOT}/plots/`.

### Step 3: Tiered Suite Presets or Per-Figure Runners

Unified orchestrator (`ae/run_all.sh`):
- `--mode core` (`~15.5 h` on A800 / `~8.5 h` on RTX 4090): representative single-overnight subset with untruncated task counts covering Claims C1-C6.
- `--mode burst` (`~31 h` A800 / `~18 h` 4090): all offline burst throughput runs (plus all 21 ablation bars and 13 sensitivity splits on A800).
- `--mode online` (`~75 h` A800 / `~54 h` 4090): all online arrival-rate sweeps (Fig. 10-13).
- `--mode full` (`~4-5 days` A800 / `~3 days` 4090): complete single-node evaluation matrix.
- Optional filters: `--suite <all|main|ablation|microbench|plot>` and `--tag <prefix>`.

Individual figure scripts (see `ae/README.md` §4 for full CLI flags; all runners accept `--gpu|--gpus`, `--rps-list`, and `--num-requests|--limit`):
- **Fig. 8 & 10 (Multi-Component Retrieval)**: `ae/main_exp/run_search_r1.sh` & `run_deep_research.sh` (`--system <mosaic|ta|sglang|vectorliterag>`), `ae/main_exp/run_search_r1_4090.sh` (`--system <mosaic|hedrarag|ta|vllm|sglang|vectorliterag>`)
- **Fig. 8, 11 & 14b (Multi-Agent OpenCode)**: `ae/main_exp/run_opencode.sh --system all --gpus 0,1,2,3 --mode <burst|online>`
- **Fig. 9, 12 & 13 (Single-Component 80 GB/rank CPU KV Offload)**: `ae/main_exp/run_bfcl.sh`, `ae/main_exp/run_mini_swe.sh` (`--model-preset <qwen4b|qwen32b|llama70b> --system <mosaic|ta|sglang|vllm> --mode <burst|online>`)
- **Fig. 14a (Shared 20 GiB GPU IVF Residency)**: `ae/microbench/run_faiss_hit_tail.sh --gpu 0 --mode full`
- **Fig. 14c (Initial Budget Sensitivity)**: `ae/microbench/run_sensitivity.sh --workload <search_r1|opencode> --mode burst`
- **Fig. 15 (AMS / LMM / GMM Ablation)**: `ae/ablation/run_ablation.sh --workload <search_r1|deep_research|opencode> --variant all_mid --mode burst`

### Step 4: Reference-Overlay Plotting & Verification (`< 1 min`)

After any single script or preset finishes, regenerate all plots and summary Markdown/CSV tables:

```bash
# Overlay newly measured points onto ae/reference_results/ (tags each row measured vs. reference):
MPLCONFIGDIR=/tmp/ae_mpl python3 ae/collect_and_plot.py --results-root "${AE_RESULTS_ROOT:-results/ae}"

# Plot and tabulate ONLY newly executed runs (no reference fallback):
MPLCONFIGDIR=/tmp/ae_mpl python3 ae/collect_and_plot.py --results-root "${AE_RESULTS_ROOT:-results/ae}" --measured-only
```

Inspect `${AE_RESULTS_ROOT}/plots/ae_main_exp_summary.md`, `ae_ablation_summary.md`, `ae_sensitivity_summary.md`, `ae_faiss_hit_tail_summary.md`, and the generated `.pdf`/`.png` figures against Claims C1-C6 in `ae/README.md` §5.

## 3. Troubleshooting & Cleanup

If your own prior run was terminated with `SIGKILL` (first check `nvidia-smi` on a shared server so you do not disturb another reviewer's active run), terminate your lingering processes by port/PID (e.g., `fuser -k 8000/tcp 8001/tcp 18000/tcp 18033/tcp`) and remove stale `/dev/shm` segments left by that run.
