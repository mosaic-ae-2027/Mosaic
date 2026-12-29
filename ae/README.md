# Mosaic: ASPLOS '27 Artifact Evaluation Manual

This manual covers environment verification, Kick-the-Tires smoke testing, tiered execution presets (`4× A800` and `1× RTX 4090`), modular per-figure runners, incremental reference-overlay plotting, and paper claim verification for **"Mosaic: Bridging the Semantic Gap between LLM Agent Programs and GPU Memory Management"** (ASPLOS '27).

- **Main Code Repository**: <https://github.com/mosaic-ae-2027/Mosaic>
- **Adapted Baseline Repositories**: <https://github.com/mosaic-ae-2027/VectorLiteRAG-baseline> and <https://github.com/mosaic-ae-2027/HedraRAG-baseline>
- **Dataset, 80 GB FAISS Index & Replay Traces**: <https://huggingface.co/datasets/mosaic-ae/Mosaic-AE-Data>

---

## 0. Execution Presets (`--platform` / `--mode` / `--suite` / `--tag`) & Runtime Budget

Running every model scale, baseline, arrival rate, and partition point sequentially on a single `4× A800` server requires **~8 days** (and **~3 days** across all `1× RTX 4090` configurations). `ae/run_all.sh` provides five `--mode` presets for both `--platform a800` and `--platform rtx4090` (combinable with `--suite <all|main|ablation|microbench|plot>` and `--tag <label>` output directory prefix, defaulting to `ae-<UTC-timestamp>`), paired with pre-recorded reference summaries in `ae/reference_results/` that are automatically overlaid by newly executed runs:

| Phase / Preset | Command (`--platform a800` or `--platform rtx4090`) | A800 Time | 4090 Time | Scope |
| :--- | :--- | ---: | ---: | :--- |
| **Preflight** | `bash ae/check_env.sh` (`--platform a800\|rtx4090`) | **1 min** | **1 min** | Verify GPUs, CUDA extensions, baselines, models, 80 GB IVF index, traces, reference CSVs, and ports. |
| **`--mode smoke`** | `bash ae/run_all.sh --platform <a800\|rtx4090> --mode smoke` | **~20 min** | **~10 min** | Kick-the-Tires functional check (4–16 tasks/workload) for Mosaic + FAISS smoke, LMM/GMM actuation, and plotting (`--smoke-all-systems` extends to all baselines/ablations in ~3 h). |
| **`--mode core`** | `bash ae/run_all.sh --platform <a800\|rtx4090> --mode core` | **~15.5 hrs** | **~8.5 hrs** | Representative single-overnight subset with untruncated tasks covering Claims C1–C6 (Fig. 8–15 on A800, using reference online trace for Fig. 14b; Fig. 8–10, 12–13 on 4090). |
| **`--mode burst`** | `bash ae/run_all.sh --platform <a800\|rtx4090> --mode burst` | **~74 hrs** | **~18 hrs** | All offline burst runs across representative baselines (`~45 hrs` `--suite main` on A800, plus all 21 ablation bars, 13 sensitivity splits, and 20 GiB FAISS). |
| **`--mode online`** | `bash ae/run_all.sh --platform <a800\|rtx4090> --mode online` | **~114 hrs** | **~54 hrs** | Multi-RPS online sweeps across representative low/medium/high arrival rates on the selected platform (Fig. 10–13, plus Fig. 14b telemetry). |
| **`--mode full`** | `bash ae/run_all.sh --platform <a800\|rtx4090> --mode full` | **~8 days** | **~3 days** | Full AE sweep (`burst` + `online` across representative baselines and arrival rates, plus `ablation` + `microbench` on A800). |
| **Plot & Overlay** | `MPLCONFIGDIR=/tmp/ae_mpl python3 ae/collect_and_plot.py` | **< 1 min** | **< 1 min** | Overlay newly measured runs onto `ae/reference_results/` (tagging `measured` vs. `reference`) and render Fig. 8–15. |

> **Tip**: Run Step 3 inside `tmux new -s ae` so SSH disconnects do not interrupt multi-hour runs. After any single script or tier finishes, running `python3 ae/collect_and_plot.py` updates all summary tables and figures immediately.

---

## 1. Paper Figures, Scripts & Output Mapping

| Paper Target | Experiment Description | Testbed | Runner Script | Generated Outputs (`$AE_RESULTS_ROOT/plots/`) |
| :--- | :--- | :--- | :--- | :--- |
| **Fig. 8** | Multi-Component Burst Throughput (`Search-R1`, `Deep Research`, `OpenCode`) | 4×A800 (4B: RTX 4090) | `ae/main_exp/run_{search_r1,deep_research,opencode}.sh --mode burst` | `ae_multi_comp_throughput.{pdf,png}`, `ae_main_exp_summary.{md,csv}` |
| **Fig. 9** | Single-Component Burst Throughput (`BFCL v4` & `mini-swe-agent`, 80 GB/rank CPU KV offload) | 4×A800 (4B: RTX 4090) | `ae/main_exp/run_{bfcl,mini_swe}.sh --mode burst` | `ae_single_comp_throughput.{pdf,png}`, `ae_main_exp_summary.{md,csv}` |
| **Fig. 10** | Multi-Component Online Mean & P90 Latency vs. RPS (`Search-R1`, `Deep Research`) | 4×A800 (4B: RTX 4090) | `ae/main_exp/run_{search_r1,deep_research}.sh --mode online` | `ae_online_latency_multi.{pdf,png}`, `ae_main_exp_summary.{md,csv}` |
| **Fig. 11** | Multi-Agent `OpenCode` Online Mean & P90 Latency vs. RPS | 4×A800 (4 systems parallel) | `ae/main_exp/run_opencode.sh --system all --gpus 0,1,2,3 --mode online` | `ae_online_latency_opencode.{pdf,png}`, `ae_main_exp_summary.{md,csv}` |
| **Fig. 12** | Single-Component Online Mean & P90 Latency vs. RPS (`BFCL`, `mini-swe-agent`) | 4×A800 (4B: RTX 4090) | `ae/main_exp/run_{bfcl,mini_swe}.sh --mode online` | `ae_online_latency_single.{pdf,png}`, `ae_main_exp_summary.{md,csv}` |
| **Fig. 13** | Single-Component Prefix Cache Hit Rate vs. RPS | 4×A800 (4B: RTX 4090) | Auto-extracted from `--mode online` runs | `ae_prefix_hit_rate_vs_rps.{pdf,png}`, `ae_main_exp_summary.{md,csv}` |
| **Fig. 14a** | Shared IVF GPU Byte Hit Rate & Normalized P90 Latency (`LRU`, `LFU`, `Ours`, 20 GiB pool) | 1×A800 | `ae/microbench/run_faiss_hit_tail.sh --mode full` | `ae_faiss_hit_tail.{pdf,png}`, `ae_faiss_hit_tail_summary.{md,csv}` |
| **Fig. 14b** | `OpenCode` Dynamic Main vs. Subagent Requests & GMM Budget Timeline (online scenario) | 1×A800 | Auto-extracted from `OpenCode --mode online` Mosaic telemetry | `ae_budget_dynamics.{pdf,png}` |
| **Fig. 14c** | Initial GPU Budget Partition Sensitivity (8 `Search-R1` + 5 `OpenCode` splits) | 4×A800 & 1×A800 | `ae/microbench/run_sensitivity.sh --workload {search_r1,opencode}` | `ae_sensitivity.{pdf,png}`, `ae_sensitivity_summary.{md,csv}` |
| **Fig. 15** | Multi-Component Ablation (`naive`, `+L`, `+LA`, `+G`, `+GA`, `+LG`, `Full`) | 4×A800 & 1×A800 | `ae/ablation/run_ablation.sh --workload {search_r1,deep_research,opencode}` | `ae_ablation.{pdf,png}`, `ae_ablation_summary.{md,csv}` |

**Methodology Notes**:
- **Representative Baselines & Arrival Rates**: To keep single-node runtime tractable (`~8 days` for full sequential A800 coverage; `~3 days` on RTX 4090), `--mode full` evaluates representative domain baselines for each workload (excluding `Continuum`, whose `flashinfer-python v0.3` stack conflicts with the unified `FlashInfer v0.6.3` / `CUDA 12.9` environment noted in §9.1), **2–3 representative arrival rates (low, medium, and high load)** per online curve (`1, 2, 4` on `Search-R1` 70B; `0.5, 1.5, 3` on `Search-R1` 4B; `0.005, 0.01` on `Deep Research`; `0.008, 0.016, 0.024` on `OpenCode`; `0.1, 0.2, 0.3` on `BFCL`; `0.04, 0.08, 0.12` on `mini-swe-agent`; pass `--rps-list "<r1 r2 ...>"` to override), and the representative `20 GiB` shared GPU pool on both retrieval workloads for Fig. 14a.
- **Deterministic Trace Replay (§9.1)**: All workloads replay pre-generated agent request and tool-execution traces for reproducible timing across systems.
- **CPU KV Offloading Policy (§9.1)**: `80 GB/rank` CPU KV offloading (`HiCache` for SGLang/TA/Mosaic; `LMCache` for vLLM) is enabled in single-component workloads (`BFCL`, `mini-swe-agent`) and disabled in multi-component workloads (`USE_HICACHE=0`).
- **Incremental Reference Overlay (`ae/reference_results/`)**: `ae/collect_and_plot.py` loads pre-recorded paper reference tables (including single-GPU RTX 4090 panels not runnable on the A800 server), replaces every matching data point with newly executed runs under `$AE_RESULTS_ROOT`, and marks each row as `measured` or `reference` in `ae_*_summary.{md,csv}`. Pass `--measured-only` to tabulate and plot only newly executed runs.
- **Table 3 Telemetry**: Component control-round and pool-resize durations are logged in each Mosaic run directory (`gmm.log`, `faiss_server.log`, `sglang.log`).

---

## 2. Environment Setup & Preflight (Step 1)

### Path A: Pre-Configured AEC SSH Server (`4× A800-80GB`)

The provided server runs **Ubuntu 24.04.2 LTS** with **NVIDIA Driver 580.126 (`CUDA 13.0` driver API)** and **CUDA Toolkit 12.9 (`cu128`/`cu129` runtimes)**. All environments (`/opt/mosaic-ae/envs/*`), C++/CUDA extensions (`kvcached` VMM ops & elastic GPU `faiss`), baselines (`vLLM 0.16 + LMCache`, `ThunderAgent`, `Prism` (`kvcached v0.1.5`), `VectorLiteRAG`), **all 5 models** (`Llama-3.3-70B-Instruct`, `Qwen3-32B`, `Qwen3-8B`, `Qwen3-4B`, `multilingual-e5-large`), the 80 GB Wikipedia IVF index + corpus, and all 5 sanitized workload traces are pre-staged under `/opt/mosaic-ae/`:

```bash
cd /opt/mosaic-ae/Mosaic
ulimit -n 65535
# Isolate your outputs from other AEC reviewers (reviewer1 .. reviewer4):
export AE_RESULTS_ROOT=/opt/mosaic-ae/runs/reviewer1
source ae/env.sh
bash ae/check_env.sh
```

Expected output ends with **`Failures: 0`** (only the temporary `/dev/shm` VectorLiteRAG scratch partition shows a warning prior to running `--system vectorliterag`, which builds and cleans it automatically in RAM).

> **Multi-Reviewer Coordination**:  
> Performance benchmarks require exclusive GPU and port access. Upon SSH login, the banner displays live `nvidia-smi` activity; check `/opt/mosaic-ae/SCHEDULE.md` before starting a GPU run.

### Path B: Standalone Setup (`lmsysorg/sglang:v0.5.9` + `uv`)

If installing from scratch on your own `4× A800/A100-80GB` (`≥ 450 GB` host RAM, `≥ 500 GB` disk) or `1× RTX 4090 (24 GB)` (`≥ 128 GB` host RAM) Linux server, we recommend starting from the official **`lmsysorg/sglang:v0.5.9`** Docker image and managing isolated baseline/benchmark virtual environments with **[`uv`](https://docs.astral.sh/uv/)** (matching our verified `4× A800` and `RTX 4090` setups, with no Conda dependency). A bare-metal `uv` alternative without Docker is also provided below.

1. **Recommended Base Container (`lmsysorg/sglang:v0.5.9`) + Core Mosaic Build**:
   The official `lmsysorg/sglang:v0.5.9` image pre-installs Ubuntu 24.04, CUDA 12.9 Toolkit (`nvcc`), cuDNN 9, NCCL, Python 3.12, PyTorch 2.9.1, FlashInfer 0.6.3, SGLang v0.5.9, and `uv`:

   ```bash
   # Launch the official SGLang v0.5.9 container on the GPU host:
   docker pull lmsysorg/sglang:v0.5.9
   docker run -it --gpus all --ipc=host --network=host --shm-size=64g \
     -v /path/to/host_workspace:/opt/mosaic-ae \
     lmsysorg/sglang:v0.5.9 bash

   # Inside the container: install C++/SWIG/BLAS build prerequisites for elastic FAISS
   apt-get update && apt-get install -y \
     build-essential cmake swig libopenblas-dev liblapack-dev git curl tmux

   export AE_BOX_ROOT="${AE_BOX_ROOT:-/opt/mosaic-ae}"
   mkdir -p "${AE_BOX_ROOT}/envs" "${AE_BOX_ROOT}/baselines"
   # Clone the Mosaic repository into ${AE_BOX_ROOT}/Mosaic if not already mounted there:
   if [[ ! -d "${AE_BOX_ROOT}/Mosaic" ]]; then
     git clone https://github.com/mosaic-ae-2027/Mosaic.git "${AE_BOX_ROOT}/Mosaic"
   fi
   cd "${AE_BOX_ROOT}/Mosaic"

   # (a) Serving & GMM environment (container Python 3.12: SGLang v0.5.9 + kvcached + gmm)
   uv pip install --system --break-system-packages matplotlib pytest "huggingface_hub[cli]"
   uv pip install --system --break-system-packages --no-build-isolation --no-deps \
     -e ./kvcached -e ./gmm
   python3.12 kvcached/tools/dev_copy_pth.py

   # (b) Elastic-pool GPU/CPU FAISS retrieval environment (inherits container CUDA PyTorch)
   #     Use FAISS_OPT_LEVEL=avx2 for broad Intel/AMD CPU compatibility (or avx512 on Xeon).
   python3.12 -m venv --system-site-packages "${AE_BOX_ROOT}/envs/faiss"
   uv pip install --python "${AE_BOX_ROOT}/envs/faiss/bin/python" \
     "sentence-transformers>=4.1.0" fastapi uvicorn scipy
   (cd faiss && \
     VIRTUAL_ENV="${AE_BOX_ROOT}/envs/faiss" PYTHON_EXEC="${AE_BOX_ROOT}/envs/faiss/bin/python" \
       FAISS_ENABLE_MKL=OFF FAISS_OPT_LEVEL=avx2 bash script/build_from_source.sh && \
     VIRTUAL_ENV="${AE_BOX_ROOT}/envs/faiss" PYTHON_EXEC="${AE_BOX_ROOT}/envs/faiss/bin/python" \
       FAISS_OPT_LEVEL=avx2 bash script/install.sh)

   # (c) Workload replay harnesses (BFCL v4 & mini-swe-agent via uv-managed Python 3.10 / 3.11)
   uv venv --python 3.10 "${AE_BOX_ROOT}/envs/bfcl"
   uv pip install --python "${AE_BOX_ROOT}/envs/bfcl/bin/python" \
     -e ./agent_playground/gorilla/berkeley-function-call-leaderboard

   uv venv --python 3.11 "${AE_BOX_ROOT}/envs/swe-agent"
   uv pip install --python "${AE_BOX_ROOT}/envs/swe-agent/bin/python" \
     -e ./agent_playground/mini-swe-agent
   ```

2. **Alternative (No Docker): Bare-Metal Setup via `uv`**:
   On a bare-metal Ubuntu 22.04/24.04 host without Docker (requires NVIDIA driver + CUDA Toolkit `nvcc` 12.8/12.9, `apt-get install -y build-essential cmake swig libopenblas-dev liblapack-dev`, and `curl -LsSf https://astral.sh/uv/install.sh | sh`), create standalone `uv` environments instead of using container system Python:

   ```bash
   export AE_BOX_ROOT="${AE_BOX_ROOT:-/opt/mosaic-ae}"
   mkdir -p "${AE_BOX_ROOT}/envs" "${AE_BOX_ROOT}/baselines"
   cd "${AE_BOX_ROOT}/Mosaic"

   # (a) Serving & GMM environment (Python 3.12 + SGLang v0.5.9 + FlashInfer 0.6.3 + kvcached + gmm)
   uv venv --python 3.12 "${AE_BOX_ROOT}/envs/sglang059"
   uv pip install --python "${AE_BOX_ROOT}/envs/sglang059/bin/python" \
     "sglang[all]==0.5.9" matplotlib pytest "huggingface_hub[cli]" \
     --extra-index-url https://download.pytorch.org/whl/cu128
   uv pip install --python "${AE_BOX_ROOT}/envs/sglang059/bin/python" \
     --no-build-isolation --no-deps -e ./kvcached -e ./gmm
   "${AE_BOX_ROOT}/envs/sglang059/bin/python" kvcached/tools/dev_copy_pth.py
   export SGLANG_PYTHON="${AE_BOX_ROOT}/envs/sglang059/bin/python"

   # (b) Elastic-pool GPU/CPU FAISS retrieval environment (Python 3.12)
   uv venv --python 3.12 "${AE_BOX_ROOT}/envs/faiss"
   uv pip install --python "${AE_BOX_ROOT}/envs/faiss/bin/python" \
     "torch==2.9.1" "sentence-transformers>=4.1.0" transformers fastapi uvicorn numpy scipy \
     --extra-index-url https://download.pytorch.org/whl/cu128
   (cd faiss && \
     VIRTUAL_ENV="${AE_BOX_ROOT}/envs/faiss" PYTHON_EXEC="${AE_BOX_ROOT}/envs/faiss/bin/python" \
       FAISS_ENABLE_MKL=OFF FAISS_OPT_LEVEL=avx2 bash script/build_from_source.sh && \
     VIRTUAL_ENV="${AE_BOX_ROOT}/envs/faiss" PYTHON_EXEC="${AE_BOX_ROOT}/envs/faiss/bin/python" \
       FAISS_OPT_LEVEL=avx2 bash script/install.sh)
   ```
   Then run Step 1(c) above to create the `bfcl` and `swe-agent` `uv` environments.

3. **Install Baseline Environments via `uv`**:
   ```bash
   # (a) vLLM v0.16.0 + LMCache v0.4.1 (+ EBNF grammar stop-token patch for Search-R1)
   uv venv --python 3.12 "${AE_BOX_ROOT}/envs/vllm-lmcache"
   uv pip install --python "${AE_BOX_ROOT}/envs/vllm-lmcache/bin/python" \
     "vllm==0.16.0" "lmcache==0.4.1" \
     --extra-index-url https://download.pytorch.org/whl/cu128
   uv pip install --python "${AE_BOX_ROOT}/envs/vllm-lmcache/bin/python" \
     --no-deps -e ./agent_playground/vllm_grammar_stop_patch

   # (b) ThunderAgent (program-aware HTTP router)
   git clone https://github.com/ThunderAgent-org/ThunderAgent.git "${AE_BOX_ROOT}/baselines/ThunderAgent"
   git -C "${AE_BOX_ROOT}/baselines/ThunderAgent" checkout aebad64
   git -C "${AE_BOX_ROOT}/baselines/ThunderAgent" apply "${AE_BOX_ROOT}/Mosaic/ae/patches/thunderagent_ae.patch"
   uv venv --python 3.12 "${AE_BOX_ROOT}/envs/thunderagent"
   uv pip install --python "${AE_BOX_ROOT}/envs/thunderagent/bin/python" \
     -e "${AE_BOX_ROOT}/baselines/ThunderAgent"

   # (c) Prism (kvcached v0.1.5 elastic VMM + slack-aware kvarbiter; isolated from Mosaic's kvcached)
   git clone https://github.com/ovg-project/kvcached.git "${AE_BOX_ROOT}/baselines/prism-kvcached"
   git -C "${AE_BOX_ROOT}/baselines/prism-kvcached" checkout 8aa9a04   # kvcached v0.1.5 + SGLang 0.5.9 support
   git -C "${AE_BOX_ROOT}/baselines/prism-kvcached" apply "${AE_BOX_ROOT}/Mosaic/ae/patches/prism_kvcached_v0.1.5_arbiter.patch"
   uv venv --python 3.12 "${AE_BOX_ROOT}/envs/prism-arbiter"
   uv pip install --python "${AE_BOX_ROOT}/envs/prism-arbiter/bin/python" \
     "torch==2.9.1" aiohttp --extra-index-url https://download.pytorch.org/whl/cu128
   uv pip install --python "${AE_BOX_ROOT}/envs/prism-arbiter/bin/python" \
     --no-build-isolation --no-deps -e "${AE_BOX_ROOT}/baselines/prism-kvcached"
   ```
   - **VectorLiteRAG & HedraRAG**: clone the adapted repositories on branch `ASPLOS27-AE` into `${AE_BOX_ROOT}/baselines/`:
     ```bash
     # VectorLiteRAG (4x A800 & 1x RTX 4090; uses ${AE_BOX_ROOT}/envs/faiss + Mosaic's GPU FAISS build by default)
     git clone -b ASPLOS27-AE --recurse-submodules \
       https://github.com/mosaic-ae-2027/VectorLiteRAG-baseline.git "${AE_BOX_ROOT}/baselines/VectorLiteRAG-AE"

     # HedraRAG (1x RTX 4090 single-GPU; compile its modified FAISS 1.9 bindings against envs/faiss Python 3.12)
     git clone -b ASPLOS27-AE \
       https://github.com/mosaic-ae-2027/HedraRAG-baseline.git "${AE_BOX_ROOT}/baselines/HedraRAG_AE"
     cmake -B "${AE_BOX_ROOT}/baselines/HedraRAG_AE/faiss/build" "${AE_BOX_ROOT}/baselines/HedraRAG_AE/faiss" \
       -DCMAKE_BUILD_TYPE=Release -DFAISS_ENABLE_GPU=OFF -DFAISS_ENABLE_PYTHON=ON -DFAISS_OPT_LEVEL=avx2 \
       -DPython_EXECUTABLE="${AE_BOX_ROOT}/envs/faiss/bin/python"
     make -C "${AE_BOX_ROOT}/baselines/HedraRAG_AE/faiss/build" -j"$(nproc)" faiss faiss_avx2 swigfaiss
     ```

4. **Download Dataset, Replay Traces & 80 GB FAISS Index (<https://huggingface.co/datasets/mosaic-ae/Mosaic-AE-Data>)**:
   ```bash
   export AE_HF_DATASET="${AE_HF_DATASET:-mosaic-ae/Mosaic-AE-Data}"
   mkdir -p "${AE_BOX_ROOT}/data/wiki-25-corpus" "${AE_BOX_ROOT}/data/traces" \
            "${AE_BOX_ROOT}/data/SWE-bench_Lite" "${AE_BOX_ROOT}/models"
   hf download "${AE_HF_DATASET}" --repo-type dataset --local-dir "${AE_BOX_ROOT}/hf_raw"
   (cd "${AE_BOX_ROOT}/hf_raw/traces" && sha256sum -c SHA256SUMS)
   tar --no-same-owner -xzf "${AE_BOX_ROOT}/hf_raw/traces/mosaic_ae_traces.tar.gz" --strip-components=1 -C "${AE_BOX_ROOT}/data/traces"
   cat "${AE_BOX_ROOT}/hf_raw/wiki-25-corpus/wiki-25_IVF4096,Flat.tar.gz."* | tar --no-same-owner -xzf - -C "${AE_BOX_ROOT}/data/wiki-25-corpus"
   mv "${AE_BOX_ROOT}/hf_raw/wiki-25-corpus/wiki-25-chunk-256.jsonl" "${AE_BOX_ROOT}/data/wiki-25-corpus/"
   rm -rf "${AE_BOX_ROOT}/hf_raw"
   hf download princeton-nlp/SWE-bench_Lite --repo-type dataset --local-dir "${AE_BOX_ROOT}/data/SWE-bench_Lite" --include "data/*" "README.md"
   ```
   - **Dataset & Model Licenses**: The Wikipedia-2025 retrieval corpus and derived `e5_IVF4096,Flat.index` are distributed under **CC BY-SA 4.0**; sanitized agent replay traces follow their upstream benchmark licenses (**Apache-2.0** for `Search-R1` and `BFCL v4`; **MIT** for `BrowseComp-Plus` and `SWE-bench_Lite`). Model checkpoints in Step 5 are fetched directly from their official Hugging Face repositories under their respective upstream licenses (**Llama 3.3 Community License** for `Llama-3.3-70B-Instruct`, **Apache-2.0** for `Qwen3`, and **MIT** for `multilingual-e5-large`).
   - **Disk & Calibration Notes**: Installed assets occupy `~270 GiB` (`~300 GiB` including run outputs; allow `~450 GB` temporary peak space during Step 4 archive extraction before `rm -rf hf_raw`). On non-A800 GPUs (e.g., `4× A100-80GB`) or non-default GPU IDs, `run_search_r1.sh` and `run_deep_research.sh` automatically recalibrate weight-residency profiles on first launch.

5. **Download Model Checkpoints from Hugging Face**:
   *(On an RTX 4090 24 GB host, only `Qwen3-4B` and `multilingual-e5-large` (~10 GB total) are required; on a `4× A800` host, download all five models.)*
   ```bash
   for pair in \
     "meta-llama/Llama-3.3-70B-Instruct:Llama-3.3-70B-Instruct" \
     "Qwen/Qwen3-32B:Qwen3-32B" \
     "Qwen/Qwen3-8B:Qwen3-8B" \
     "Qwen/Qwen3-4B:Qwen3-4B" \
     "intfloat/multilingual-e5-large:multilingual-e5-large"; do
     IFS=':' read -r repo sub <<<"${pair}"
     hf download "${repo}" --local-dir "${AE_BOX_ROOT}/models/${sub}" --exclude "original/*" "*.pth" "*.bin" "onnx/*" "openvino/*"
   done
   ```

6. **Configure Local Paths & Verify**:
   Export your environment paths in `ae/env.sh` (or create an untracked `ae/env.local.sh` overriding `SGLANG_PYTHON`, `FAISS_PYTHON`, `MOSAIC_MODELS_DIR`, etc.; use `ae/env_ae_box.sh` for `/opt/mosaic-ae` on `4× A800`, or `ae/env_4090.sh` on `1× RTX 4090`), then run:
   ```bash
   ulimit -n 65535
   # On 4x A800:
   source ae/env.sh && bash ae/check_env.sh --platform a800
   # On 1x RTX 4090 (24 GB):
   source ae/env_4090.sh && bash ae/check_env.sh --platform rtx4090
   ```
   Expected output ends with `Failures: 0`. *(For A800 hosts with `< 320 GiB` disk, `bash ae/switch_model.sh qwen32b|llama70b` swaps 32B and 70B weights; on a 500 GB host all five models remain co-resident.)*

---

## 3. Kick-the-Tires Smoke Test (Step 2)

```bash
ulimit -n 65535
export AE_RESULTS_ROOT="${AE_RESULTS_ROOT:-results/ae}"

# On 4x A800 (~20 min across all A800 suites + smoke-only plot check):
bash ae/run_all.sh --platform a800 --mode smoke

# On 1x RTX 4090 (~10 min across Search-R1 4B, BFCL 4B, and mini-swe-agent 4B + plot check):
source ae/env_4090.sh
bash ae/run_all.sh --platform rtx4090 --mode smoke
```

**Pass Criteria**:
- Command exits with status `0`.
- `ls -lh "${AE_RESULTS_ROOT}/plots/"` contains generated `.pdf`/`.png` plots and summary `.md`/`.csv` tables.

---

## 4. Suite Presets & Per-Figure Execution Commands (Step 3)

Run inside `tmux` with `ulimit -n 65535`.

### 4.0 Unified Orchestrator (`ae/run_all.sh` Presets)
`ae/run_all.sh` accepts:
- `--platform <a800|rtx4090>`: target hardware profile (`a800` default; source `ae/env_4090.sh` first for `rtx4090`);
- `--mode <smoke|core|burst|online|full>`: execution preset;
- `--suite <all|main|ablation|microbench|plot>`: restrict execution to a single suite (default: `all`);
- `--tag <label>`: custom prefix for output run directories under `$AE_RESULTS_ROOT` (default: `ae-<UTC-timestamp>`).

```bash
# 4x A800 presets:
bash ae/run_all.sh --platform a800 --mode core    # ~15.5 h representative subset covering Claims C1-C6
bash ae/run_all.sh --platform a800 --mode burst   # ~31 h all offline burst + ablation + sensitivity
bash ae/run_all.sh --platform a800 --mode online  # ~75 h all online arrival sweeps
bash ae/run_all.sh --platform a800 --mode full    # ~4.5 days complete A800 matrix

# 1x RTX 4090 (24 GB) presets:
source ae/env_4090.sh
bash ae/run_all.sh --platform rtx4090 --mode core    # ~8.5 h (Search-R1 4B & BFCL 4B burst + high-RPS online)
bash ae/run_all.sh --platform rtx4090 --mode burst   # ~18 h (Search-R1 4B, BFCL 4B, mini-swe 4B burst)
bash ae/run_all.sh --platform rtx4090 --mode online  # ~54 h (all 3 RTX 4090 online sweeps)
bash ae/run_all.sh --platform rtx4090 --mode full    # ~3 days complete RTX 4090 matrix
```
Specifically, `--platform a800 --mode core` (~15.5 h) executes:
1. `Search-R1 (70B, 500 tasks)` burst across all 4 systems (`~45 min`, **Fig. 8**);
2. `OpenCode (8B+4B, 100 tasks)` burst across all 4 systems **concurrently on GPUs 0,1,2,3** (`~4.0 h`, **Fig. 8**);
3. `BFCL (70B, 200 tasks)` burst across all 4 systems (`~2.8 h`, **Fig. 9**);
4. High-load online sweeps on `Search-R1 (70B, RPS=4)` (`~40 min`, **Fig. 10**) and `BFCL (70B, RPS=0.3)` (`~2.3 h`, **Fig. 12 & Fig. 13**);
5. `Search-R1 (70B)` 7-bar ablation (`~55 min`) **plus** `OpenCode (8B+4B)` leave-one-out pillars (`+LA`, `+GA`, `+LG`, paired with `naive` & `Full` from Step 2) **concurrently on GPUs 0,1,2** (`~3.5 h`, **Fig. 15**);
6. Complete `Fig. 14a` shared IVF residency microbenchmark (`~35 min`) + 4 extreme corners of `Fig. 14c` initial partition sensitivity (`1%` vs. `90%` IVF × CPU/GPU embedder, `~45 min`). *(Note: `--mode core` runs `OpenCode` in `burst` mode, so `Fig. 14b` online dynamic budget timeline renders from `ae/reference_results/` after `core` and is re-measured by `--mode online` or `bash ae/main_exp/run_opencode.sh --system mosaic --mode online`.)*

---

### 4.1 Modular Multi-Component Main Experiments (Fig. 8, Fig. 10, Fig. 11)
```bash
# Search-R1 (Llama-3.3-70B, 4xA800) — burst (~45 min across 4 systems) & online RPS 1,2,4 (~2.2h across 4 systems)
for sys in mosaic ta sglang vectorliterag; do
  bash ae/main_exp/run_search_r1.sh --system "${sys}" --mode burst  --gpus 0,1,2,3 --tag ae-sr1
  bash ae/main_exp/run_search_r1.sh --system "${sys}" --mode online --gpus 0,1,2,3 --tag ae-sr1
done

# OpenCode (Qwen3-8B + Qwen3-4B) — 4 systems concurrently on GPUs 0,1,2,3: burst (~4.0h) & online (~11.6h)
bash ae/main_exp/run_opencode.sh --system all --gpus 0,1,2,3 --mode burst  --tag ae-oc
bash ae/main_exp/run_opencode.sh --system all --gpus 0,1,2,3 --mode online --tag ae-oc

# Deep Research (Llama-3.3-70B, 4xA800) — burst (~11.4h across 4 systems) & online RPS 0.005,0.01 (~20h across 4 systems)
for sys in mosaic ta sglang vectorliterag; do
  bash ae/main_exp/run_deep_research.sh --system "${sys}" --mode burst  --gpus 0,1,2,3 --tag ae-dr
  bash ae/main_exp/run_deep_research.sh --system "${sys}" --mode online --gpus 0,1,2,3 --tag ae-dr
done
```

### 4.2 Modular Single-Component Main Experiments (Fig. 9, Fig. 12, Fig. 13)
```bash
# 1) BFCL (Llama-3.3-70B on 4xA800: burst ~2.8h, online ~7.2h; Qwen3-32B on 2xA800: burst ~4.2h, online ~12.7h)
for sys in mosaic ta sglang vllm; do
  bash ae/main_exp/run_bfcl.sh --model-preset llama70b --system "${sys}" --mode burst  --gpu 0,1,2,3 --tag ae-bfcl70b
  bash ae/main_exp/run_bfcl.sh --model-preset llama70b --system "${sys}" --mode online --gpu 0,1,2,3 --tag ae-bfcl70b
  bash ae/main_exp/run_bfcl.sh --model-preset qwen32b  --system "${sys}" --mode burst  --gpu 0,1     --tag ae-bfcl32b
  bash ae/main_exp/run_bfcl.sh --model-preset qwen32b  --system "${sys}" --mode online --gpu 0,1     --tag ae-bfcl32b
done

# 2) mini-swe-agent (Llama-3.3-70B on 4xA800: burst ~8.7h, online ~24.1h; Qwen3-32B on 2xA800: burst ~13.2h, online ~36.7h)
for sys in mosaic ta sglang vllm; do
  bash ae/main_exp/run_mini_swe.sh --model-preset llama70b --system "${sys}" --mode burst  --gpu 0,1,2,3 --tag ae-swe70b
  bash ae/main_exp/run_mini_swe.sh --model-preset llama70b --system "${sys}" --mode online --gpu 0,1,2,3 --tag ae-swe70b
  bash ae/main_exp/run_mini_swe.sh --model-preset qwen32b  --system "${sys}" --mode burst  --gpu 0,1     --tag ae-swe32b
  bash ae/main_exp/run_mini_swe.sh --model-preset qwen32b  --system "${sys}" --mode online --gpu 0,1     --tag ae-swe32b
done
```

### 4.3 Modular Multi-Component Ablation Study (Fig. 15)
`naive` (SGLang) and `Full` (Mosaic) bars reuse `main_exp` burst runs; `all_mid` runs `+L`, `+LA`, `+G`, `+GA`, `+LG` (on `OpenCode`, passing `--gpus 0,1,2,3` parallelizes variants across GPUs):
```bash
bash ae/ablation/run_ablation.sh --workload search_r1     --variant all_mid  --mode burst --gpus 0,1,2,3 --tag ae-abl  # ~55 min
bash ae/ablation/run_ablation.sh --workload opencode      --variant la,ga,lg --mode burst --gpus 0,1,2   --tag ae-abl  # ~3.5h (1 parallel wave)
bash ae/ablation/run_ablation.sh --workload opencode      --variant all_mid  --mode burst --gpus 0,1,2,3 --tag ae-abl  # ~6h (2 parallel waves)
bash ae/ablation/run_ablation.sh --workload deep_research --variant all_mid  --mode burst --gpus 0,1,2,3 --tag ae-abl  # ~11h
```

### 4.4 Modular Microbenchmarks: Shared IVF & Initial Budget Sensitivity (Fig. 14a & Fig. 14c)
```bash
# Fig. 14a: Shared Faiss IVF GPU Byte Hit Rate & Tail Latency (1x A800, ~35 min)
bash ae/microbench/run_faiss_hit_tail.sh --gpu 0 --mode full --tag ae-faiss

# Fig. 14c: Initial GPU Budget Partition Sensitivity (8 Search-R1 splits ~1.5h; 4 non-1:1 OpenCode splits ~9.5h)
bash ae/microbench/run_sensitivity.sh --workload search_r1 --mode burst --gpus 0,1,2,3 --tag ae-sens
bash ae/microbench/run_sensitivity.sh --workload opencode  --mode burst --gpu 0        --tag ae-sens
```

### 4.5 Single-GPU RTX 4090 (`Qwen3-4B`, 24 GB) Per-Figure Commands
On an RTX 4090 (24 GB) host (`source ae/env_4090.sh`), run individual `Qwen3-4B` panels for Figures 8, 9, 10, 12, and 13:
```bash
source ae/env_4090.sh

# 1) Multi-Component Search-R1 (Qwen3-4B, 1x RTX 4090, Fig. 8 & Fig. 10)
#    Includes single-GPU HedraRAG, VectorLiteRAG, ThunderAgent, vLLM, SGLang, and Mosaic.
#    First run auto-calibrates the 12 GiB retrieval profile and 3 GB VectorLiteRAG shard (~10 min).
#    Burst (~25 min across all 6 systems) & Online RPS 0.5, 1.5, 3 (~2.7 h across all 6 systems):
for sys in mosaic hedrarag ta vllm sglang vectorliterag; do
  bash ae/main_exp/run_search_r1_4090.sh --system "${sys}" --mode burst  --gpu 0 --tag ae-sr1-4090
  bash ae/main_exp/run_search_r1_4090.sh --system "${sys}" --mode online --gpu 0 --tag ae-sr1-4090
done

# 2) Single-Component BFCL v4 (Qwen3-4B, 1x RTX 4090, 80 GB CPU KV offload, Fig. 9, 12, 13)
#    Burst (~3.6 h across 4 systems) & Online RPS 0.1, 0.2, 0.3 (~11.2 h across 4 systems):
for sys in mosaic ta sglang vllm; do
  bash ae/main_exp/run_bfcl.sh --model-preset qwen4b --system "${sys}" --mode burst  --gpu 0 --tag ae-bfcl4b
  bash ae/main_exp/run_bfcl.sh --model-preset qwen4b --system "${sys}" --mode online --gpu 0 --tag ae-bfcl4b
done

# 3) Single-Component mini-swe-agent (Qwen3-4B, 1x RTX 4090, 80 GB CPU KV offload, Fig. 9, 12, 13)
#    Burst (~13.8 h across 4 systems) & Online RPS 0.04, 0.08, 0.12 (~40.3 h across 4 systems):
for sys in mosaic ta sglang vllm; do
  bash ae/main_exp/run_mini_swe.sh --model-preset qwen4b --system "${sys}" --mode burst  --gpu 0 --tag ae-swe4b
  bash ae/main_exp/run_mini_swe.sh --model-preset qwen4b --system "${sys}" --mode online --gpu 0 --tag ae-swe4b
done
```

---

## 5. Plot Generation & Claim Verification (Step 4)

Generate all summary tables and figures (reads `$AE_RESULTS_ROOT`, overlays newly executed runs onto `ae/reference_results/`, and tags each row `measured` or `reference`):

```bash
# Default: overlay newly measured points onto reference baseline to render complete Fig. 8-15
MPLCONFIGDIR=/tmp/ae_mpl python3 ae/collect_and_plot.py --results-root "${AE_RESULTS_ROOT:-results/ae}"

# Measured-only mode: clears existing plots/ae_* outputs and plots/tabulates ONLY newly executed runs in $AE_RESULTS_ROOT
MPLCONFIGDIR=/tmp/ae_mpl python3 ae/collect_and_plot.py --results-root "${AE_RESULTS_ROOT:-results/ae}" --measured-only
```

**Expected Variance & Acceptance Criteria**:
- **Consistent scale for partial-run overlays (`ae/reference_results/`)**: All pre-recorded reference summaries in `ae/reference_results/*.csv` were collected under the **same Docker-free AE trace-replay setup** as `ae/run_all.sh` (not mixed with live-Docker runs). Consequently, executing a partial subset (such as `--mode core` or a single figure script) and overlaying onto `ae/reference_results/` keeps all systems and arrival-rate points on a consistent runtime scale, with each row explicitly tagged `measured` or `reference` in `plots/ae_*_summary.md`.
- **Variation vs. manuscript plots & across hardware**: Asynchronous multi-agent request interleaving, dynamic continuous batching (especially queueing-knee tail latency at high online RPS), recorded tool-delay replay (which eliminates live container startup overhead on `mini-swe-agent` and `OpenCode`), and host CPU/DRAM/PCIe differences shift absolute throughput and latency values relative to the manuscript plots. Reproduction should therefore be evaluated by **relative system ordering and qualitative speedup trends** on the same host:

| Claim ID | Paper Figure & Section | Generated Plot & Table (`$AE_RESULTS_ROOT/plots/`) | Expected Trend & Paper Claim |
| :--- | :--- | :--- | :--- |
| **C1** | **Fig. 8 (§9.2.1)**<br>Multi-Component Burst Throughput | `ae_multi_comp_throughput.pdf`<br>`ae_main_exp_summary.md` | **Mosaic achieves the highest burst throughput across every multi-component workload and hardware setting** (`Search-R1`, `Deep Research`, `OpenCode`), outperforming static SGLang/vLLM, ThunderAgent, VectorLiteRAG, HedraRAG, and Prism. |
| **C2** | **Fig. 9 (§9.2.1)**<br>Single-Component Burst Throughput | `ae_single_comp_throughput.pdf`<br>`ae_main_exp_summary.md` | **Mosaic achieves the highest burst throughput across every `BFCL` and `mini-swe-agent` model scale** (`Qwen3-4B`, `Qwen3-32B`, `Llama-3.3-70B`), outperforming SGLang, vLLM+LMCache, and ThunderAgent. |
| **C3** | **Fig. 10–13 (§9.2.2 & §9.3.1)**<br>Online Latency & Prefix Hit Rate | `ae_online_latency_{multi,opencode,single}.pdf`<br>`ae_prefix_hit_rate_vs_rps.pdf`<br>`ae_main_exp_summary.md` | • **Fig. 10–12**: As arrival rate increases, baseline queueing and re-prefill drive up tail latency, whereas **Mosaic curbs tail-latency growth across workloads and scales—sustaining the lowest P90 latency at medium/high RPS across multi-component configs (and across all OpenCode arrival rates), while outperforming SGLang and vLLM across all single-component scales and beating or closely tracking ThunderAgent**.<br>• **Fig. 13**: Baseline prefix cache hit rates degrade under KV memory pressure as RPS grows, whereas **Mosaic maintains a stable, flat high prefix cache hit rate** across arrival rates. |
| **C4** | **Fig. 14a (§9.3.2)**<br>Shared Faiss IVF Residency | `ae_faiss_hit_tail.pdf`<br>`ae_faiss_hit_tail_summary.md` | **`Ours > LFU > LRU` in GPU partition byte hit rate, with the lowest P90 retrieval latency** on both `Deep Research` and `Search-R1` under a fixed 20 GiB GPU pool. |
| **C5** | **Fig. 14b & 14c (§9.3.3)**<br>GMM Rebalancing & Sensitivity | `ae_budget_dynamics.pdf`<br>`ae_sensitivity.pdf`<br>`ae_sensitivity_summary.md` | • **Fig. 14b**: Main (8B) and Subagent (4B) KV budget shares rebalance dynamically online across main and subagent demand phases.<br>• **Fig. 14c**: Normalized throughput stays within **`< 10%`** of the default partition across all 13 initial budget splits (8 `Search-R1` + 5 `OpenCode`). |
| **C6** | **Fig. 15 (§9.4)**<br>AMS / LMM / GMM Ablation | `ae_ablation.pdf`<br>`ae_ablation_summary.md` | • `+LA` and `+GA` each independently improve burst throughput over `naive`.<br>• **`Full` achieves the highest throughput across all three workloads**. |

---

## 6. Troubleshooting & FAQ

- **`Port XXXX is already in use`**: Every runner cleans up its own `setsid` process group on exit; if a previous run was terminated with `SIGKILL` (and no other reviewer is active on the shared host per `nvidia-smi`), stop your lingering server processes by port/PID (e.g., `fuser -k 8000/tcp 18000/tcp`) and remove stale SHM segments owned by your stopped run.
- **`Too many open files` during high-concurrency burst**: Ensure `ulimit -n 65535` is active in your shell before starting `ae/run_all.sh`.
- **Running on specific GPU subsets**: Pass `--gpus 0,1,2,3` (4-GPU runs), `--gpu 0,1` (2-GPU 32B runs), or `--gpu 0` (1-GPU OpenCode / Fig. 14a runs) to any individual script.
