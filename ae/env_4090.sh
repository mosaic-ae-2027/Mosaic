#!/usr/bin/env bash
# =============================================================================
# ae/env_4090.sh — Environment overrides for the RTX 4090 (24 GB) AE testbed.
# Source this file before running `ae/main_exp/run_*.sh` on an RTX 4090 host.
# Override any variable via environment or an untracked `ae/env.local.sh`.
# =============================================================================

_AE_4090_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export AE_DIR="${AE_DIR:-${_AE_4090_DIR}}"
export REPO_DIR="${REPO_DIR:-$(cd "${_AE_4090_DIR}/.." && pwd)}"
if [[ -z "${AE_ENV_SKIP_LOCAL:-}" && -f "${_AE_4090_DIR}/env.local.sh" ]]; then
  # shellcheck source=/dev/null
  source "${_AE_4090_DIR}/env.local.sh"
fi

export AE_BOX_ROOT="${AE_BOX_ROOT:-${BASE_4090:-/opt/mosaic-ae}}"
export BASE_4090="${BASE_4090:-${AE_BOX_ROOT}}"
# Keep TMPDIR short (< 20 chars) so LMCache ZMQ AF_UNIX socket paths stay under
# Linux's 108-byte sun_path limit; heavy caches stay under ${BASE_4090}/.cache.
if [[ -z "${TMPDIR:-}" || "${#TMPDIR}" -gt 24 ]]; then
  export TMPDIR="/tmp/ae_4090"
fi
if [[ -z "${HF_HOME:-}" || "${HF_HOME}" == "/opt/.cache/huggingface" ]]; then
  export HF_HOME="${BASE_4090}/.cache/huggingface"
fi
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
export FLASHINFER_WORKSPACE_BASE="${FLASHINFER_WORKSPACE_BASE:-${BASE_4090}/.cache/flashinfer}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${BASE_4090}/.cache/triton}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-${BASE_4090}/.cache/torchinductor}"
mkdir -p "${TMPDIR}" "${HF_HOME}" "${FLASHINFER_WORKSPACE_BASE}" "${TRITON_CACHE_DIR}" "${TORCHINDUCTOR_CACHE_DIR}"

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.8}"
export PATH="${CUDA_HOME}/bin:${BASE_4090}/envs/sglang059/bin:${BASE_4090}/envs/faiss/bin:${PATH}"
export LD_LIBRARY_PATH="/usr/lib/x86_64-linux-gnu:/lib/x86_64-linux-gnu:${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"

export MOSAIC_PLATFORM="${MOSAIC_PLATFORM:-rtx4090}"
export SINGLE_GPU_ID="${SINGLE_GPU_ID:-0}"
if [[ -z "${VECTORLITERAG_REPO:-}" ]]; then
  if [[ -d "${BASE_4090}/baselines/VectorLiteRAG-baseline" && ! -d "${BASE_4090}/baselines/VectorLiteRAG-AE" ]]; then
    export VECTORLITERAG_REPO="${BASE_4090}/baselines/VectorLiteRAG-baseline"
  else
    export VECTORLITERAG_REPO="${BASE_4090}/baselines/VectorLiteRAG-AE"
  fi
fi
if [[ -z "${HEDRARAG_REPO:-}" ]]; then
  if [[ -d "${BASE_4090}/baselines/HedraRAG-baseline" && ! -d "${BASE_4090}/baselines/HedraRAG_AE" ]]; then
    export HEDRARAG_REPO="${BASE_4090}/baselines/HedraRAG-baseline"
  else
    export HEDRARAG_REPO="${BASE_4090}/baselines/HedraRAG_AE"
  fi
fi
if [[ -z "${SGLANG_PYTHON:-}" ]]; then
  if [[ -x "${BASE_4090}/envs/sglang059/bin/python" ]]; then
    export SGLANG_PYTHON="${BASE_4090}/envs/sglang059/bin/python"
  else
    export SGLANG_PYTHON="$(command -v python3.12 || command -v python3)"
  fi
fi
export FAISS_PYTHON="${FAISS_PYTHON:-${BASE_4090}/envs/faiss/bin/python}"
if [[ -z "${HEDRARAG_PYTHON:-}" ]]; then
  if [[ -x "${BASE_4090}/envs/hedrarag/bin/python" ]]; then
    export HEDRARAG_PYTHON="${BASE_4090}/envs/hedrarag/bin/python"
  else
    export HEDRARAG_PYTHON="${FAISS_PYTHON}"
  fi
fi
export THUNDERAGENT_PYTHON="${THUNDERAGENT_PYTHON:-${BASE_4090}/envs/thunderagent/bin/python}"
export BFCL_BIN="${BFCL_BIN:-${BASE_4090}/envs/bfcl/bin/bfcl}"
export MINI_EXTRA_BIN="${MINI_EXTRA_BIN:-${BASE_4090}/envs/swe-agent/bin/mini-extra}"
export MINI_EXTRA_PYTHON="${MINI_EXTRA_PYTHON:-${BASE_4090}/envs/swe-agent/bin/python}"
export VLLM_PYTHON="${VLLM_PYTHON:-${BASE_4090}/envs/vllm-lmcache/bin/python}"
export VLLM_LMCACHE_PYTHON="${VLLM_LMCACHE_PYTHON:-${BASE_4090}/envs/vllm-lmcache/bin/python}"

export QWEN3_4B_MODEL="${QWEN3_4B_MODEL:-${BASE_4090}/models/Qwen3-4B}"
export EMBEDDER_MODEL="${EMBEDDER_MODEL:-${BASE_4090}/models/multilingual-e5-large}"
export WIKI_INDEX_PATH="${WIKI_INDEX_PATH:-${BASE_4090}/data/wiki-25-corpus/e5_IVF4096,Flat.index}"
export WIKI_CORPUS_PATH="${WIKI_CORPUS_PATH:-${BASE_4090}/data/wiki-25-corpus/wiki-25-chunk-256.jsonl}"
export SEARCH_R1_RECORDS="${SEARCH_R1_RECORDS:-${BASE_4090}/data/traces/search_r1/records-1.jsonl}"
export BROWSECOMP_RECORDS="${BROWSECOMP_RECORDS:-${BASE_4090}/data/traces/deep_research/records_success_trunc.json}"
export SWEBENCH_LITE_DATASET="${SWEBENCH_LITE_DATASET:-${BASE_4090}/data/SWE-bench_Lite}"
export BFCL_REPLAY_RECORDS="${BFCL_REPLAY_RECORDS:-${BASE_4090}/data/traces/bfcl/BFCL_v4_multi_turn_long_context_result.json}"
export MINI_SWE_TRAJ_ROOT="${MINI_SWE_TRAJ_ROOT:-${BASE_4090}/data/traces/mini_swe}"
export MINI_SWE_INSTANCE_LIST="${MINI_SWE_INSTANCE_LIST:-${MINI_SWE_TRAJ_ROOT}/instances_100.txt}"

export CONTEXT_LENGTH="${CONTEXT_LENGTH:-77824}"
export HICACHE_SIZE="${HICACHE_SIZE:-80}"

# Cap OpenMP / OpenBLAS threads per worker so 16-way retrieval concurrency does
# not oversubscribe host CPU cores.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
