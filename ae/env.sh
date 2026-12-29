#!/usr/bin/env bash
# =============================================================================
# ae/env.sh — Centralized paths, runtimes, and shared helpers for ASPLOS AE.
#
# All variables can be overridden via environment variables before sourcing or
# invoking any `ae/main_exp/run_*.sh` runner. Original trace/asset paths are
# preserved in place by default.
# =============================================================================

if [[ -z "${AE_ENV_LOADED:-}" ]]; then
  AE_ENV_LOADED=1

  AE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  REPO_DIR="$(cd "${AE_DIR}/.." && pwd)"
  export AE_DIR REPO_DIR
  export PATH="${AE_DIR}/bin:${PATH}"

  # Optional per-host overrides (gitignored)
  if [[ -z "${AE_ENV_SKIP_LOCAL:-}" && -f "${AE_DIR}/env.local.sh" ]]; then
    # shellcheck source=/dev/null
    source "${AE_DIR}/env.local.sh"
  fi

  # Auto-load isolated AE server layout (${AE_BOX_ROOT}, default /opt/mosaic-ae) when present
  export AE_BOX_ROOT="${AE_BOX_ROOT:-/opt/mosaic-ae}"
  if [[ -z "${AE_ENV_SKIP_AUTODETECT:-}" && -d "${AE_BOX_ROOT}/envs" && ( "${REPO_DIR}" == "${AE_BOX_ROOT}"/* || ! -f "${AE_DIR}/env.local.sh" ) && -f "${AE_DIR}/env_ae_box.sh" ]]; then
    # shellcheck source=ae/env_ae_box.sh
    source "${AE_DIR}/env_ae_box.sh"
  fi

  export no_proxy="localhost,127.0.0.1,::1"
  export NO_PROXY="localhost,127.0.0.1,::1"
  export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
  export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
  export FLASHINFER_WORKSPACE_BASE="${FLASHINFER_WORKSPACE_BASE:-/tmp/ae_flashinfer_cache}"

  # ---------------------------------------------------------------------------
  # 1. Hardware & Output Defaults
  # ---------------------------------------------------------------------------
  export SINGLE_GPU_ID="${SINGLE_GPU_ID:-0}"
  export TWO_GPU_IDS="${TWO_GPU_IDS:-0,1}"
  export FOUR_GPU_IDS="${FOUR_GPU_IDS:-0,1,2,3}"
  export AE_RESULTS_ROOT="${AE_RESULTS_ROOT:-${REPO_DIR}/results/ae}"

  # ---------------------------------------------------------------------------
  # 2. Python / CLI Runtimes
  # ---------------------------------------------------------------------------
  export MOSAIC_ENVS_DIR="${MOSAIC_ENVS_DIR:-${AE_BOX_ROOT}/envs}"
  export MOSAIC_MODELS_DIR="${MOSAIC_MODELS_DIR:-${REPO_DIR}/models}"
  export MOSAIC_DATA_DIR="${MOSAIC_DATA_DIR:-${REPO_DIR}/ae_data}"
  export SGLANG_PYTHON="${SGLANG_PYTHON:-$(command -v python3.12 || command -v python3)}"
  export FAISS_PYTHON="${FAISS_PYTHON:-${MOSAIC_ENVS_DIR}/faiss/bin/python}"
  export THUNDERAGENT_PYTHON="${THUNDERAGENT_PYTHON:-${MOSAIC_ENVS_DIR}/thunderagent/bin/python}"
  export BFCL_BIN="${BFCL_BIN:-${MOSAIC_ENVS_DIR}/bfcl/bin/bfcl}"
  export MINI_EXTRA_BIN="${MINI_EXTRA_BIN:-${MOSAIC_ENVS_DIR}/swe-agent/bin/mini-extra}"
  export MINI_EXTRA_PYTHON="${MINI_EXTRA_PYTHON:-${MOSAIC_ENVS_DIR}/swe-agent/bin/python}"
  export VLLM_PYTHON="${VLLM_PYTHON:-${MOSAIC_ENVS_DIR}/vllm-lmcache/bin/python}"
  export VLLM_LMCACHE_PYTHON="${VLLM_LMCACHE_PYTHON:-${MOSAIC_ENVS_DIR}/vllm-lmcache/bin/python}"

  # External baseline repositories (optional / specific baselines)
  export PRISM_KVCACHED_DIR="${PRISM_KVCACHED_DIR:-${REPO_DIR}/../kvcached}"
  if [[ -z "${VECTORLITERAG_REPO:-}" ]]; then
    if [[ -d "${REPO_DIR}/../VectorLiteRAG-baseline" && ! -d "${REPO_DIR}/../VectorLiteRAG-AE" ]]; then
      export VECTORLITERAG_REPO="${REPO_DIR}/../VectorLiteRAG-baseline"
    else
      export VECTORLITERAG_REPO="${REPO_DIR}/../VectorLiteRAG-AE"
    fi
  fi
  export VECTORLITERAG_PYTHON="${VECTORLITERAG_PYTHON:-${FAISS_PYTHON}}"
  export VECTORLITERAG_FAISS_PY="${VECTORLITERAG_FAISS_PY:-${REPO_DIR}/faiss/build/faiss/python}"
  if [[ -z "${HEDRARAG_REPO:-}" ]]; then
    if [[ -d "${REPO_DIR}/../HedraRAG-baseline" && ! -d "${REPO_DIR}/../HedraRAG_AE" ]]; then
      export HEDRARAG_REPO="${REPO_DIR}/../HedraRAG-baseline"
    else
      export HEDRARAG_REPO="${REPO_DIR}/../HedraRAG_AE"
    fi
  fi
  if [[ -z "${HEDRARAG_PYTHON:-}" ]]; then
    if [[ -x "${MOSAIC_ENVS_DIR}/hedrarag/bin/python" ]]; then
      export HEDRARAG_PYTHON="${MOSAIC_ENVS_DIR}/hedrarag/bin/python"
    else
      export HEDRARAG_PYTHON="${FAISS_PYTHON}"
    fi
  fi

  # ---------------------------------------------------------------------------
  # 3. Models & Shared Retrieval Corpus / 80GB IVF Index
  # ---------------------------------------------------------------------------
  export QWEN3_4B_MODEL="${QWEN3_4B_MODEL:-${MOSAIC_MODELS_DIR}/Qwen3-4B}"
  export QWEN3_8B_MODEL="${QWEN3_8B_MODEL:-${MOSAIC_MODELS_DIR}/Qwen3-8B}"
  export QWEN3_32B_MODEL="${QWEN3_32B_MODEL:-${MOSAIC_MODELS_DIR}/Qwen3-32B}"
  export LLAMA70B_MODEL="${LLAMA70B_MODEL:-${MOSAIC_MODELS_DIR}/Llama-3.3-70B-Instruct}"
  export EMBEDDER_MODEL="${EMBEDDER_MODEL:-${MOSAIC_MODELS_DIR}/multilingual-e5-large}"

  export WIKI_INDEX_PATH="${WIKI_INDEX_PATH:-${MOSAIC_DATA_DIR}/index/e5_IVF4096,Flat.index}"
  export WIKI_CORPUS_PATH="${WIKI_CORPUS_PATH:-${MOSAIC_DATA_DIR}/corpus/wiki-25-chunk-256.jsonl}"
  export SWEBENCH_LITE_DATASET="${SWEBENCH_LITE_DATASET:-${MOSAIC_DATA_DIR}/SWE-bench_Lite}"

  # ---------------------------------------------------------------------------
  # 4. Pre-Generated Traces (Original Locations Preserved)
  # ---------------------------------------------------------------------------
  export OPENCODE_REPLAY_TRACE="${OPENCODE_REPLAY_TRACE:-${REPO_DIR}/data/traces/opencode}"
  export SEARCH_R1_RECORDS="${SEARCH_R1_RECORDS:-${REPO_DIR}/data/traces/search_r1/records-1.jsonl}"
  export BROWSECOMP_RECORDS="${BROWSECOMP_RECORDS:-${REPO_DIR}/data/traces/deep_research/records_success_trunc.json}"
  export BFCL_REPLAY_RECORDS="${BFCL_REPLAY_RECORDS:-${REPO_DIR}/data/traces/bfcl/BFCL_v4_multi_turn_long_context_result.json}"
  export MINI_SWE_TRAJ_ROOT="${MINI_SWE_TRAJ_ROOT:-${REPO_DIR}/data/traces/mini_swe}"
  export MINI_SWE_INSTANCE_LIST="${MINI_SWE_INSTANCE_LIST:-${MINI_SWE_TRAJ_ROOT}/instances_100.txt}"

  # ---------------------------------------------------------------------------
  # 5. Sealed Calibration Profiles & Prebuilt Partitions
  # ---------------------------------------------------------------------------
  export RETRIEVAL_PROFILE_SEED_DIR="${RETRIEVAL_PROFILE_SEED_DIR:-${AE_DIR}/calibration/retrieval_4a800_profile_snapshot}"
  export RETRIEVAL_NO_CMM_PROFILE_SEED_DIR="${RETRIEVAL_NO_CMM_PROFILE_SEED_DIR:-${AE_DIR}/calibration/retrieval_4a800_no_cmm_profile_snapshot}"
  export VECTORLITERAG_PART_DIR="${VECTORLITERAG_PART_DIR:-${REPO_DIR}/results/retrieval_calibration/vectorliterag-search-r1-4a800-slo400-budget3g-total12g-v1}"
  export VECTORLITERAG_DR_PART_DIR="${VECTORLITERAG_DR_PART_DIR:-${VECTORLITERAG_REPO}/database/dr/4gpus_slo400}"
  export OPENCODE_PARENT_RECOVERY_PROFILE="${OPENCODE_PARENT_RECOVERY_PROFILE:-${AE_DIR}/calibration/opencode_parent_recovery_profile.json}"
  export OPENCODE_CHILD_RECOVERY_PROFILE="${OPENCODE_CHILD_RECOVERY_PROFILE:-${AE_DIR}/calibration/opencode_child_recovery_profile.json}"

  # ---------------------------------------------------------------------------
  # 6. Shared Helper Functions
  # ---------------------------------------------------------------------------
  ae_log() {
    printf '[AE %s] %s\n' "$(date -u +%H:%M:%S)" "$*"
  }

  ae_die() {
    printf '[AE ERROR] %s\n' "$*" >&2
    exit 1
  }

  ae_require_path() {
    local label="$1" path="$2"
    [[ -e "${path}" ]] || ae_die "Missing ${label}: ${path}"
  }

  ae_port_in_use() {
    local port="$1"
    "${SGLANG_PYTHON}" - "${port}" <<'PY' >/dev/null 2>&1
import socket, sys
s = socket.socket()
s.settimeout(0.5)
try:
    s.connect(("127.0.0.1", int(sys.argv[1])))
except OSError:
    raise SystemExit(1)
finally:
    s.close()
raise SystemExit(0)
PY
  }

  ae_require_free_port() {
    local port="$1"
    if ae_port_in_use "${port}"; then
      ae_die "Port ${port} is already in use; stop lingering services before running."
    fi
  }

  ae_wait_http() {
    local pid="$1" url="$2" label="$3" timeout_s="${4:-900}" elapsed=0
    while ((elapsed < timeout_s)); do
      if ! kill -0 "${pid}" 2>/dev/null; then
        ae_die "${label} exited unexpectedly during startup (checked ${url})."
      fi
      if curl --noproxy '*' --fail --silent --max-time 3 "${url}" >/dev/null 2>&1; then
        ae_log "${label} ready: ${url}"
        return 0
      fi
      sleep 2
      elapsed=$((elapsed + 2))
    done
    ae_die "Timed out after ${timeout_s}s waiting for ${label}: ${url}"
  }

  ae_wait_sglang_ready() {
    local pid="$1" port="$2" label="${3:-sglang}" timeout_s="${4:-900}" elapsed=0
    while ((elapsed < timeout_s)); do
      if ! kill -0 "${pid}" 2>/dev/null; then
        ae_die "${label} (port ${port}) exited unexpectedly during startup."
      fi
      if curl --noproxy '*' --fail --silent --max-time 3 "http://127.0.0.1:${port}/health" >/dev/null 2>&1 \
        || curl --noproxy '*' --fail --silent --max-time 3 "http://127.0.0.1:${port}/get_model_info" >/dev/null 2>&1; then
        ae_log "${label} ready on port ${port}"
        return 0
      fi
      sleep 2
      elapsed=$((elapsed + 2))
    done
    ae_die "Timed out after ${timeout_s}s waiting for ${label} on port ${port}"
  }

  ae_stop_pgids() {
    local my_pgid pgid
    my_pgid="$(ps -o pgid= -p $$ 2>/dev/null | tr -d ' ')"
    for pgid in "$@"; do
      [[ "${pgid}" =~ ^[1-9][0-9]*$ && "${pgid}" != "$$" && "${pgid}" != "${my_pgid}" ]] || continue
      kill -TERM -- "-${pgid}" 2>/dev/null || true
    done
    sleep 2
    for pgid in "$@"; do
      [[ "${pgid}" =~ ^[1-9][0-9]*$ && "${pgid}" != "$$" && "${pgid}" != "${my_pgid}" ]] || continue
      kill -KILL -- "-${pgid}" 2>/dev/null || true
    done
  }
fi
