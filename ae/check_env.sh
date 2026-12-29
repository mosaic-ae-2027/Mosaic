#!/usr/bin/env bash
# =============================================================================
# ae/check_env.sh — Preflight verification for ASPLOS Artifact Evaluation.
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=ae/env.sh
source "${SCRIPT_DIR}/env.sh"

CHECK_PLATFORM="${MOSAIC_PLATFORM:-}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --platform) CHECK_PLATFORM="$2"; shift 2 ;;
    *) echo "Usage: bash ae/check_env.sh [--platform a800|rtx4090]" >&2; exit 2 ;;
  esac
done
if [[ -z "${CHECK_PLATFORM}" ]]; then
  if command -v nvidia-smi >/dev/null 2>&1 && [[ "$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1)" == *4090* ]]; then
    CHECK_PLATFORM="rtx4090"
  else
    CHECK_PLATFORM="a800"
  fi
fi

FAILURES=0
WARNINGS=0

ok()   { printf '  [OK]   %s\n' "$*"; }
warn() { printf '  [WARN] %s\n' "$*"; WARNINGS=$((WARNINGS + 1)); }
fail() { printf '  [FAIL] %s\n' "$*"; FAILURES=$((FAILURES + 1)); }

check_path() {
  local level="$1" label="$2" path="$3"
  if [[ -e "${path}" ]]; then
    ok "${label}: ${path}"
  elif [[ "${level}" == "warn" ]]; then
    warn "${label} missing (optional baseline): ${path}"
  else
    fail "${label} missing: ${path}"
  fi
}

echo "=== 1. Hardware & Docker ==="
if command -v nvidia-smi >/dev/null 2>&1; then
  gpu_count="$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l | tr -d ' ')"
  ok "Found ${gpu_count} GPU(s):"
  nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu --format=csv,noheader | sed 's/^/         /'
else
  fail "nvidia-smi not found"
fi
if command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1; then
  ok "Docker daemon reachable"
else
  warn "Docker daemon not reachable (not needed for default --mock-tools AE replay; only required for --real-docker)"
fi

echo "=== 2. Python & CLI Runtimes ==="
if PYTHONPATH="${REPO_DIR}:${REPO_DIR}/gmm:${REPO_DIR}/kvcached" "${SGLANG_PYTHON}" -c \
  'import torch, sglang, kvcached, gmm, ams; from kvcached import vmm_ops; print(f"torch={torch.__version__}, sglang={sglang.__version__}, kvcached={kvcached.__file__}")' 2>/dev/null; then
  ok "SGLang + Mosaic (kvcached/gmm/ams) importable via ${SGLANG_PYTHON}"
else
  fail "Failed to import torch/sglang/kvcached/gmm/ams via ${SGLANG_PYTHON}"
fi

if CUDA_VISIBLE_DEVICES="${SINGLE_GPU_ID:-0}" PYTHONPATH="${REPO_DIR}:${REPO_DIR}/gmm" "${FAISS_PYTHON}" -c 'import faiss, torch, sentence_transformers, gmm.cli.main; from faiss import gpu_wrappers; assert hasattr(gpu_wrappers, "_compute_ivf_list_assignment"); print(f"faiss_gpus={faiss.get_num_gpus()}, torch={torch.__version__}")' 2>/dev/null; then
  ok "FAISS + GMM daemon runtime ready via ${FAISS_PYTHON}"
else
  fail "FAISS/GMM runtime check failed: ${FAISS_PYTHON}"
fi

if "${THUNDERAGENT_PYTHON}" -c 'import ThunderAgent' 2>/dev/null; then
  ok "ThunderAgent importable via ${THUNDERAGENT_PYTHON}"
else
  fail "ThunderAgent import failed: ${THUNDERAGENT_PYTHON}"
fi

check_path req  "BFCL CLI"            "${BFCL_BIN}"
check_path req  "mini-swe-agent CLI"  "${MINI_EXTRA_BIN}"
if "${MINI_EXTRA_PYTHON}" -c 'import minisweagent.run.extra.swebench, datasets' 2>/dev/null; then
  ok "mini-swe-agent swebench + datasets importable via ${MINI_EXTRA_PYTHON}"
else
  fail "mini-swe-agent swebench/datasets import failed: ${MINI_EXTRA_PYTHON}"
fi
check_path warn "vLLM Python"         "${VLLM_PYTHON}"
check_path warn "VectorLiteRAG repo"  "${VECTORLITERAG_REPO}"
if [[ "${CHECK_PLATFORM}" == "rtx4090" ]]; then
  check_path warn "HedraRAG_AE repo"  "${HEDRARAG_REPO}"
fi
check_path warn "Prism kvcached dir"  "${PRISM_KVCACHED_DIR}"
if command -v kvarbiter >/dev/null 2>&1; then
  ok "kvarbiter on PATH: $(command -v kvarbiter)"
else
  warn "kvarbiter not on PATH (needed only for OpenCode --system prism; install via: ${SGLANG_PYTHON} -m pip install -e '${PRISM_KVCACHED_DIR}[arbiter]' --no-build-isolation)"
fi

echo "=== 3. Models & 80GB Wikipedia IVF Index (platform=${CHECK_PLATFORM}) ==="
check_path req "Qwen3-4B"               "${QWEN3_4B_MODEL}/config.json"
if [[ "${CHECK_PLATFORM}" == "rtx4090" ]]; then
  check_path warn "Qwen3-8B (A800 OpenCode)"               "${QWEN3_8B_MODEL}/config.json"
  check_path warn "Qwen3-32B (A800 32B)"                   "${QWEN3_32B_MODEL}/config.json"
  check_path warn "Llama-3.3-70B-Instruct (A800 70B)"      "${LLAMA70B_MODEL}/config.json"
else
  check_path req "Qwen3-8B"               "${QWEN3_8B_MODEL}/config.json"
  if [[ -e "${QWEN3_32B_MODEL}/config.json" ]]; then
    ok "Qwen3-32B: ${QWEN3_32B_MODEL}/config.json"
  elif [[ -e "${LLAMA70B_MODEL}/config.json" ]]; then
    warn "Qwen3-32B not currently staged (run 'bash ae/switch_model.sh qwen32b' before 32B single-component runs): ${QWEN3_32B_MODEL}"
  else
    fail "Qwen3-32B missing: ${QWEN3_32B_MODEL}/config.json"
  fi
  if [[ -e "${LLAMA70B_MODEL}/config.json" ]]; then
    ok "Llama-3.3-70B-Instruct: ${LLAMA70B_MODEL}/config.json"
  elif [[ -e "${QWEN3_32B_MODEL}/config.json" ]]; then
    warn "Llama-3.3-70B-Instruct not currently staged (run 'bash ae/switch_model.sh llama70b' before 70B runs): ${LLAMA70B_MODEL}"
  else
    fail "Llama-3.3-70B-Instruct missing: ${LLAMA70B_MODEL}/config.json"
  fi
fi
check_path req "multilingual-e5-large"  "${EMBEDDER_MODEL}/config.json"
check_path req "Wikipedia IVF index"    "${WIKI_INDEX_PATH}"
check_path req "Wikipedia corpus"       "${WIKI_CORPUS_PATH}"
check_path req "SWE-bench_Lite dataset" "${SWEBENCH_LITE_DATASET}/data/test-00000-of-00001.parquet"

echo "=== 4. Traces & Calibration Artifacts ==="
if [[ "${CHECK_PLATFORM}" == "rtx4090" ]]; then
  check_path warn "OpenCode replay trace (A800)"     "${OPENCODE_REPLAY_TRACE}"
  check_path req  "Search-R1 replay records"         "${SEARCH_R1_RECORDS}"
  check_path warn "Deep Research replay records"     "${BROWSECOMP_RECORDS}"
else
  check_path req  "OpenCode replay trace"            "${OPENCODE_REPLAY_TRACE}"
  check_path req  "Search-R1 replay records"         "${SEARCH_R1_RECORDS}"
  check_path req  "Deep Research replay records"     "${BROWSECOMP_RECORDS}"
fi
check_path req  "BFCL replay records"             "${BFCL_REPLAY_RECORDS}"
check_path req  "mini-swe-agent traj root"        "${MINI_SWE_TRAJ_ROOT}/swebench_output_kimi"
check_path req  "mini-swe-agent instance list"    "${MINI_SWE_INSTANCE_LIST}"
check_path req  "Retrieval calibration snapshot"  "${RETRIEVAL_PROFILE_SEED_DIR}/snapshot.json"
check_path req  "Retrieval no-CMM snapshot"       "${RETRIEVAL_NO_CMM_PROFILE_SEED_DIR}/snapshot.json"
check_path req  "OpenCode parent recovery profile" "${OPENCODE_PARENT_RECOVERY_PROFILE}"
check_path req  "OpenCode child recovery profile"  "${OPENCODE_CHILD_RECOVERY_PROFILE}"
for ref_csv in \
  ae_main_exp_summary.csv \
  ae_ablation_summary.csv \
  ae_sensitivity_summary.csv \
  ae_faiss_hit_tail_summary.csv \
  ae_budget_dynamics_reference.csv; do
  check_path req "Reference CSV (${ref_csv})" "${AE_DIR}/reference_results/${ref_csv}"
done
check_path warn "VectorLiteRAG partition dir"     "${VECTORLITERAG_PART_DIR}/partition_meta.json"

echo "=== 5. Default Service Ports ==="
for port in 8000 8001 8301 9000 18000 18033 18301; do
  if ae_port_in_use "${port}"; then
    warn "Port ${port} is currently busy"
  else
    ok "Port ${port} is free"
  fi
done

echo "=== Summary ==="
echo "Failures: ${FAILURES}, Warnings: ${WARNINGS}"
((FAILURES == 0)) || exit 1
