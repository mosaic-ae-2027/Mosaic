#!/usr/bin/env bash
# =============================================================================
# ae/env_ae_box.sh — Isolated AE server environment (/opt/mosaic-ae, no NFS).
# Automatically sourced by ae/env.sh when /opt/mosaic-ae/envs exists and
# no local host override is present (or when sourced explicitly).
# =============================================================================

export AE_BOX_ROOT="${AE_BOX_ROOT:-/opt/mosaic-ae}"
export TMPDIR="${TMPDIR:-/tmp}"
export HF_HOME="${AE_BOX_ROOT}/.cache/huggingface"
export FLASHINFER_WORKSPACE_BASE="${TMPDIR}/ae_flashinfer_cache"
export TRITON_CACHE_DIR="${TMPDIR}/ae_triton_cache"
export TORCHINDUCTOR_CACHE_DIR="${TMPDIR}/ae_torchinductor_cache"
mkdir -p "${HF_HOME}" "${FLASHINFER_WORKSPACE_BASE}" "${TRITON_CACHE_DIR}" "${TORCHINDUCTOR_CACHE_DIR}"

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export PATH="${AE_BOX_ROOT}/envs/prism-arbiter/bin:${CUDA_HOME}/bin:${PATH}"
export LD_LIBRARY_PATH="/usr/lib/x86_64-linux-gnu:/lib/x86_64-linux-gnu:${CUDA_HOME}/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

# Runtimes (SGLang 0.5.9 uses container base /usr/bin/python3.12; others use /opt/mosaic-ae/envs/*)
export SGLANG_PYTHON="${SGLANG_PYTHON:-/usr/bin/python3.12}"
export FAISS_PYTHON="${FAISS_PYTHON:-${AE_BOX_ROOT}/envs/faiss/bin/python}"
export THUNDERAGENT_PYTHON="${THUNDERAGENT_PYTHON:-${AE_BOX_ROOT}/envs/thunderagent/bin/python}"
export BFCL_BIN="${BFCL_BIN:-${AE_BOX_ROOT}/envs/bfcl/bin/bfcl}"
export MINI_EXTRA_BIN="${MINI_EXTRA_BIN:-${AE_BOX_ROOT}/envs/swe-agent/bin/mini-extra}"
export MINI_EXTRA_PYTHON="${MINI_EXTRA_PYTHON:-${AE_BOX_ROOT}/envs/swe-agent/bin/python}"
export VLLM_PYTHON="${VLLM_PYTHON:-${AE_BOX_ROOT}/envs/vllm-lmcache/bin/python}"
export VLLM_LMCACHE_PYTHON="${VLLM_LMCACHE_PYTHON:-${AE_BOX_ROOT}/envs/vllm-lmcache/bin/python}"

# External baseline repositories (accept both *-AE and *-baseline folder names)
export PRISM_KVCACHED_DIR="${PRISM_KVCACHED_DIR:-${AE_BOX_ROOT}/baselines/prism-kvcached}"
if [[ -z "${VECTORLITERAG_REPO:-}" ]]; then
  if [[ -d "${AE_BOX_ROOT}/baselines/VectorLiteRAG-baseline" && ! -d "${AE_BOX_ROOT}/baselines/VectorLiteRAG-AE" ]]; then
    export VECTORLITERAG_REPO="${AE_BOX_ROOT}/baselines/VectorLiteRAG-baseline"
  else
    export VECTORLITERAG_REPO="${AE_BOX_ROOT}/baselines/VectorLiteRAG-AE"
  fi
fi
export VECTORLITERAG_PYTHON="${VECTORLITERAG_PYTHON:-${FAISS_PYTHON}}"
export VECTORLITERAG_FAISS_PY="${VECTORLITERAG_FAISS_PY:-${AE_BOX_ROOT}/Mosaic/faiss/build/faiss/python}"

# Build VectorLiteRAG temporary shards in /dev/shm (230 GiB RAM disk -> 0 GiB NVMe usage)
export VECTORLITERAG_PART_DIR="${VECTORLITERAG_PART_DIR:-/dev/shm/mosaic_ae_vlite_sr1_4a800}"
export VECTORLITERAG_DR_PART_DIR="${VECTORLITERAG_DR_PART_DIR:-/dev/shm/mosaic_ae_vlite_dr_4a800}"

# Models & 80GB Wikipedia IVF Corpus
export QWEN3_4B_MODEL="${QWEN3_4B_MODEL:-${AE_BOX_ROOT}/models/Qwen3-4B}"
export QWEN3_8B_MODEL="${QWEN3_8B_MODEL:-${AE_BOX_ROOT}/models/Qwen3-8B}"
export QWEN3_32B_MODEL="${QWEN3_32B_MODEL:-${AE_BOX_ROOT}/models/Qwen3-32B}"
export LLAMA70B_MODEL="${LLAMA70B_MODEL:-${AE_BOX_ROOT}/models/Llama-3.3-70B-Instruct}"
export EMBEDDER_MODEL="${EMBEDDER_MODEL:-${AE_BOX_ROOT}/models/multilingual-e5-large}"

export WIKI_INDEX_PATH="${WIKI_INDEX_PATH:-${AE_BOX_ROOT}/data/wiki-25-corpus/e5_IVF4096,Flat.index}"
export WIKI_CORPUS_PATH="${WIKI_CORPUS_PATH:-${AE_BOX_ROOT}/data/wiki-25-corpus/wiki-25-chunk-256.jsonl}"
export SWEBENCH_LITE_DATASET="${SWEBENCH_LITE_DATASET:-${AE_BOX_ROOT}/data/SWE-bench_Lite}"

# Replay Traces (1:1 layout with Mosaic-AE-Data)
export SEARCH_R1_RECORDS="${SEARCH_R1_RECORDS:-${AE_BOX_ROOT}/data/traces/search_r1/records-1.jsonl}"
export BROWSECOMP_RECORDS="${BROWSECOMP_RECORDS:-${AE_BOX_ROOT}/data/traces/deep_research/records_success_trunc.json}"
export BFCL_REPLAY_RECORDS="${BFCL_REPLAY_RECORDS:-${AE_BOX_ROOT}/data/traces/bfcl/BFCL_v4_multi_turn_long_context_result.json}"
export OPENCODE_REPLAY_TRACE="${OPENCODE_REPLAY_TRACE:-${AE_BOX_ROOT}/data/traces/opencode}"
export MINI_SWE_TRAJ_ROOT="${MINI_SWE_TRAJ_ROOT:-${AE_BOX_ROOT}/data/traces/mini_swe}"
export MINI_SWE_INSTANCE_LIST="${MINI_SWE_INSTANCE_LIST:-${MINI_SWE_TRAJ_ROOT}/instances_100.txt}"

# Sealed Calibration Profiles (stored inside ae/calibration/, zero results/ dependency)
export RETRIEVAL_PROFILE_SEED_DIR="${RETRIEVAL_PROFILE_SEED_DIR:-${AE_BOX_ROOT}/Mosaic/ae/calibration/retrieval_4a800_profile_snapshot}"
export RETRIEVAL_NO_CMM_PROFILE_SEED_DIR="${RETRIEVAL_NO_CMM_PROFILE_SEED_DIR:-${AE_BOX_ROOT}/Mosaic/ae/calibration/retrieval_4a800_no_cmm_profile_snapshot}"
export OPENCODE_PARENT_RECOVERY_PROFILE="${OPENCODE_PARENT_RECOVERY_PROFILE:-${AE_BOX_ROOT}/Mosaic/ae/calibration/opencode_parent_recovery_profile.json}"
export OPENCODE_CHILD_RECOVERY_PROFILE="${OPENCODE_CHILD_RECOVERY_PROFILE:-${AE_BOX_ROOT}/Mosaic/ae/calibration/opencode_child_recovery_profile.json}"
