#!/usr/bin/env bash
# =============================================================================
# ae/switch_model.sh — On 300 GiB AE disks, toggle between Llama-3.3-70B-Instruct
# (~131 GiB, used by 90% of A800 suites) and Qwen3-32B (~61 GiB, used only by
# single-component BFCL-32B & mini-swe-32B) when free disk cannot hold both.
#
# Usage:
#   bash ae/switch_model.sh status
#   bash ae/switch_model.sh qwen32b
#   bash ae/switch_model.sh llama70b
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=ae/env.sh
source "${SCRIPT_DIR}/env.sh"

ACTION="${1:-status}"
MODELS_DIR="$(dirname "${LLAMA70B_MODEL}")"
mkdir -p "${MODELS_DIR}"

HF_CLI=""
for cand in \
  "$(command -v hf 2>/dev/null || true)" \
  "$(command -v huggingface-cli 2>/dev/null || true)" \
  "${AE_BOX_ROOT:-/opt/mosaic-ae}/envs/faiss/bin/hf" \
  "${AE_BOX_ROOT:-/opt/mosaic-ae}/envs/faiss/bin/huggingface-cli"; do
  if [[ -n "${cand}" && -x "${cand}" ]]; then
    HF_CLI="${cand}"
    break
  fi
done

free_gib() {
  df -BG "${MODELS_DIR}" | awk 'NR==2 {gsub(/G/,"",$4); print $4}'
}

download_hf_model() {
  local repo_id="$1" target_dir="$2"
  [[ -n "${HF_CLI}" ]] || ae_die "Neither 'hf' nor 'huggingface-cli' found on PATH."
  # Auto-select reachable Hugging Face endpoint
  if [[ -z "${HF_ENDPOINT:-}" ]]; then
    if ! curl -I -s --max-time 4 https://huggingface.co >/dev/null 2>&1; then
      export HF_ENDPOINT="https://hf-mirror.com"
    fi
  fi
  ae_log "Downloading ${repo_id} -> ${target_dir} (HF_ENDPOINT=${HF_ENDPOINT:-https://huggingface.co})..."
  HF_HUB_OFFLINE=0 "${HF_CLI}" download "${repo_id}" \
    --local-dir "${target_dir}" \
    --exclude "original/*" "*.pth" "*.bin" "onnx/*" "*.msgpack"
  rm -rf "${target_dir}/.cache"
}

case "${ACTION}" in
  status)
    echo "Models directory : ${MODELS_DIR} (free: $(free_gib) GiB)"
    for label_path in \
      "Llama-3.3-70B-Instruct:${LLAMA70B_MODEL}" \
      "Qwen3-32B:${QWEN3_32B_MODEL}" \
      "Qwen3-8B:${QWEN3_8B_MODEL}" \
      "Qwen3-4B:${QWEN3_4B_MODEL}" \
      "multilingual-e5-large:${EMBEDDER_MODEL}"; do
      IFS=':' read -r lbl p <<<"${label_path}"
      if [[ -f "${p}/config.json" ]]; then
        sz="$(du -sh "${p}" 2>/dev/null | awk '{print $1}')"
        printf "  [READY]   %-24s %s (%s)\n" "${lbl}" "${p}" "${sz}"
      else
        printf "  [ABSENT]  %-24s %s\n" "${lbl}" "${p}"
      fi
    done
    ;;
  qwen32b)
    if [[ -f "${QWEN3_32B_MODEL}/config.json" ]] && compgen -G "${QWEN3_32B_MODEL}/*.safetensors" >/dev/null; then
      ae_log "Qwen3-32B is already staged at ${QWEN3_32B_MODEL}"
      exit 0
    fi
    avail="$(free_gib)"
    if (( avail < 70 )) && [[ -d "${LLAMA70B_MODEL}" ]]; then
      ae_log "Free disk is ${avail} GiB (< 70 GiB); removing ${LLAMA70B_MODEL} to make room for Qwen3-32B..."
      rm -rf "${LLAMA70B_MODEL}"
    fi
    download_hf_model "Qwen/Qwen3-32B" "${QWEN3_32B_MODEL}"
    ae_log "Qwen3-32B staged successfully (free: $(free_gib) GiB)."
    ;;
  llama70b)
    if [[ -f "${LLAMA70B_MODEL}/config.json" ]] && compgen -G "${LLAMA70B_MODEL}/*.safetensors" >/dev/null; then
      ae_log "Llama-3.3-70B-Instruct is already staged at ${LLAMA70B_MODEL}"
      exit 0
    fi
    avail="$(free_gib)"
    if (( avail < 145 )) && [[ -d "${QWEN3_32B_MODEL}" ]]; then
      ae_log "Free disk is ${avail} GiB (< 145 GiB); removing ${QWEN3_32B_MODEL} to make room for Llama-3.3-70B..."
      rm -rf "${QWEN3_32B_MODEL}"
    fi
    download_hf_model "meta-llama/Llama-3.3-70B-Instruct" "${LLAMA70B_MODEL}"
    ae_log "Llama-3.3-70B-Instruct staged successfully (free: $(free_gib) GiB)."
    ;;
  *)
    echo "Usage: bash ae/switch_model.sh <status|qwen32b|llama70b>" >&2
    exit 2
    ;;
esac
