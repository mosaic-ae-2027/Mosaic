#!/usr/bin/env bash
# =============================================================================
# ae/microbench/run_faiss_hit_tail.sh
# Unified AE runner for Paper Fig. 14a (Shared Data: IVF GPU Partition Hit Rate
# and Normalized P90 Retrieval Latency vs. LRU and LFU on 1xA800, 20 GiB pool).
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=ae/env.sh
source "${SCRIPT_DIR}/../env.sh"

GPU_ID="${SINGLE_GPU_ID}"
MODE="full"   # smoke | full
DRY_RUN=0
RUN_TAG="faiss-hit-tail-$(date -u +%Y%m%d-%H%M%S)"
FAISS_MICRO_PYTHON="${FAISS_HIT_TAIL_PYTHON:-${FAISS_PYTHON}}"
if [[ ! -x "${FAISS_MICRO_PYTHON}" ]]; then
  FAISS_MICRO_PYTHON="${FAISS_PYTHON}"
fi

usage() {
  cat <<'EOF'
Usage: bash ae/microbench/run_faiss_hit_tail.sh [options]

Options:
  --gpu <id>            Single idle physical A800 GPU ID (default: SINGLE_GPU_ID=0)
  --mode <smoke|full>   smoke: offline prep + single-episode smoke check
                        full:  offline prep + smoke + 2 calibrations + 3x2 paired blocks + plot (Fig. 14a)
  --tag <name>          Output tag under AE_RESULTS_ROOT/microbench/faiss_hit_tail
  --dry-run             Print resolved GPU UUID and commands without launching
  -h, --help            Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu|--gpus) GPU_ID="${2%%,*}"; shift 2 ;;
    --mode)    MODE="$2"; shift 2 ;;
    --tag)     RUN_TAG="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *)         ae_die "Unknown option: $1" ;;
  esac
done

case "${MODE}" in
  smoke|full) ;;
  *) ae_die "Unsupported --mode '${MODE}' (expected: smoke|full)" ;;
esac

GPU_UUID="$(nvidia-smi -i "${GPU_ID}" --query-gpu=uuid --format=csv,noheader | tr -d ' ')"
[[ -n "${GPU_UUID}" ]] || ae_die "Could not resolve UUID for GPU ${GPU_ID}"
GPU_USED_MIB="$(nvidia-smi -i "${GPU_ID}" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')"

BASE_DIR="${AE_RESULTS_ROOT}/microbench/faiss_hit_tail/${RUN_TAG}-${MODE}"
PLOT_DIR="${BASE_DIR}/figures"

ae_log "[Fig. 14a] Faiss Hit/Tail Microbench: gpu=${GPU_ID} (${GPU_UUID}, used=${GPU_USED_MIB} MiB) mode=${MODE}"
ae_log "Output dir: ${BASE_DIR}"

if [[ "${DRY_RUN}" == "1" ]]; then
  echo "[DRY-RUN] FAISS_HIT_TAIL_GPU_UUID=${GPU_UUID} FAISS_HIT_TAIL_PYTHON=${FAISS_MICRO_PYTHON} -> ${BASE_DIR}"
  exit 0
fi

(( GPU_USED_MIB < 500 )) || ae_die "GPU ${GPU_ID} (${GPU_UUID}) is not idle (${GPU_USED_MIB} MiB used)"
[[ ! -e "${BASE_DIR}" ]] || ae_die "Output directory already exists: ${BASE_DIR}"
mkdir -p "${BASE_DIR}"

export FAISS_HIT_TAIL_GPU_UUID="${GPU_UUID}"
export FAISS_HIT_TAIL_PYTHON="${FAISS_MICRO_PYTHON}"

ae_log "[Fig. 14a] Preparing frozen episodes & environment manifest -> ${BASE_DIR}/offline"
"${SGLANG_PYTHON}" "${REPO_DIR}/experiments/faiss_hit_tail/prepare.py" --output "${BASE_DIR}/offline"

"${SGLANG_PYTHON}" - "${REPO_DIR}" "${BASE_DIR}" "${WIKI_INDEX_PATH}" "${GPU_ID}" "${GPU_UUID}" <<'PY'
import hashlib, json, os, platform, shutil, subprocess, sys
from pathlib import Path

root = Path(sys.argv[1])
base = Path(sys.argv[2])
index_path = sys.argv[3]
gpu_id = sys.argv[4]
gpu_uuid = sys.argv[5]

exec_rel = [
    "faiss/faiss/python/engine/engine.py",
    "faiss/faiss/python/gpu_wrappers.py",
    "microbench/v2/run_point.py",
    "microbench/v3/run_point.py",
    "faiss/build/faiss/python/faiss/_swigfaiss.so",
]
pkg_rel = [
    "faiss/build/faiss/python/faiss/engine/engine.py",
    "faiss/build/faiss/python/faiss/gpu_wrappers.py",
    "faiss/build/faiss/python/faiss/__init__.py",
    "faiss/build/faiss/python/faiss/loader.py",
    "faiss/build/faiss/python/faiss/libfaiss_python_callbacks.so",
    "faiss/build/faiss/python/faiss/_swigfaiss.so",
]
gpu_info = subprocess.run(
    ["nvidia-smi", "--query-gpu=index,uuid,name,driver_version,memory.total", "--format=csv"],
    capture_output=True, text=True, check=True,
).stdout
env_payload = {
    "platform": platform.platform(),
    "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else [],
    "index": index_path,
    "execution_sources_sha256": {
        p: hashlib.sha256((root / p).read_bytes()).hexdigest() for p in exec_rel if (root / p).is_file()
    },
    "runtime_package_sources_sha256": {
        p: hashlib.sha256((root / p).read_bytes()).hexdigest() for p in pkg_rel if (root / p).is_file()
    },
    "initial_other_gpu_use": f"Isolated AE run targeting GPU {gpu_id} ({gpu_uuid}).",
    "gpu": gpu_info,
}
(base / "environment.json").write_text(json.dumps(env_payload, indent=2) + "\n", encoding="utf-8")

seed_dir = root / "results/faiss_hit_tail/20260910-single-gpu-cpuquant-v2"
prior_src = seed_dir / "prior_latency_context.csv"
if prior_src.is_file():
    shutil.copyfile(prior_src, base / "prior_latency_context.csv")
else:
    (base / "prior_latency_context.csv").write_text("workload,method,rps,p99_ms\n", encoding="utf-8")

amend_src = seed_dir / "runtime_amendment.json"
if amend_src.is_file():
    shutil.copyfile(amend_src, base / "runtime_amendment.json")
else:
    (base / "runtime_amendment.json").write_text(json.dumps({"protocol": "single-gpu-cpuquant-ae"}, indent=2) + "\n", encoding="utf-8")
PY

ae_log "[Fig. 14a] Running smoke verification -> ${BASE_DIR}/smoke"
setsid bash "${REPO_DIR}/experiments/faiss_hit_tail/run_live.sh" \
  --offline "${BASE_DIR}/offline" \
  --output "${BASE_DIR}/smoke" \
  --workload deep_research --arm all --rps 2 --smoke \
  >"${BASE_DIR}/smoke.stdout.log" 2>&1 &
smoke_pid=$!

"${SGLANG_PYTHON}" - "${BASE_DIR}/smoke_launch.json" "${smoke_pid}" <<'PY'
import json, sys, time
from pathlib import Path
Path(sys.argv[1]).write_text(json.dumps({"pid": int(sys.argv[2]), "started": time.time()}, indent=2) + "\n")
PY

# Always reap smoke_pid before entering suite.py so no zombie PID remains in
# `nvidia-smi --query-compute-apps` when suite.py checks GPU exclusivity.
wait "${smoke_pid}"
sleep 2

if [[ "${MODE}" == "smoke" ]]; then
  "${SGLANG_PYTHON}" - "${REPO_DIR}" "${BASE_DIR}" <<'PY'
import sys
from pathlib import Path
root = Path(sys.argv[1])
base = Path(sys.argv[2])
sys.path.insert(0, str(root / "experiments/faiss_hit_tail"))
from verify import verify
_, res = verify(base / "smoke", base / "offline")
assert res["valid"], res
print("[AE OK] Fig. 14a smoke verification passed:", base / "smoke")
PY
  exit 0
fi

ae_log "[Fig. 14a] Running full calibrated LRU/LFU/Mosaic suite + plotting -> ${PLOT_DIR}"
"${SGLANG_PYTHON}" -u "${REPO_DIR}/experiments/faiss_hit_tail/run_pipeline.py" \
  --base "${BASE_DIR}" \
  --output "${PLOT_DIR}"

ae_log "[Fig. 14a] Completed: ${PLOT_DIR}/faiss_hit_tail_relative.pdf"
