#!/usr/bin/env bash
set -euo pipefail
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd "${script_dir}/../.." && pwd)
python_bin="${FAISS_HIT_TAIL_PYTHON:-${FAISS_PYTHON:-python3}}"
source "${repo_root}/scripts/faiss_runtime_env.sh"
faiss_configure_runtime "${repo_root}" "${python_bin}"
if [[ -n "${FAISS_HIT_TAIL_GPU_UUID:-}" ]]; then
  export CUDA_VISIBLE_DEVICES="${FAISS_HIT_TAIL_GPU_UUID}"
fi
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=1 MKL_DYNAMIC=false OMP_PROC_BIND=false
export OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export FAISS_RESIZE_WORKER_FETCH_ENABLED=0 PYTHONDONTWRITEBYTECODE=1
export FAISS_MICROBENCH_SHM_NAMESPACE="hit_tail_single_$$"
shm_so="${repo_root}/results/response_curves/libfaiss_microbench_shm_namespace.so"
if [[ -f "${shm_so}" ]]; then
  export LD_PRELOAD="${shm_so}${LD_PRELOAD:+:${LD_PRELOAD}}"
fi
exec "${python_bin}" "${script_dir}/live.py" "$@"
