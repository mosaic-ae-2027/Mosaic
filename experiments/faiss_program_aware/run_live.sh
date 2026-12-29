#!/usr/bin/env bash
set -euo pipefail
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd "${script_dir}/../.." && pwd)
legacy_root="${repo_root}"
python_bin=/usr/bin/python3
source "${legacy_root}/scripts/faiss_runtime_env.sh"
faiss_configure_runtime "${legacy_root}" "${python_bin}"
export CUDA_VISIBLE_DEVICES=0,1,2,3
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=1 MKL_DYNAMIC=false OMP_PROC_BIND=false
export OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export FAISS_RESIZE_WORKER_FETCH_ENABLED=0
export PYTHONDONTWRITEBYTECODE=1
export FAISS_MICROBENCH_SHM_NAMESPACE="pa_v4_$$"
export LD_PRELOAD="${repo_root}/results/response_curves/libfaiss_microbench_shm_namespace.so${LD_PRELOAD:+:${LD_PRELOAD}}"
exec "${python_bin}" "${script_dir}/live.py" "$@"
