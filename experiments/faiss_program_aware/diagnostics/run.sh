#!/usr/bin/env bash
set -euo pipefail
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd "${script_dir}/../../.." && pwd)
output_dir=$1
mkdir -p "${output_dir}"
output_dir=$(cd "${output_dir}" && pwd)
source "${repo_root}/scripts/faiss_runtime_env.sh"
python_bin=/usr/bin/python3
faiss_configure_runtime "${repo_root}" "${python_bin}"
cc -O2 -shared -fPIC -fopenmp "${script_dir}/omp_probe.c" -ldl -o "${script_dir}/libomp_probe.so"
for thread_count in 1 4; do
    OMP_NUM_THREADS="${thread_count}" MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
      FAISS_OMP_PROBE_LOG="${output_dir}/native_env${thread_count}.jsonl" \
      LD_PRELOAD="${script_dir}/libomp_probe.so" \
      "${python_bin}" "${script_dir}/native_probe.py"
done
