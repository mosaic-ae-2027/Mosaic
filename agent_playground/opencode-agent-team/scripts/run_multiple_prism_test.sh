#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project_dir="$(cd "${script_dir}/.." && pwd)"
cd "${project_dir}"

# TASK_RPS_LIST="0.016 0.02 0.024 0.028"
TASK_RPS_LIST="0.004 0.008 0.012"
for TASK_RPS in ${TASK_RPS_LIST}; do
  echo "Running test with TASK_RPS=${TASK_RPS}"
  OUTPUT_DIR="${project_dir}/runs/prism-qwen-8b-4b-replay-rps-${TASK_RPS}-$(date -u +%Y%m%d-%H%M)"
  ENABLE_ARBITRATION=1 MODE=replay \
    ENGINE_CONFIG="${project_dir}/configs/prestarted-qwen-8b-4b-arbiter.json" \
    bash "${script_dir}/run_swebench_arbitration.sh" \
      --task-rps "${TASK_RPS}" \
      --output-dir "${OUTPUT_DIR}" \
      --replay-trace "${project_dir}/runs/cloud-pro-flash-w8-instances100-v1162-20260727"
done

# echo "Running test with TASK_RPS=inf"
# OUTPUT_DIR="${project_dir}/runs/prism-qwen-8b-4b-replay-rps-inf-$(date -u +%Y%m%d-%H%M)"
# ENABLE_ARBITRATION=1 MODE=replay \
#   ENGINE_CONFIG="${project_dir}/configs/prestarted-qwen-8b-4b-arbiter.json" \
#   bash "${script_dir}/run_swebench_arbitration.sh" \
#     --output-dir "${OUTPUT_DIR}" \
#     --replay-trace "${project_dir}/runs/cloud-pro-flash-w8-instances100-v1162-20260727"
