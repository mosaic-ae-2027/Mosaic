#!/usr/bin/env bash
# Shared model-pair deployment resolution for Ours launchers.

resolve_ours_deployment() {
  local repo_dir="$1" python_bin="$2" parent_model="$3" child_model="$4"
  local -a fields=()
  mapfile -t fields < <(
    "${python_bin}" "${repo_dir}/orchestration/deployment.py" \
      --parent-model "${parent_model}" --child-model "${child_model}" --lines
  )
  OURS_DEPLOYMENT_MATCHED="${fields[0]:-0}"
  OURS_DEPLOYMENT_ENGINE_CONFIG="${fields[1]:-}"
  OURS_DEPLOYMENT_POOL_GIB="${fields[2]:-}"
  OURS_DEPLOYMENT_PARENT_RECOVERY="${fields[3]:-}"
  OURS_DEPLOYMENT_CHILD_RECOVERY="${fields[4]:-}"
}
