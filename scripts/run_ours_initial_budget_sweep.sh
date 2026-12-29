#!/usr/bin/env bash
# Serially run FULL experiments with different initial parent/child budgets.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
RUNNER="${SCRIPT_DIR}/run_multiple_ours_online_gmm.sh"

# Each entry is PARENT_GIB:CHILD_GIB. Edit this list for the desired sweep.
BUDGET_PAIRS=(
  "40:5"
  "36:9"
)

cleanup_previous_runs() {
  local current_pgid pid pgid args cwd
  local -a groups=() pids=() containers=()
  current_pgid="$(ps -o pgid= -p "$$" | tr -d ' ')"

  while read -r pid pgid args; do
    [[ "${pid}" =~ ^[0-9]+$ && "${pgid}" =~ ^[0-9]+$ ]] || continue
    case "${args}" in
      *run_multiple_ours_online_gmm.sh*|*run_multi_ours_online_gmm*|\
      *start_multi_sglang_server_ours.sh*|*launch_sglang_with_kvcached.py*|\
      *online_quote_controller.py*|*online_budget_controller.py*|\
      *orchestration/telemetry.py*|\
      *opencode_agent_team.cli*|*opencode_agent_team.launch*)
        cwd="$(readlink -f "/proc/${pid}/cwd" 2>/dev/null || true)"
        [[ "${cwd}" == "${REPO_DIR}" || "${cwd}" == "${REPO_DIR}/"* ]] || continue
        if [[ "${pgid}" == "${current_pgid}" ]]; then
          [[ "${pid}" != "$$" ]] && pids+=("${pid}")
        elif [[ "${pgid}" -gt 1 ]]; then
          groups+=("${pgid}")
        fi
        ;;
    esac
  done < <(ps -eo pid=,pgid=,args= 2>/dev/null || true)

  if command -v fuser >/dev/null 2>&1; then
    for pid in $(fuser -n tcp 8000 8001 2>/dev/null || true); do
      pgid="$(ps -o pgid= -p "${pid}" 2>/dev/null | tr -d ' ')"
      if [[ "${pgid}" == "${current_pgid}" ]]; then
        [[ "${pid}" != "$$" ]] && pids+=("${pid}")
      elif [[ "${pgid}" =~ ^[0-9]+$ && "${pgid}" -gt 1 ]]; then
        groups+=("${pgid}")
      fi
    done
  fi

  if ((${#pids[@]})); then
    mapfile -t pids < <(printf '%s\n' "${pids[@]}" | sort -un)
    echo "[budget-sweep] stopping stale processes: ${pids[*]}"
    kill -TERM "${pids[@]}" 2>/dev/null || true
  fi

  if ((${#groups[@]})); then
    mapfile -t groups < <(printf '%s\n' "${groups[@]}" | sort -un)
    echo "[budget-sweep] stopping stale process groups: ${groups[*]}"
    for pgid in "${groups[@]}"; do
      kill -TERM -- "-${pgid}" 2>/dev/null || true
    done
    for _ in $(seq 1 100); do
      local alive=0
      for pgid in "${groups[@]}"; do
        kill -0 -- "-${pgid}" 2>/dev/null && alive=1
      done
      ((alive == 0)) && break
      sleep 0.1
    done
    for pgid in "${groups[@]}"; do
      kill -KILL -- "-${pgid}" 2>/dev/null || true
    done
  fi

  if ((${#pids[@]})); then
    kill -KILL "${pids[@]}" 2>/dev/null || true
  fi

  if command -v docker >/dev/null 2>&1; then
    mapfile -t containers < <(
      docker ps -aq --filter "label=opencode-agent-team=true" 2>/dev/null | sort -u
    )
    if ((${#containers[@]})); then
      echo "[budget-sweep] removing stale OpenCode containers: ${#containers[@]}"
      # A previous runner's EXIT trap may be deleting the same containers.
      # Treat "not found" and "removal in progress" as successful cleanup.
      docker rm -f "${containers[@]}" >/dev/null 2>&1 || true
      for _ in $(seq 1 50); do
        mapfile -t containers < <(
          docker ps -aq --filter "label=opencode-agent-team=true" 2>/dev/null | sort -u
        )
        ((${#containers[@]} == 0)) && break
        sleep 0.2
      done
      if ((${#containers[@]})); then
        echo "[budget-sweep] warning: ${#containers[@]} container removal(s) still completing"
      fi
    fi
  fi
}

cleanup_previous_runs

for budgets in "${BUDGET_PAIRS[@]}"; do
  IFS=: read -r parent_gib child_gib extra <<< "${budgets}"
  if [[ -z "${parent_gib}" || -z "${child_gib}" || -n "${extra}" ]]; then
    echo "Invalid budget pair '${budgets}'; expected PARENT_GIB:CHILD_GIB" >&2
    exit 2
  fi

  echo "[budget-sweep] starting FULL parent=${parent_gib} GiB child=${child_gib} GiB"
  env -u SWEEP_ID -u SWEEP_ROOT -u OURS_POOL_GIB \
    EXPERIMENT_MODE=FULL \
    OURS_PARENT_INITIAL_GIB="${parent_gib}" \
    OURS_CHILD_INITIAL_GIB="${child_gib}" \
    bash "${RUNNER}"
done

echo "[budget-sweep] all experiments finished"
