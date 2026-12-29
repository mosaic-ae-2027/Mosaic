# embedder_offload — sourceable env helper for the Faiss launch script.
#
# Usage in scripts/launch_faiss.sh (or any launcher), BEFORE the exec:
#
#   if [ "${FAISS_EMBEDDER_OFFLOAD:-false}" = "true" ]; then
#       source "${REPO_ROOT}/scripts/embedder_offload_env.sh"
#       embedder_offload_enable "${REPO_ROOT}"
#   fi
#
# It exports EMBEDDER_OFFLOAD=1, threads/plan knobs, and prepends the
# sitecustomize dir + repo root to PYTHONPATH so the patch arms in-process.
# It does NOT edit any library.  Set FAISS_EMBEDDER_OFFLOAD=false (default) for
# byte-for-byte pristine behavior.

embedder_offload_enable() {
    local repo_root="${1:?embedder_offload_enable: repo_root required}"
    local sitedir="${repo_root}/scripts/embedder_offload_sitecustomize"

    export EMBEDDER_OFFLOAD=1
    export EMBEDDER_OFFLOAD_THREADS="${FAISS_EMBEDDER_OFFLOAD_THREADS:-16}"
    export EMBEDDER_OFFLOAD_STRATEGY="${FAISS_EMBEDDER_OFFLOAD_STRATEGY:-s1}"
    # Whole-embedder toggle: 1 = offload entire embedder to CPU; default 0 = resident.
    export EMBEDDER_OFFLOAD_ACTIVE="${FAISS_EMBEDDER_OFFLOAD_ACTIVE:-0}"
    export EMBEDDER_OFFLOAD_MAX_BATCH="${FAISS_EMBEDDER_OFFLOAD_MAX_BATCH:-1}"
    if [ -n "${FAISS_EMBEDDER_OFFLOAD_CONTROL_FILE:-}" ]; then
        export EMBEDDER_OFFLOAD_CONTROL_FILE="${FAISS_EMBEDDER_OFFLOAD_CONTROL_FILE}"
    fi

    case ":${PYTHONPATH:-}:" in
        *":${sitedir}:"*) ;;
        *) export PYTHONPATH="${sitedir}${PYTHONPATH:+:${PYTHONPATH}}" ;;
    esac
    case ":${PYTHONPATH:-}:" in
        *":${repo_root}:"*) ;;
        *) export PYTHONPATH="${repo_root}:${PYTHONPATH}" ;;
    esac

    echo "[embedder_offload] enabled: strategy=${EMBEDDER_OFFLOAD_STRATEGY} " \
         "threads=${EMBEDDER_OFFLOAD_THREADS} active=${EMBEDDER_OFFLOAD_ACTIVE}" >&2
    echo "[embedder_offload] IMPORTANT: launch config must set " \
         "use_sentence_transformer=false so the HF Encoder backend is used." >&2
}
