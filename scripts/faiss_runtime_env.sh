#!/usr/bin/env bash
# Runtime discovery shared by the Faiss launchers.
# Source this file after REPO_ROOT and PYTHON_BIN have been set.

faiss_prepend_path() {
    local var_name="$1" path="$2" current
    [ -d "$path" ] || return 0
    current="${!var_name:-}"
    case ":${current}:" in
        *":${path}:"*) return 0 ;;
    esac
    printf -v "$var_name" '%s%s' "$path" "${current:+:${current}}"
    export "$var_name"
}

faiss_configure_runtime() {
    local repo_root="$1" python_bin="$2"
    local build_python="${FAISS_LOCAL_PYTHONPATH:-${repo_root}/faiss/build/faiss/python}"
    local python_prefix conda_root mkl_dir

    if [ -d "${build_python}/faiss" ]; then
        faiss_prepend_path PYTHONPATH "$build_python"
    elif [ ! -f "${build_python}/_swigfaiss.so" ] && [ "${FAISS_REQUIRE_IN_TREE_BUILD:-0}" = "1" ]; then
        echo "[ERROR] Current-repository Faiss Python build is missing under: ${build_python}" >&2
        echo "[ERROR] Build it with the faiss conda Python before launching:" >&2
        echo "        PYTHON_EXEC=${python_bin} bash ${repo_root}/faiss/script/build_from_source.sh" >&2
        echo "        PYTHON=${python_bin} bash ${repo_root}/faiss/script/install.sh" >&2
        return 1
    fi
    faiss_prepend_path LD_LIBRARY_PATH "${repo_root}/faiss/build/faiss"
    faiss_prepend_path LD_LIBRARY_PATH "$build_python"
    faiss_prepend_path LD_LIBRARY_PATH "${build_python}/faiss"

    # Some locally built Faiss wheels link against MKL from the conda package
    # cache rather than copying it into the environment. Discover that runtime
    # from the selected interpreter instead of relying on a machine-specific
    # hard-coded package version.
    python_prefix="$($python_bin -c 'import sys; print(sys.prefix)' 2>/dev/null || true)"
    faiss_prepend_path LD_LIBRARY_PATH "${python_prefix}/lib"
    if [ -n "$python_prefix" ]; then
        conda_root="$(cd "${python_prefix}/../.." 2>/dev/null && pwd -P || true)"
        if [ -d "${conda_root}/pkgs" ]; then
            mkl_dir="$(find "${conda_root}/pkgs" -maxdepth 3 -type f -name 'libmkl_intel_lp64.so*' 2>/dev/null \
                | sed 's|/[^/]*$||' | sort -Vu | tail -n 1)"
            [ -n "$mkl_dir" ] && faiss_prepend_path LD_LIBRARY_PATH "$mkl_dir"
        fi
    fi

    if [ "${FAISS_REQUIRE_IN_TREE_BUILD:-0}" = "1" ]; then
        if ! "$python_bin" - <<'PY'
import faiss
from faiss.engine.engine import FaissEnginConfig

assert "schedule_profile_enabled" in FaissEnginConfig.__dataclass_fields__
assert hasattr(faiss, "registerPoolEvictionPythonCallback")
PY
        then
            echo "[ERROR] The selected Python does not load the current AGInf Faiss bindings." >&2
            echo "[ERROR] Install this checkout with:" >&2
            echo "        ${python_bin} -m pip install --force-reinstall --no-deps ${build_python}" >&2
            return 1
        fi
    fi
}
