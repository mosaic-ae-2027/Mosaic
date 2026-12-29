#!/bin/bash
# build_from_source.sh — Configure Faiss build with CMake
#
# Auto-detects CUDA architecture, Python path, and BLAS library.
# All settings can be overridden via environment variables.
#
# Usage:
#   bash script/build_from_source.sh
#
# Environment variables (all optional):
#   CUDA_ARCH           CUDA compute capabilities (e.g. "80" or "80;90")
#   PYTHON_EXEC         Path to Python executable
#   FAISS_ENABLE_GPU    ON/OFF  (default: ON)
#   FAISS_ENABLE_MKL    ON/OFF  (default: ON, falls back to OpenBLAS if MKL not found)
#   FAISS_OPT_LEVEL     generic/avx2/avx512/avx512_spr (default: avx512)
#   FAISS_BUILD_TYPE    Release/Debug/RelWithDebInfo (default: Release)
#   FAISS_ENABLE_TESTS  ON/OFF  (default: OFF)
#   MKLROOT              Intel MKL root (default: auto-detect under ../intel/oneapi/mkl)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

# ─── Color helpers ──────────────────────────────────────────────────────────
_info()  { echo -e "\033[32m[INFO]\033[0m  $*"; }
_warn()  { echo -e "\033[33m[WARN]\033[0m  $*"; }
_error() { echo -e "\033[31m[ERROR]\033[0m $*" >&2; }

# ─── Auto-detect CUDA architecture ─────────────────────────────────────────
detect_cuda_arch() {
    if command -v nvidia-smi &>/dev/null; then
        # Query compute capability from nvidia-smi (e.g. "8.0" → "80")
        local raw
        raw=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1)
        if [ -n "$raw" ]; then
            # "8.0" → "80", "9.0" → "90"
            echo "$raw" | tr -d '.'
            return
        fi
    fi
    # Fallback: cannot detect
    echo ""
}

# ─── Auto-detect Python executable ─────────────────────────────────────────
detect_python() {
    if [ -n "${VIRTUAL_ENV:-}" ] && [ -x "$VIRTUAL_ENV/bin/python" ]; then
        echo "$VIRTUAL_ENV/bin/python"
    elif [ -x "$PROJECT_ROOT/.venv/bin/python" ]; then
        echo "$PROJECT_ROOT/.venv/bin/python"
    else
        command -v python3 || command -v python
    fi
}

# ─── Resolve Intel oneAPI MKL root (MKLROOT) ───────────────────────────────
# Picks the newest version directory under .../mkl/<ver> (e.g. 2025.2).
detect_mklroot() {
    if [ -n "${MKLROOT:-}" ] && [ -d "$MKLROOT" ]; then
        echo "$MKLROOT"
        return
    fi
    local intel_mkl_base latest
    # Typical layouts: <repo>/intel/... (Faiss inside top-level repo) or
    # <parent-of-repo>/intel/... (e.g. AGInf-Mem/faiss → sibling intel/)
    local repo_root grandparent
    repo_root="$(cd "$PROJECT_ROOT/.." && pwd)"
    grandparent="$(cd "$PROJECT_ROOT/../.." && pwd)"
    for intel_mkl_base in \
        "${repo_root}/intel/oneapi/mkl" \
        "${grandparent}/intel/oneapi/mkl" \
        "${ONEAPI_ROOT:-/opt/intel/oneapi}/mkl"; do
        [ -d "$intel_mkl_base" ] || continue
        latest="$(find "$intel_mkl_base" -mindepth 1 -maxdepth 1 -type d \
            ! -name '.*' 2>/dev/null | sort -V | tail -1)"
        latest="${latest##*/}"
        if [ -n "$latest" ] && [ -d "$intel_mkl_base/$latest/lib" ]; then
            echo "$intel_mkl_base/$latest"
            return
        fi
    done
}

# ─── Resolve settings ──────────────────────────────────────────────────────
ENABLE_GPU="${FAISS_ENABLE_GPU:-ON}"
ENABLE_MKL="${FAISS_ENABLE_MKL:-ON}"
OPT_LEVEL="${FAISS_OPT_LEVEL:-avx512}"
BUILD_TYPE="${FAISS_BUILD_TYPE:-Release}"
ENABLE_TESTS="${FAISS_ENABLE_TESTS:-OFF}"

# CUDA architecture
if [ -z "${CUDA_ARCH:-}" ]; then
    CUDA_ARCH=$(detect_cuda_arch)
    if [ -z "$CUDA_ARCH" ]; then
        _warn "Could not auto-detect CUDA architecture."
        _warn "Set CUDA_ARCH env var (e.g. export CUDA_ARCH=80) or GPU build may fail."
        CUDA_ARCH="80"  # safe default for A100
    else
        _info "Auto-detected CUDA architecture: $CUDA_ARCH"
    fi
fi

# Python executable
if [ -z "${PYTHON_EXEC:-}" ]; then
    PYTHON_EXEC=$(detect_python)
fi
_info "Python: $PYTHON_EXEC"

# MKL: export MKLROOT for CMake FindMKL; extend LD_LIBRARY_PATH for link/runtime
if [ "$ENABLE_MKL" = "ON" ]; then
    if [ -z "${MKLROOT:-}" ]; then
        _detected_mkl=$(detect_mklroot || true)
        if [ -n "$_detected_mkl" ]; then
            export MKLROOT="$_detected_mkl"
        fi
        unset _detected_mkl
    fi
    if [ -n "${MKLROOT:-}" ] && [ -d "$MKLROOT" ]; then
        _info "MKL root: $MKLROOT"
        export LD_LIBRARY_PATH="${MKLROOT}/lib/intel64:${MKLROOT}/lib:${LD_LIBRARY_PATH:-}"
    else
        _info "BLAS: CMake will auto-detect (MKL if available, else OpenBLAS)"
    fi
else
    _info "BLAS: CMake will auto-detect (MKL if available, else OpenBLAS)"
fi

# ─── Clean previous build ──────────────────────────────────────────────────
BUILD_DIR="$PROJECT_ROOT/build"
if [ -d "$BUILD_DIR" ]; then
    _info "Removing previous build directory..."
    rm -rf "$BUILD_DIR"
fi

# ─── Resolve CUDA include path for CPU sources that include GPU headers ────
CUDA_EXTRA_CXX_FLAGS=""
if [ "$ENABLE_GPU" = "ON" ]; then
    CUDA_ROOT=""
    if [ -n "${CUDA_HOME:-}" ] && [ -d "$CUDA_HOME/include" ]; then
        CUDA_ROOT="$CUDA_HOME"
    elif [ -d "/usr/local/cuda/include" ]; then
        CUDA_ROOT="/usr/local/cuda"
    fi
    if [ -n "$CUDA_ROOT" ]; then
        _info "CUDA include: $CUDA_ROOT/include"
        CUDA_EXTRA_CXX_FLAGS="-I${CUDA_ROOT}/include"
        # Help CMake locate nvcc when CUDA bin is not on PATH
        if [ -z "${CUDACXX:-}" ] && [ -x "$CUDA_ROOT/bin/nvcc" ]; then
            export CUDACXX="$CUDA_ROOT/bin/nvcc"
            _info "CUDACXX: $CUDACXX"
        fi
        export PATH="$CUDA_ROOT/bin:$PATH"
    else
        _warn "Could not locate CUDA include directory; GPU header includes may fail."
    fi
fi

# ─── Run CMake ──────────────────────────────────────────────────────────────
_info "Configuring with CMake..."
_info "  GPU=$ENABLE_GPU  MKL=$ENABLE_MKL  OPT=$OPT_LEVEL  ARCH=$CUDA_ARCH"

cmake -B "$BUILD_DIR" "$PROJECT_ROOT" \
  -DFAISS_ENABLE_GPU="$ENABLE_GPU" \
  -DFAISS_ENABLE_CUVS=OFF \
  -DFAISS_ENABLE_TESTS="$ENABLE_TESTS" \
  -DCMAKE_BUILD_TYPE="$BUILD_TYPE" \
  -DBUILD_SHARED_LIBS=ON \
  -DFAISS_ENABLE_C_API=ON \
  -DFAISS_OPT_LEVEL="$OPT_LEVEL" \
  -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" \
  -DFAISS_ENABLE_PYTHON=ON \
  -DPython_EXECUTABLE="$PYTHON_EXEC" \
  -DBUILD_TESTING=OFF \
  -DFAISS_ENABLE_MKL="$ENABLE_MKL" \
  -DCMAKE_CXX_FLAGS="${CMAKE_CXX_FLAGS:-} ${CUDA_EXTRA_CXX_FLAGS}"

_info "CMake configuration complete. Build directory: $BUILD_DIR"
_info "Next step: bash script/install.sh"
