#!/bin/bash
# install.sh — Build Faiss and install the Python package
#
# Run this after build_from_source.sh has configured the build.
#
# Usage:
#   bash script/install.sh
#
# Environment variables (all optional):
#   FAISS_OPT_LEVEL    Must match the value used in build_from_source.sh
#                      (default: avx512)
#   FAISS_BUILD_JOBS   Parallel job count for make (default: nproc)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
BUILD_DIR="$PROJECT_ROOT/build"

_info()  { echo -e "\033[32m[INFO]\033[0m  $*"; }
_error() { echo -e "\033[31m[ERROR]\033[0m $*" >&2; }

# ─── Validate build directory ──────────────────────────────────────────────
if [ ! -d "$BUILD_DIR" ]; then
    _error "Build directory not found: $BUILD_DIR"
    _error "Run 'bash script/build_from_source.sh' first."
    exit 1
fi

OPT_LEVEL="${FAISS_OPT_LEVEL:-avx512}"
JOBS="${FAISS_BUILD_JOBS:-$(nproc)}"

# ─── Build ──────────────────────────────────────────────────────────────────
_info "Building faiss (jobs=$JOBS)..."
make -C "$BUILD_DIR" -j"$JOBS" faiss

if [ "$OPT_LEVEL" != "generic" ]; then
    _info "Building faiss_${OPT_LEVEL}..."
    make -C "$BUILD_DIR" -j"$JOBS" "faiss_${OPT_LEVEL}"
fi

_info "Building swigfaiss (Python bindings)..."
make -C "$BUILD_DIR" -j"$JOBS" swigfaiss

# ─── Install Python package ────────────────────────────────────────────────
_info "Installing Python package..."
PYTHON_PKG_DIR="$BUILD_DIR/faiss/python"

if [ ! -d "$PYTHON_PKG_DIR" ]; then
    _error "Python package directory not found: $PYTHON_PKG_DIR"
    exit 1
fi

if command -v uv &>/dev/null; then
    if [ -n "${PYTHON_EXEC:-}" ]; then
        uv pip install --python "$PYTHON_EXEC" "$PYTHON_PKG_DIR"
    else
        uv pip install "$PYTHON_PKG_DIR"
    fi
else
    "${PYTHON_EXEC:-python3}" -m pip install "$PYTHON_PKG_DIR"
fi

_info "Faiss Python package installed successfully."
_info "Verify with: python -c 'import faiss; print(faiss.__version__)'"
