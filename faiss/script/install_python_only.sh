#!/usr/bin/env bash
# install_python_only.sh — Fast refresh when only Faiss Python code changed.
#
# Default mode does not build C++ and does not run pip. It copies .py files
# and lightweight package data such as engine/config/*.json
# into every Python package location used by this repo:
#   1. build/faiss/python            staging root used by setup.py
#   2. build/faiss/python/faiss      importable package used by launch scripts
#   3. current env site-packages/faiss, if faiss is installed there
#
# Use --mode pip only when package metadata / entry points need reinstalling.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
BUILD_DIR="${FAISS_BUILD_DIR:-$PROJECT_ROOT/build}"
PYTHON_SRC_ROOT="$PROJECT_ROOT/faiss/python"
BUILD_STAGING_DIR="$BUILD_DIR/faiss/python"
BUILD_IMPORT_DIR="$BUILD_STAGING_DIR/faiss"

MODE="${FAISS_PYTHON_ONLY_MODE:-sync}"
PYTHON_BIN="${PYTHON:-python}"
SYNC_SITE="${FAISS_PYTHON_ONLY_SYNC_SITE:-true}"
CHECK_NATIVE="${FAISS_PYTHON_ONLY_CHECK_NATIVE:-true}"
COMPILE_CHECK="${FAISS_PYTHON_ONLY_COMPILE_CHECK:-true}"
DRY_RUN=false

_info()  { echo -e "\033[32m[INFO]\033[0m  $*"; }
_warn()  { echo -e "\033[33m[WARN]\033[0m  $*"; }
_error() { echo -e "\033[31m[ERROR]\033[0m $*" >&2; }

usage() {
    cat <<'EOF'
Usage:
  bash faiss/script/install_python_only.sh [options]

Options:
  --mode sync|pip        sync: copy Python files only (default)
                         pip:  sync, then pip install --force-reinstall --no-deps
  --python PATH          Python interpreter for site-packages detection
                         (default: $PYTHON or python)
  --build-dir DIR        Faiss build directory (default: faiss/build)
  --no-site              Do not copy into current env site-packages/faiss
  --no-native-check      Skip warning for newer native/CMake/SWIG files
  --no-compile-check     Skip Python syntax check after syncing
  --dry-run              Print copy targets without writing
  -h, --help             Show help

Fast path after editing Python only:
  bash faiss/script/install_python_only.sh

Fallback if package metadata changed:
  bash faiss/script/install_python_only.sh --mode pip
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --mode)
            MODE="$2"
            shift 2
            ;;
        --python)
            PYTHON_BIN="$2"
            shift 2
            ;;
        --build-dir)
            BUILD_DIR="$2"
            BUILD_STAGING_DIR="$BUILD_DIR/faiss/python"
            BUILD_IMPORT_DIR="$BUILD_STAGING_DIR/faiss"
            shift 2
            ;;
        --no-site)
            SYNC_SITE=false
            shift
            ;;
        --no-native-check)
            CHECK_NATIVE=false
            shift
            ;;
        --no-compile-check)
            COMPILE_CHECK=false
            shift
            ;;
        --dry-run)
            DRY_RUN=true
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            _error "Unknown option: $1"
            usage
            exit 1
            ;;
    esac
done

case "$MODE" in
    sync|pip) ;;
    *)
        _error "--mode must be sync or pip, got: $MODE"
        exit 1
        ;;
esac

if [ ! -d "$PYTHON_SRC_ROOT" ]; then
    _error "Python source directory not found: $PYTHON_SRC_ROOT"
    exit 1
fi

if [ ! -d "$BUILD_DIR" ]; then
    _error "Build directory not found: $BUILD_DIR"
    _error "Run 'bash faiss/script/build_from_source.sh' first."
    exit 1
fi

if [ ! -d "$BUILD_STAGING_DIR" ]; then
    _error "Python build staging directory not found: $BUILD_STAGING_DIR"
    _error "Run a full Faiss Python install once before using Python-only sync."
    exit 1
fi

if [ ! -d "$BUILD_IMPORT_DIR" ]; then
    _error "Importable build package not found: $BUILD_IMPORT_DIR"
    _error "Run 'bash faiss/script/install.sh' once to create build/faiss/python/faiss."
    exit 1
fi

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    _error "Python interpreter not found: $PYTHON_BIN"
    exit 1
fi

if [ "$CHECK_NATIVE" = true ] && [ -f "$BUILD_DIR/CMakeCache.txt" ]; then
    newer_native=$(
        find "$PROJECT_ROOT/faiss" -type f \( \
            -name "*.cpp" -o -name "*.c" -o -name "*.h" -o -name "*.hpp" \
            -o -name "*.cu" -o -name "*.cuh" -o -name "*.swig" \
            -o -name "CMakeLists.txt" \
        \) -newer "$BUILD_DIR/CMakeCache.txt" 2>/dev/null | head -n 1
    )
    if [ -n "$newer_native" ]; then
        _warn "Native/CMake/SWIG file is newer than CMakeCache.txt:"
        _warn "  $newer_native"
        _warn "Continuing with Python-only sync; run faiss/script/install.sh if native code changed."
    fi
fi

has_any_so=false
for so in "$BUILD_IMPORT_DIR"/_swigfaiss*.so "$BUILD_STAGING_DIR"/_swigfaiss*.so; do
    if [ -f "$so" ]; then
        has_any_so=true
        break
    fi
done
if [ "$has_any_so" = false ]; then
    _error "No _swigfaiss*.so found under $BUILD_STAGING_DIR or $BUILD_IMPORT_DIR"
    _error "The build tree is incomplete; run 'bash faiss/script/install.sh' once."
    exit 1
fi

site_faiss_dir=""
if [ "$SYNC_SITE" = true ]; then
    site_faiss_dir=$(
        "$PYTHON_BIN" - <<'PY' 2>/dev/null || true
import importlib.util
from pathlib import Path

spec = importlib.util.find_spec("faiss")
if spec and spec.origin:
    print(Path(spec.origin).resolve().parent)
PY
    )
    if [ -n "$site_faiss_dir" ] && [ ! -d "$site_faiss_dir" ]; then
        _warn "Detected faiss package path does not exist, skipping site sync: $site_faiss_dir"
        site_faiss_dir=""
    fi
fi

same_path() {
    local a="$1"
    local b="$2"
    [ -n "$a" ] && [ -n "$b" ] && [ "$(cd "$a" 2>/dev/null && pwd -P)" = "$(cd "$b" 2>/dev/null && pwd -P)" ]
}

copy_one() {
    local src="$1"
    local dst="$2"
    if [ "$DRY_RUN" = true ]; then
        echo "  $src -> $dst"
        return 0
    fi
    mkdir -p "$(dirname "$dst")"
    if [ -f "$dst" ] && cmp -s "$src" "$dst"; then
        return 1
    fi
    cp -p "$src" "$dst"
    return 0
}

sync_tree() {
    local target="$1"
    local include_setup="$2"
    local label="$3"
    local total=0
    local copied=0
    local rel src dst

    if [ -z "$target" ]; then
        return 0
    fi
    if [ "$DRY_RUN" = false ]; then
        mkdir -p "$target"
    fi
    _info "Syncing Python/package-data files to $label: $target"
    while IFS= read -r -d '' src; do
        rel="${src#$PYTHON_SRC_ROOT/}"
        if [ "$include_setup" = false ] && [ "$rel" = "setup.py" ]; then
            continue
        fi
        total=$((total + 1))
        dst="$target/$rel"
        if copy_one "$src" "$dst"; then
            copied=$((copied + 1))
        fi
    done < <(find "$PYTHON_SRC_ROOT" -type f \( -name "*.py" -o -name "*.json" \) ! -path "*/__pycache__/*" -print0)
    _info "  updated $copied / $total files"
}

sync_generated_swig() {
    local target="$1"
    local label="$2"
    local total=0
    local copied=0
    local src dst base

    if [ -z "$target" ]; then
        return 0
    fi
    if [ "$DRY_RUN" = false ]; then
        mkdir -p "$target"
    fi
    _info "Syncing generated SWIG files to $label: $target"
    for src in \
        "$BUILD_STAGING_DIR"/_swigfaiss*.so \
        "$BUILD_STAGING_DIR"/swigfaiss*.py \
        "$BUILD_STAGING_DIR"/libfaiss_python_callbacks.so; do
        [ -f "$src" ] || continue
        total=$((total + 1))
        base="$(basename "$src")"
        dst="$target/$base"
        if copy_one "$src" "$dst"; then
            copied=$((copied + 1))
        fi
    done
    _info "  updated $copied / $total files"
}

_info "Mode:          $MODE"
_info "Python:        $PYTHON_BIN"
_info "Source:        $PYTHON_SRC_ROOT"
_info "Build staging: $BUILD_STAGING_DIR"
_info "Build import:  $BUILD_IMPORT_DIR"
if [ -n "$site_faiss_dir" ]; then
    _info "Site package:  $site_faiss_dir"
elif [ "$SYNC_SITE" = false ]; then
    _info "Site package:  disabled"
else
    _warn "Site package:  faiss not importable by $PYTHON_BIN; skipping site sync"
fi

# setup.py belongs in the staging root, but not inside importable faiss/.
sync_tree "$BUILD_STAGING_DIR" true "build staging"
sync_tree "$BUILD_IMPORT_DIR" false "build import package"
sync_generated_swig "$BUILD_IMPORT_DIR" "build import package"

if [ -n "$site_faiss_dir" ] && ! same_path "$site_faiss_dir" "$BUILD_IMPORT_DIR"; then
    sync_tree "$site_faiss_dir" false "site-packages"
    sync_generated_swig "$site_faiss_dir" "site-packages"
fi

if [ "$COMPILE_CHECK" = true ] && [ "$DRY_RUN" = false ]; then
    _info "Running Python syntax check on synced source..."
    "$PYTHON_BIN" -m compileall -q "$PYTHON_SRC_ROOT"
fi

if [ "$MODE" = "pip" ]; then
    _info "Running pip reinstall from $BUILD_STAGING_DIR ..."
    "$PYTHON_BIN" -m pip install --force-reinstall --no-deps "$BUILD_STAGING_DIR"
fi

_info "Done. Python-only refresh complete."
_info "Launch scripts use: $BUILD_STAGING_DIR"
_info "Verify with: $PYTHON_BIN -c 'import faiss; print(faiss.__file__)'"
