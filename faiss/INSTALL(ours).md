# Building Faiss (AGInf-Mem Fork) from Source

This guide covers building our custom Faiss fork with GPU memory pool, IVF eviction, and IPC extensions.

---

## Prerequisites

### 1. Python 3.10 (Recommended) + uv

Python 3.10 is recommended for the best compatibility with CUDA, PyTorch, and
our custom extensions. We recommend using [uv](https://docs.astral.sh/uv/) to
manage Python versions and virtual environments.

> Note: Python 3.12 may work but is less tested (reported from Faiss official repo).

```bash
# Install uv (if not already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Create a virtual environment with Python 3.10
uv venv --python 3.10

# Activate the virtual environment
source .venv/bin/activate
```

### 2. Build Essentials

A C++17 compiler with OpenMP support is required.

```bash
# Ubuntu/Debian
sudo apt install build-essential gcc g++

# Verify
g++ --version   # Need GCC >= 7 for C++17
```

### 3. CMake >= 3.24

```bash
# Install via pip (user-level, no sudo required)
uv pip install cmake

# Or install from source (user-level)
CMAKE_VERSION=3.31.6
wget https://github.com/Kitware/CMake/releases/download/v${CMAKE_VERSION}/cmake-${CMAKE_VERSION}-linux-x86_64.tar.gz
tar xzf cmake-${CMAKE_VERSION}-linux-x86_64.tar.gz
export PATH="$PWD/cmake-${CMAKE_VERSION}-linux-x86_64/bin:$PATH"
# Add the above export to ~/.bashrc to make it persistent
```

### 4. BLAS Library

Faiss requires a BLAS library for linear algebra operations. The build system
supports **automatic detection** with the following priority:

| Option | Flag | Best for | Speed |
|--------|------|----------|-------|
| **Intel MKL** (default) | `-DFAISS_ENABLE_MKL=ON` | Intel CPUs | Fastest |
| **OpenBLAS** (fallback) | `-DFAISS_ENABLE_MKL=OFF` | Any CPU / quick setup | Good |

**How it works in CMake:**
- When `FAISS_ENABLE_MKL=ON` (default): CMake tries `find_package(MKL)`.
  If MKL is found, it links against MKL. If not found, it **automatically
  falls back** to `find_package(BLAS)` + `find_package(LAPACK)`.
- When `FAISS_ENABLE_MKL=OFF`: CMake skips MKL and directly uses generic
  BLAS + LAPACK (typically OpenBLAS).

#### Option A: Intel MKL (recommended for Intel CPUs)

```bash
# Install Intel oneAPI MKL
# Download from: https://www.intel.com/content/www/us/en/developer/tools/oneapi/onemkl.html
# Or via apt:
sudo apt install intel-oneapi-mkl-devel

# Set environment (add to ~/.bashrc)
source /opt/intel/oneapi/setvars.sh
# Or set MKLROOT manually:
export MKLROOT=/opt/intel/oneapi/mkl/latest

# Verify
echo $MKLROOT
ls $MKLROOT/lib/intel64/libmkl_core.so
```

#### Option B: OpenBLAS (simpler setup)

```bash
# Ubuntu/Debian
sudo apt install libopenblas-dev liblapack-dev

# Verify
dpkg -l | grep openblas
```

### 5. CUDA Toolkit (for GPU support)

CUDA >= 11.8 is required; CUDA 12.x is recommended.

```bash
# Check existing installation
nvcc --version
nvidia-smi

# Install CUDA toolkit from: https://developer.nvidia.com/cuda-downloads
# Or via package manager (Ubuntu example for CUDA 12.x):
# See https://developer.nvidia.com/cuda-12-x-download-archive
```

### 6. SWIG >= 4.0 (for Python bindings)

```bash
# Ubuntu/Debian
sudo apt install swig

# Verify
swig -version
```

---

## Quick Build (Recommended)

The easiest way to build is using the provided scripts:

```bash
cd faiss/

# Step 1: Configure (generates build/ directory)
bash script/build_from_source.sh

# Step 2: Build & install Python package
bash script/install.sh
```

The build script auto-detects:
- **CUDA architecture** from your GPU via `nvidia-smi`
- **Python path** from `$VIRTUAL_ENV` or system `python3`
- **MKL** from `$MKLROOT` (falls back to OpenBLAS if not found)

### Customizing the Build

Override defaults via environment variables:

```bash
# Use specific CUDA architectures
export CUDA_ARCH="80;90"

# Use specific Python
export PYTHON_EXEC=/path/to/python3.10

# Disable MKL, use OpenBLAS instead
export FAISS_ENABLE_MKL=OFF

# Disable GPU support entirely
export FAISS_ENABLE_GPU=OFF

# Then run the build
bash script/build_from_source.sh
bash script/install.sh
```

---

## Manual Build (Step-by-Step)

### Step 1: CMake Configuration

```bash
cd faiss/

cmake -B build . \
  -DFAISS_ENABLE_GPU=ON \
  -DFAISS_ENABLE_CUVS=OFF \
  -DFAISS_ENABLE_TESTS=OFF \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON \
  -DFAISS_ENABLE_C_API=ON \
  -DFAISS_OPT_LEVEL=avx512 \
  -DCMAKE_CUDA_ARCHITECTURES="80" \
  -DFAISS_ENABLE_PYTHON=ON \
  -DPython_EXECUTABLE=$(which python3) \
  -DBUILD_TESTING=OFF \
  -DFAISS_ENABLE_MKL=ON
```

Key options:

| Option | Default | Description |
|--------|---------|-------------|
| `FAISS_ENABLE_GPU` | `ON` | Build GPU index support |
| `FAISS_ENABLE_MKL` | `ON` | Try Intel MKL; falls back to OpenBLAS |
| `FAISS_OPT_LEVEL` | `generic` | SIMD level: `generic`, `avx2`, `avx512` |
| `CMAKE_CUDA_ARCHITECTURES` | - | GPU compute capability (e.g. `"80"` for A100) |
| `BUILD_SHARED_LIBS` | `OFF` | Build `.so` instead of `.a` |
| `FAISS_ENABLE_C_API` | `OFF` | Build C API for IPC |

### Step 2: Compile

```bash
# Build core library
make -C build -j faiss

# Build SIMD-optimized variant (must match FAISS_OPT_LEVEL)
make -C build -j faiss_avx512    # if OPT_LEVEL=avx512
# make -C build -j faiss_avx2    # if OPT_LEVEL=avx2

# Build Python SWIG bindings
make -C build -j swigfaiss
```

### Step 3: Install Python Package

```bash
cd build/faiss/python/
uv pip install --force-reinstall .
# Or: pip install --force-reinstall .
```

### Verify Installation

```python
import faiss
print(faiss.__version__)

# Check GPU support
print(f"GPU count: {faiss.get_num_gpus()}")

# Quick test
import numpy as np
d, n = 64, 1000
xb = np.random.random((n, d)).astype('float32')
index = faiss.IndexFlatL2(d)
index.add(xb)
D, I = index.search(xb[:5], 10)
print(f"Search result shape: {I.shape}")
```
