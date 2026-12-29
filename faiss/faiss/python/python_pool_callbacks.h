/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstddef>
#include "Python.h"

namespace faiss::gpu {
class StandardGpuResources;
}

// NOTE: Python callback wrapper for PreallocMemoryPool eviction.
// This is a callable object (not a virtual subclass) because
// PoolEvictionCallback is a std::function typedef.
// Acquires GIL on entry, calls Python callable(bytes_needed) -> int,
// returns bytes actually freed.

struct PyCallbackPoolEviction {
    PyObject* callback;

    explicit PyCallbackPoolEviction(PyObject* callback);

    size_t operator()(size_t bytes_needed);

    ~PyCallbackPoolEviction();
};

// SWIG-friendly bridge for GpuResources::PoolEvictionCallback, which is a
// std::function and therefore cannot be constructed from PyCallbackPoolEviction
// by SWIG automatically. The registered C++ lambda owns the Python callback
// until it is replaced or unregistered.
void registerPoolEvictionPythonCallback(
        faiss::gpu::StandardGpuResources* resources,
        int device,
        PyObject* callback);

void unregisterPoolEvictionPythonCallback(
        faiss::gpu::StandardGpuResources* resources,
        int device);
