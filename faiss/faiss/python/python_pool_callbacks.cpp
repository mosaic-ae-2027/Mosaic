/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <faiss/impl/FaissAssert.h>
#include <faiss/gpu/StandardGpuResources.h>
#include <faiss/python/python_pool_callbacks.h>

#include <memory>

namespace {

struct PyThreadLock {
    PyGILState_STATE gstate;

    PyThreadLock() {
        gstate = PyGILState_Ensure();
    }

    ~PyThreadLock() {
        PyGILState_Release(gstate);
    }
};

} // namespace

PyCallbackPoolEviction::PyCallbackPoolEviction(PyObject* callback)
        : callback(callback) {
    PyThreadLock gil;
    Py_INCREF(callback);
}

size_t PyCallbackPoolEviction::operator()(size_t bytes_needed) {
    PyThreadLock gil;
    PyObject* result = PyObject_CallFunction(callback, "(n)", bytes_needed);
    if (result == nullptr) {
        FAISS_THROW_MSG("PyCallbackPoolEviction: Python callback raised an exception");
    }
    size_t freed = PyLong_AsSize_t(result);
    Py_DECREF(result);
    return freed;
}

PyCallbackPoolEviction::~PyCallbackPoolEviction() {
    PyThreadLock gil;
    Py_DECREF(callback);
}

void registerPoolEvictionPythonCallback(
        faiss::gpu::StandardGpuResources* resources,
        int device,
        PyObject* callback) {
    FAISS_THROW_IF_NOT_MSG(resources, "resources must not be null");
    FAISS_THROW_IF_NOT_MSG(callback, "callback must not be null");
    auto impl = resources->getResources();
    FAISS_THROW_IF_NOT_MSG(impl, "resources implementation is unavailable");
    auto holder = std::make_shared<PyCallbackPoolEviction>(callback);
    impl->registerPoolEvictionCallback(
            device, [holder](size_t bytes_needed) {
                return (*holder)(bytes_needed);
            });
}

void unregisterPoolEvictionPythonCallback(
        faiss::gpu::StandardGpuResources* resources,
        int device) {
    FAISS_THROW_IF_NOT_MSG(resources, "resources must not be null");
    auto impl = resources->getResources();
    FAISS_THROW_IF_NOT_MSG(impl, "resources implementation is unavailable");
    impl->unregisterPoolEvictionCallback(device);
}
