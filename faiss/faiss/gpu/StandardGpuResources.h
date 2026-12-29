// @lint-ignore-every LICENSELINT
/**
 * Copyright (c) Facebook, Inc. and its affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */
/*
 * Copyright (c) 2023-2024, NVIDIA CORPORATION.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#if defined USE_NVIDIA_CUVS
#include <raft/core/device_resources.hpp>
#include <rmm/mr/host/pinned_memory_resource.hpp>
#endif

#include <faiss/gpu/GpuResources.h>
#include <faiss/gpu/utils/DeviceUtils.h>
#include <faiss/gpu/utils/StackDeviceMemory.h>
#include <functional>
#include <map>
#include <unordered_map>
#include <vector>

#pragma GCC visibility push(default)
namespace faiss {
namespace gpu {

/// NOTE: PreallocMemoryPool is a class that manages a pool of memory
class PreallocMemoryPool;

/// Standard implementation of the GpuResources object that provides for a
/// temporary memory manager
class StandardGpuResourcesImpl : public GpuResources {
   public:
    StandardGpuResourcesImpl();

    ~StandardGpuResourcesImpl() override;

    /// Does the given GPU support bfloat16?
    bool supportsBFloat16(int device) override;

    /// Disable allocation of temporary memory; all temporary memory
    /// requests will call cudaMalloc / cudaFree at the point of use
    void noTempMemory();

    /// Specify that we wish to use a certain fixed size of memory on
    /// all devices as temporary memory. The ceiling is now proportional
    /// to total VRAM (5% capped at 1.5 GiB, floored at 128 MiB);
    /// requested values above the ceiling are capped. To avoid any
    /// temporary memory allocation, pass 0.
    void setTempMemory(size_t size);

    /// Specify an amount of device memory to pre-allocate per GPU.
    /// If > 0, device allocations must fit within this reservation.
    /// Temporary-memory overflow bypasses this pool and uses cudaMalloc.
    void setDeviceMemoryReservation(size_t size);

    /// NOTE: Override the PreallocMemoryPool minimum chunk size.
    /// Default (0 / unset) = kDefaultMinChunkSize = 64 MiB. When set > 0, the
    /// pool will be allocated as a single chunk if the override >= pool size,
    /// otherwise as ceil(pool_size / override) chunks of `override` bytes
    /// each. Must be called BEFORE pool init (initializeForDevice); late calls
    /// are silently ignored (pool already constructed). Used by heterag /
    /// literag baselines to bypass chunk-aware packing; see INV-HET-SC-1.
    void setPoolMinChunkSize(size_t bytes);

    /// Set amount of pinned memory to allocate, for async GPU <-> CPU
    /// transfers
    void setPinnedMemory(size_t size);

    /// Called to change the stream for work ordering. We do not own `stream`;
    /// i.e., it will not be destroyed when the GpuResources object gets cleaned
    /// up.
    /// We are guaranteed that all Faiss GPU work is ordered with respect to
    /// this stream upon exit from an index or other Faiss GPU call.
    void setDefaultStream(int device, cudaStream_t stream) override;

    /// Revert the default stream to the original stream managed by this
    /// resources object, in case someone called `setDefaultStream`.
    void revertDefaultStream(int device);

    /// Returns the stream for the given device on which all Faiss GPU work is
    /// ordered.
    /// We are guaranteed that all Faiss GPU work is ordered with respect to
    /// this stream upon exit from an index or other Faiss GPU call.
    cudaStream_t getDefaultStream(int device) override;

#if defined USE_NVIDIA_CUVS
    /// Returns the raft handle for the given device which can be used to
    /// make calls to other raft primitives.
    raft::device_resources& getRaftHandle(int device) override;
#endif

    /// Called to change the work ordering streams to the null stream
    /// for all devices
    void setDefaultNullStreamAllDevices();

    /// If enabled, will print every GPU memory allocation and deallocation to
    /// standard output
    void setLogMemoryAllocations(bool enable);

   public:
    /// Internal system calls

    /// Initialize resources for this device
    void initializeForDevice(int device) override;

    cublasHandle_t getBlasHandle(int device) override;

    std::vector<cudaStream_t> getAlternateStreams(int device) override;

    /// Allocate non-temporary GPU memory
    void* allocMemory(const AllocRequest& req) override;

    /// Returns a previous allocation
    void deallocMemory(int device, void* in) override;

    size_t getTempMemoryAvailable(int device) const override;

    /// Export a description of memory used for Python
    std::map<int, std::map<std::string, std::pair<int, size_t>>> getMemoryInfo()
            const;

    std::pair<void*, size_t> getPinnedMemory() override;

    cudaStream_t getAsyncCopyStream(int device) override;

    /// Request a resize of the device memory reservation pool
    bool requestDeviceMemoryReservationResize(
            int device,
            size_t newSize,
            bool allowShrink) override;

    /// Attach to a shared memory IPC command queue for pool resize
    void setPreallocPoolIpc(
            const std::string& name,
            size_t capacity) override;

    /// Poll IPC queue and apply resize commands
    size_t pollPreallocPoolIpc() override;

    /// Return prealloc pool stats for all devices
    std::map<int, PreallocPoolStats> getPreallocPoolStats() const override;

    /// Return prealloc pool stats for a single device
    PreallocPoolStats getPreallocPoolStatsForDevice(int device) const override;

    /// Return per-chunk information for a device (for BFD placement strategy)
    std::vector<ChunkInfo> getChunkInfo(int device) const override;

    /// Define the retained physical prefix before a coordinated shrink.
    bool preparePoolBackingExtent(
            int device,
            size_t targetBytes) override;

#ifndef SWIG
    /// True while a shrink is actively being applied on ``device``. Search
    /// callers can use this as a barrier so a budget-driven shrink drains the
    /// current batch and is not starved by newly admitted searches.
    bool isPoolShrinkBarrierActive(int device) const;

    /// Block until the active shrink barrier for ``device`` clears.
    /// Returns true iff the caller actually waited. Optional output pointers
    /// receive the observed shrink epoch, target bytes, and wait duration.
    bool waitForPoolShrinkBarrier(
            int device,
            uint64_t* epoch = nullptr,
            int64_t* targetBytes = nullptr,
            uint64_t* waitNs = nullptr);
#endif

    // NOTE: Register/unregister pool eviction/fetch callbacks
    void registerPoolEvictionCallback(int device, PoolEvictionCallback cb)
            override;
    void unregisterPoolEvictionCallback(int device) override;
    void registerPoolFetchCallback(int device, PoolFetchCallback cb) override;
    void unregisterPoolFetchCallback(int device) override;
    void registerChunkActivationCallback(
            int device, PoolChunkActivationCallback cb) override;
    void registerChunkActivationBatchCallback(
            int device, PoolChunkActivationBatchCallback cb) override;
    void unregisterChunkActivationCallback(int device) override;
    void registerChunkEvictionCallback(
            int device, PoolChunkEvictionCallback cb) override;
    void registerChunkEvictionBatchCallback(
            int device, PoolChunkEvictionBatchCallback cb) override;
    void unregisterChunkEvictionCallback(int device) override;

    // NOTE: MUB T-3 — publish per-device expand upper bound
    void setExpandUpperBound(int device, int64_t bytes) override;

    // NOTE: PIN T-2 — return bytes allocated for
    // AllocType::PinnedIVFOversized on the given device. Used by MUB Layer 2
    // (engine.py) to account pinned oversized lists in the published upper
    // bound (INV-PIN-1), and by _print_initialization_stats for the
    // `K pinned (X.XX GB)` log line (INV-PIN-15).
    size_t getPinnedOversizedBytes(int device) const;

    // NOTE: PIN T-2 — thread-local toggle for the pin-oversized
    // routing. When active, subsequent allocMemory calls with
    // AllocType::IVFLists are rewritten to AllocType::PinnedIVFOversized
    // and bypass the pool (direct cudaMalloc). Used by
    // GpuIndexIVFFlat::pinOversizedList (T-3). Idempotent; call with false
    // to restore default routing.
    static void setPinOversizedMode(bool enable);
    static bool pinOversizedModeActive();
    static void setForceTempOverflowMode(bool enable);
    static bool forceTempOverflowModeActive();

    /// IVF-list pool placement domain: 0=any, 1=backing extent,
    /// 2=chunks added by the latest expansion. Thread-local and scoped by
    /// GpuIndexIVFFlat batch migration helpers.
    static void setPoolAllocationDomain(int domain);
    static int poolAllocationDomain();

   protected:
    /// Have GPU resources been initialized for this device yet?
    bool isInitialized(int device) const;

    /// Adjust the default temporary memory allocation based on the total GPU
    /// memory size
    static size_t getDefaultTempMemForGPU(int device, size_t requested);

   protected:
    /// Set of currently outstanding memory allocations per device
    /// device -> (alloc request, allocated ptr)
    std::unordered_map<int, std::unordered_map<void*, AllocRequest>> allocs_;

    /// Temporary memory provider, per each device
    std::unordered_map<int, std::unique_ptr<StackDeviceMemory>> tempMemory_;

    /// Pre-allocated device memory pool, per each device
    std::unordered_map<int, std::unique_ptr<PreallocMemoryPool>>
            preallocPools_;

    /// Our default stream that work is ordered on, one per each device
    std::unordered_map<int, cudaStream_t> defaultStreams_;

    /// This contains particular streams as set by the user for
    /// ordering, if any
    std::unordered_map<int, cudaStream_t> userDefaultStreams_;

    /// Other streams we can use, per each device
    std::unordered_map<int, std::vector<cudaStream_t>> alternateStreams_;

    /// Async copy stream to use for GPU <-> CPU pinned memory copies
    std::unordered_map<int, cudaStream_t> asyncCopyStreams_;

    /// cuBLAS handle for each device
    std::unordered_map<int, cublasHandle_t> blasHandles_;

#if defined USE_NVIDIA_CUVS
    /// raft handle for each device
    std::unordered_map<int, raft::device_resources> raftHandles_;

    /**
     * FIXME: Integrating these in a separate code path for now. Ultimately,
     * it would be nice if we use a simple memory resource abstraction
     * in Faiss so we could plug in whether to use RMM's memory resources
     * or the default.
     *
     * There's enough duplicated logic that it doesn't *seem* to make sense
     * to create a subclass only for the RMM memory resources.
     */

    // managed_memory_resource
    std::unique_ptr<rmm::mr::device_memory_resource> mmr_;

    // pinned_memory_resource
    std::unique_ptr<rmm::mr::host_memory_resource> pmr_;
#endif

    /// Pinned memory allocation for use with this GPU
    void* pinnedMemAlloc_;
    size_t pinnedMemAllocSize_;

    /// Another option is to use a specified amount of memory on all
    /// devices
    size_t tempMemSize_;

    /// Amount of device memory we should pre-allocate per device
    size_t deviceMemSize_;

    /// NOTE: Override for PreallocMemoryPool minimum chunk size.
    /// 0 = use kDefaultMinChunkSize (64 MiB). >0 = honor the override at pool
    /// creation time inside initializeForDevice(). Read once per device when
    /// constructing the pool. INV-HET-SC-1.
    size_t poolMinChunkSizeOverride_;

    /// Whether setDeviceMemoryReservation() was called (even with size=0).
    /// When true, pool infrastructure (IPC/SHM/poll) is created for elastic
    /// memory management, regardless of deviceMemSize_ value.
    bool poolEnabled_;

    /// Amount of pinned memory we should allocate
    size_t pinnedMemSize_;

    /// Whether or not we log every GPU memory allocation and deallocation
    bool allocLogging_;

    // NOTE: Pending callbacks for late-binding before pool init
    // Stored here so they can be applied when the pool is created in initializeForDevice()
    std::unordered_map<int, PoolEvictionCallback> pendingEvictionCallbacks_;
    std::unordered_map<int, PoolFetchCallback> pendingFetchCallbacks_;
    std::unordered_map<int, PoolChunkActivationCallback>
            pendingChunkActivationCallbacks_;
    std::unordered_map<int, PoolChunkActivationBatchCallback>
            pendingChunkActivationBatchCallbacks_;
    std::unordered_map<int, PoolChunkEvictionCallback>
            pendingChunkEvictionCallbacks_;
    std::unordered_map<int, PoolChunkEvictionBatchCallback>
            pendingChunkEvictionBatchCallbacks_;
    // NOTE: MUB T-3 — pending per-device expand upper bound
    // awaiting pool creation. Applied inside initializeForDevice().
    std::unordered_map<int, int64_t> pendingUpperBounds_;
};

/// Default implementation of GpuResources that allocates a cuBLAS
/// stream and 2 streams for use, as well as temporary memory.
/// Internally, the Faiss GPU code uses the instance managed by getResources,
/// but this is the user-facing object that is internally reference counted.
class StandardGpuResources : public GpuResourcesProvider {
   public:
    StandardGpuResources();
    ~StandardGpuResources() override;

    std::shared_ptr<GpuResources> getResources() override;

    /// Whether or not the given device supports native bfloat16 arithmetic
    bool supportsBFloat16(int device);

    /// Whether or not the current device supports native bfloat16 arithmetic
    bool supportsBFloat16CurrentDevice();

    /// Disable allocation of temporary memory; all temporary memory
    /// requests will call cudaMalloc / cudaFree at the point of use
    void noTempMemory();

    /// Specify that we wish to use a certain fixed size of memory on
    /// all devices as temporary memory. The ceiling is now proportional
    /// to total VRAM (5% capped at 1.5 GiB, floored at 128 MiB);
    /// requested values above the ceiling are capped. To avoid any
    /// temporary memory allocation, pass 0.
    void setTempMemory(size_t size);

    /// Specify an amount of device memory to pre-allocate per GPU.
    /// If > 0, device allocations must fit within this reservation.
    /// Temporary-memory overflow bypasses this pool and uses cudaMalloc.
    void setDeviceMemoryReservation(size_t size);

    /// NOTE: Override the PreallocMemoryPool minimum chunk size.
    /// See StandardGpuResourcesImpl::setPoolMinChunkSize for semantics (INV-HET-SC-1).
    /// Must be called before setDeviceMemoryReservation / pool init.
    void setPoolMinChunkSize(size_t bytes);

    /// Set amount of pinned memory to allocate, for async GPU <-> CPU
    /// transfers
    void setPinnedMemory(size_t size);

    /// Called to change the stream for work ordering. We do not own `stream`;
    /// i.e., it will not be destroyed when the GpuResources object gets cleaned
    /// up.
    /// We are guaranteed that all Faiss GPU work is ordered with respect to
    /// this stream upon exit from an index or other Faiss GPU call.
    void setDefaultStream(int device, cudaStream_t stream);

    /// Revert the default stream to the original stream managed by this
    /// resources object, in case someone called `setDefaultStream`.
    void revertDefaultStream(int device);

    /// Called to change the work ordering streams to the null stream
    /// for all devices
    void setDefaultNullStreamAllDevices();

    /// Export a description of memory used for Python
    std::map<int, std::map<std::string, std::pair<int, size_t>>> getMemoryInfo()
            const;
    /// Returns the current default stream
    cudaStream_t getDefaultStream(int device);

#if defined USE_NVIDIA_CUVS
    /// Returns the raft handle for the given device which can be used to
    /// make calls to other raft primitives.
    raft::device_resources& getRaftHandle(int device);
#endif

    /// Returns the current amount of temp memory available
    size_t getTempMemoryAvailable(int device) const;

    /// Synchronize our default stream with the CPU
    void syncDefaultStreamCurrentDevice();

    /// If enabled, will print every GPU memory allocation and deallocation to
    /// standard output
    void setLogMemoryAllocations(bool enable);

    /// Return prealloc pool stats for a single device
    PreallocPoolStats getPreallocPoolStatsForDevice(int device) const;

    /// NOTE: MUB T-3 — publish per-device expand upper bound.
    /// See GpuResources::setExpandUpperBound for semantics (INV-MUB-4).
    /// Thin proxy to the impl's setExpandUpperBound; safe to call before
    /// the pool for `device` is created (late-binding via pending map).
    void setExpandUpperBound(int device, int64_t bytes);

    /// NOTE: PIN T-2 — per-device pinned oversized byte count
    /// (AllocType::PinnedIVFOversized). Used by Python MUB Layer 2 and
    /// _print_initialization_stats. Returns 0 if pool/device uninitialized.
    size_t getPinnedOversizedBytes(int device) const;

    /// NOTE: PIN T-2 — TLS routing toggle; see Impl counterpart.
    static void setPinOversizedMode(bool enable);
    static bool pinOversizedModeActive();
    static void setForceTempOverflowMode(bool enable);
    static bool forceTempOverflowModeActive();

    /// IVF-list pool placement domain: 0=any, 1=backing extent,
    /// 2=chunks added by the latest expansion. Thread-local and scoped by
    /// GpuIndexIVFFlat batch migration helpers.
    static void setPoolAllocationDomain(int domain);
    static int poolAllocationDomain();

   private:
    std::shared_ptr<StandardGpuResourcesImpl> res_;
};

} // namespace gpu
} // namespace faiss
#pragma GCC visibility pop
