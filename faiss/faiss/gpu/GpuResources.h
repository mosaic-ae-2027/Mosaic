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

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <faiss/impl/FaissAssert.h>

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#if defined USE_NVIDIA_CUVS
#include <raft/core/device_resources.hpp>
#include <rmm/mr/device/device_memory_resource.hpp>
#endif

namespace faiss {
namespace gpu {

class GpuResources;

enum AllocType {
    /// Unknown allocation type or miscellaneous (not currently categorized)
    Other = 0,

    /// Primary data storage for GpuIndexFlat (the raw matrix of vectors and
    /// vector norms if needed)
    FlatData = 1,

    /// Primary data storage for GpuIndexIVF* (the storage for each individual
    /// IVF list)
    IVFLists = 2,

    /// Quantizer (PQ, SQ) dictionary information
    Quantizer = 3,

    /// For GpuIndexIVFPQ, "precomputed codes" for more efficient PQ lookup
    /// require the use of possibly large tables. These are marked separately
    /// from
    /// Quantizer as these can frequently be 100s - 1000s of MiB in size
    QuantizerPrecomputedCodes = 4,

    ///
    /// StandardGpuResources implementation specific types
    ///

    /// When using StandardGpuResources, temporary memory allocations
    /// (MemorySpace::Temporary) come out of a stack region of memory that is
    /// allocated up front for each gpu (e.g., 1.5 GiB upon initialization).
    /// This
    /// allocation by StandardGpuResources is marked with this AllocType.
    TemporaryMemoryBuffer = 10,

    /// When using StandardGpuResources, any MemorySpace::Temporary allocations
    /// that cannot be satisfied within the TemporaryMemoryBuffer region fall
    /// back
    /// to calling cudaMalloc which are sized to just the request at hand. These
    /// "overflow" temporary allocations are marked with this AllocType.
    TemporaryMemoryOverflow = 11,

    /// NOTE: Pinned IVF list storage for "oversized" lists whose
    /// GPU-interleaved size exceeds PreallocMemoryPool's chunk size. Routed
    /// via the same bypass-pool cudaMalloc path as TemporaryMemoryBuffer —
    /// they live in the device budget but outside the elastic pool, so
    /// expand / shrink / chunkAwareEvict never touch them. Accounted per
    /// device in StandardGpuResources::getPinnedOversizedBytes.
    PinnedIVFOversized = 12,
};

/// Convert an AllocType to string
std::string allocTypeToString(AllocType t);

/// Memory regions accessible to the GPU
enum MemorySpace {
    /// Temporary device memory (guaranteed to no longer be used upon exit of a
    /// top-level index call, and where the streams using it have completed GPU
    /// work). Typically backed by Device memory (cudaMalloc/cudaFree).
    Temporary = 0,

    /// Managed using cudaMalloc/cudaFree (typical GPU device memory)
    Device = 1,

    /// Managed using cudaMallocManaged/cudaFree (typical Unified CPU/GPU
    /// memory)
    Unified = 2,
};

/// Convert a MemorySpace to string
std::string memorySpaceToString(MemorySpace s);

/// Information on what/where an allocation is
struct AllocInfo {
    inline AllocInfo() {}

    inline AllocInfo(AllocType at, int dev, MemorySpace sp, cudaStream_t st)
            : type(at), device(dev), space(sp), stream(st) {}

    /// Returns a string representation of this info
    std::string toString() const;

    /// The internal category of the allocation
    AllocType type = AllocType::Other;

    /// The device on which the allocation is happening
    int device = 0;

    /// The memory space of the allocation
    MemorySpace space = MemorySpace::Device;

    /// The stream on which new work on the memory will be ordered (e.g., if a
    /// piece of memory cached and to be returned for this call was last used on
    /// stream 3 and a new memory request is for stream 4, the memory manager
    /// will synchronize stream 4 to wait for the completion of stream 3 via
    /// events or other stream synchronization.
    ///
    /// The memory manager guarantees that the returned memory is free to use
    /// without data races on this stream specified.
    cudaStream_t stream = nullptr;
};

/// Create an AllocInfo for the current device with MemorySpace::Device
AllocInfo makeDevAlloc(AllocType at, cudaStream_t st);

/// Create an AllocInfo for the current device with MemorySpace::Temporary
AllocInfo makeTempAlloc(AllocType at, cudaStream_t st);

/// Create an AllocInfo for the current device
AllocInfo makeSpaceAlloc(AllocType at, MemorySpace sp, cudaStream_t st);

/// Information on what/where an allocation is, along with how big it should be
struct AllocRequest : public AllocInfo {
    inline AllocRequest() {}

    inline AllocRequest(const AllocInfo& info, size_t sz)
            : AllocInfo(info), size(sz) {}

    inline AllocRequest(
            AllocType at,
            int dev,
            MemorySpace sp,
            cudaStream_t st,
            size_t sz)
            : AllocInfo(at, dev, sp, st), size(sz) {}

    /// Returns a string representation of this request
    std::string toString() const;

    /// The size in bytes of the allocation
    size_t size = 0;

#if defined USE_NVIDIA_CUVS
    rmm::mr::device_memory_resource* mr = nullptr;
#endif
};

/// Preallocated pool statistics per device
struct PreallocPoolStats {
    size_t totalBytes = 0;
    size_t freeBytes = 0;
    size_t slabCount = 0;
    size_t targetBytes = 0;
    bool shrinkPending = false;
    size_t chunkCount = 0;
    size_t reservedBytes = 0;
    /// Persistent non-IVF device allocations outside the elastic pool.
    size_t fixedDeviceBytes = 0;
    size_t chunkSizeBytes = 0;
};

/// Per-chunk information for BFD placement strategy and coordinated shrink
/// planning (T-D). baseAddr exposes the chunk's GPU start address so planners
/// can attribute IVF lists to their owning chunk via range lookup on
/// GpuIndexIVFFlat::getResidentListPtrs() (INV-6 atomic snapshot).
struct ChunkInfo {
    int chunkId = 0;          // Chunk identifier
    uintptr_t baseAddr = 0;   // GPU start address (uintptr_t for SWIG/Python portability)
    size_t totalBytes = 0;    // Total chunk size in bytes
    size_t freeBytes = 0;     // Total free bytes in chunk (sum of all free blocks)
    size_t maxContiguousFreeBytes = 0;  // Largest single contiguous free block
    bool freshExtent = false;  // Added by the most recent successful expansion
};

/// A RAII object that manages a temporary memory request
struct GpuMemoryReservation {
    GpuMemoryReservation();
    GpuMemoryReservation(
            GpuResources* r,
            int dev,
            cudaStream_t str,
            void* p,
            size_t sz);
    GpuMemoryReservation(GpuMemoryReservation&& m) noexcept;
    ~GpuMemoryReservation();

    GpuMemoryReservation& operator=(GpuMemoryReservation&& m);

    inline void* get() {
        return data;
    }

    void release();

    GpuResources* res;
    int device;
    cudaStream_t stream;
    void* data;
    size_t size;
};

/// Base class of GPU-side resource provider; hides provision of
/// cuBLAS handles, CUDA streams and all device memory allocation performed
class GpuResources {
   public:
    virtual ~GpuResources();

    /// Call to pre-allocate resources for a particular device. If this is
    /// not called, then resources will be allocated at the first time
    /// of demand
    virtual void initializeForDevice(int device) = 0;

    /// Does the given GPU support bfloat16?
    virtual bool supportsBFloat16(int device) = 0;

    /// Returns the cuBLAS handle that we use for the given device
    virtual cublasHandle_t getBlasHandle(int device) = 0;

    /// Returns the stream that we order all computation on for the
    /// given device
    virtual cudaStream_t getDefaultStream(int device) = 0;

#if defined USE_NVIDIA_CUVS
    /// Returns the raft handle for the given device which can be used to
    /// make calls to other raft primitives.
    virtual raft::device_resources& getRaftHandle(int device) = 0;
    raft::device_resources& getRaftHandleCurrentDevice();
#endif

    /// Overrides the default stream for a device to the user-supplied stream.
    /// The resources object does not own this stream (i.e., it will not destroy
    /// it).
    virtual void setDefaultStream(int device, cudaStream_t stream) = 0;

    /// Returns the set of alternative streams that we use for the given device
    virtual std::vector<cudaStream_t> getAlternateStreams(int device) = 0;

    /// Memory management
    /// Returns an allocation from the given memory space, ordered with respect
    /// to the given stream (i.e., the first user will be a kernel in this
    /// stream). All allocations are sized internally to be the next highest
    /// multiple of 16 bytes, and all allocations returned are guaranteed to be
    /// 16 byte aligned.
    virtual void* allocMemory(const AllocRequest& req) = 0;

    /// Returns a previous allocation
    virtual void deallocMemory(int device, void* in) = 0;

    /// For MemorySpace::Temporary, how much space is immediately available
    /// without cudaMalloc allocation?
    virtual size_t getTempMemoryAvailable(int device) const = 0;

    /// Returns the available CPU pinned memory buffer
    virtual std::pair<void*, size_t> getPinnedMemory() = 0;

    /// Returns the stream on which we perform async CPU <-> GPU copies
    virtual cudaStream_t getAsyncCopyStream(int device) = 0;

    /// Request a resize of the device memory reservation pool for a device
    /// Returns true if resize is accepted (may be pending for shrink)
    virtual bool requestDeviceMemoryReservationResize(
            int device,
            size_t newSize,
            bool allowShrink) = 0;

    /// Attach to a shared memory IPC command queue for pool resize
    virtual void setPreallocPoolIpc(
            const std::string& name,
            size_t capacity) = 0;

    /// Poll IPC queue and apply resize commands; returns processed count
    virtual size_t pollPreallocPoolIpc() = 0;

    /// Return prealloc pool stats for all devices
    virtual std::map<int, PreallocPoolStats> getPreallocPoolStats() const = 0;

    /// Return prealloc pool stats for a single device
    virtual PreallocPoolStats getPreallocPoolStatsForDevice(
            int device) const = 0;

    /// Return per-chunk information for a device (for BFD placement strategy)
    virtual std::vector<ChunkInfo> getChunkInfo(int device) const = 0;

    /// Mark the oldest physical chunk prefix totaling ``targetBytes`` as the
    /// backing extent. The remainder becomes the releasable fresh extent.
    /// Returns false when the current chunk geometry cannot represent the
    /// target exactly; callers must then fail before mutating the pool budget.
    virtual bool preparePoolBackingExtent(
            int device,
            size_t targetBytes) = 0;

    // NOTE: Pool eviction/fetch callback types for pool resize coupling.
    // PoolEvictionCallback: called by the memory pool before shrinking.
    //   - Input: bytesNeeded — minimum bytes the pool needs freed to complete the shrink.
    //   - Returns: bytes actually freed (by evicting IVF lists to CPU).
    // PoolFetchCallback: called by the memory pool after a successful expansion.
    //   - Input: bytesAvailable — newly available bytes from the expansion.
    //   - Returns: bytes consumed by fetching IVF lists back to GPU.
    using PoolEvictionCallback = std::function<size_t(size_t bytesNeeded)>;
    using PoolFetchCallback = std::function<size_t(size_t bytesAvailable)>;
    using PoolChunkActivationCallback =
            std::function<float(const void* chunkBase, size_t chunkSize)>;
    using PoolChunkActivationBatchCallback =
            std::function<std::vector<float>(const std::vector<ChunkInfo>& chunks)>;
    using PoolChunkEvictionCallback =
            std::function<size_t(const void* chunkBase, size_t chunkSize)>;
    using PoolChunkEvictionBatchCallback =
            std::function<size_t(const std::vector<ChunkInfo>& chunks)>;

    /// Register a callback to be invoked when the preallocated memory pool
    /// for `device` needs to shrink but lacks sufficient free space.
    /// The callback should evict IVF data from GPU to CPU to free the requested bytes.
    /// Only one callback is supported per device; re-registering replaces the old one.
    /// NOTE: virtual void registerPoolEvictionCallback(
            int device,
            PoolEvictionCallback cb) = 0;

    /// Unregister the eviction callback for the given device.
    /// NOTE: virtual void unregisterPoolEvictionCallback(int device) = 0;

    /// Register a callback to be invoked after the preallocated memory pool
    /// for `device` successfully expands. The callback may opportunistically
    /// fetch evicted IVF data back to GPU using the newly available bytes.
    /// NOTE: virtual void registerPoolFetchCallback(
            int device,
            PoolFetchCallback cb) = 0;

    /// Unregister the fetch callback for the given device.
    /// NOTE: virtual void unregisterPoolFetchCallback(int device) = 0;

    /// Register a chunk-level activation callback for chunk-aware eviction.
    /// The callback receives a chunk's base address and size, and returns a
    /// float score (higher = hotter, more activation). Used by pool shrink to
    /// select the coldest chunks for eviction.
    /// NOTE: virtual void registerChunkActivationCallback(
            int device,
            PoolChunkActivationCallback cb) = 0;

    /// Register a batch chunk activation callback. When present, pool shrink
    /// uses it instead of invoking the single-chunk callback once per chunk.
    /// The returned score vector must match the input order; NaN skips a chunk.
    virtual void registerChunkActivationBatchCallback(
            int device,
            PoolChunkActivationBatchCallback cb) = 0;

    /// Unregister chunk activation callbacks for the given device.
    virtual void unregisterChunkActivationCallback(int device) = 0;

    /// Register a chunk-level eviction callback. The callback evicts all
    /// GPU-resident IVF lists whose data pointers fall within
    /// [chunkBase, chunkBase + chunkSize) and returns the number of bytes freed.
    /// NOTE: virtual void registerChunkEvictionCallback(
            int device,
            PoolChunkEvictionCallback cb) = 0;

    /// Register a batch chunk eviction callback. When present, pool shrink
    /// uses it to evict a planned set of chunks with one callback invocation.
    /// The callback must evict every IVF list with a tracked allocation inside
    /// any input chunk and return logical bytes freed.
    virtual void registerChunkEvictionBatchCallback(
            int device,
            PoolChunkEvictionBatchCallback cb) = 0;

    /// Unregister the chunk eviction callback for the given device.
    virtual void unregisterChunkEvictionCallback(int device) = 0;

    /// NOTE: MUB T-3. Publish the per-device expand upper bound
    /// (Max-Useful-Budget). pollLoop reads this and clamps any expand target
    /// that would push the pool above it, writing ResizeStatus::Partial back
    /// to ShmControlBlock (T-5).
    ///
    /// Semantics (INV-MUB-4):
    ///   bytes == 0  — upper bound not published; clamp logic is inactive.
    ///   bytes  > 0  — clamp expand targets at this value (inclusive of
    ///                 reservedBytes_ / TemporaryMemoryBuffer, matching the
    ///                 MemInfo.total_size contract).
    ///
    /// Thread safety: implemented via std::atomic on the pool side with
    /// release/acquire ordering, paired with pollLoop's acquire fence.
    /// No pool-mutex acquisition required; safe to call from any thread.
    ///
    /// Late binding: may be called before the pool for `device` has been
    /// created (e.g. during engine __init__ before first allocation). The
    /// impl stores the value in a pending map and forwards it to the pool
    /// inside initializeForDevice().
    virtual void setExpandUpperBound(int device, int64_t bytes) = 0;

    ///
    /// Functions provided by default
    ///

    /// Does the current GPU support bfloat16?
    bool supportsBFloat16CurrentDevice();

    /// Calls getBlasHandle with the current device
    cublasHandle_t getBlasHandleCurrentDevice();

    /// Calls getDefaultStream with the current device
    cudaStream_t getDefaultStreamCurrentDevice();

    /// Calls getTempMemoryAvailable with the current device
    size_t getTempMemoryAvailableCurrentDevice() const;

    /// Returns a temporary memory allocation via a RAII object
    GpuMemoryReservation allocMemoryHandle(const AllocRequest& req);

    /// Synchronizes the CPU with respect to the default stream for the
    /// given device
    // equivalent to cudaDeviceSynchronize(getDefaultStream(device))
    void syncDefaultStream(int device);

    /// Calls syncDefaultStream for the current device
    void syncDefaultStreamCurrentDevice();

    /// Calls getAlternateStreams for the current device
    std::vector<cudaStream_t> getAlternateStreamsCurrentDevice();

    /// Calls getAsyncCopyStream for the current device
    cudaStream_t getAsyncCopyStreamCurrentDevice();

    /// Calls requestDeviceMemoryReservationResize for the current device
    bool requestDeviceMemoryReservationResizeCurrentDevice(
            size_t newSize,
            bool allowShrink);
};

/// Interface for a provider of a shared resources object. This is to avoid
/// interfacing std::shared_ptr to Python
class GpuResourcesProvider {
   public:
    virtual ~GpuResourcesProvider();

    /// Returns the shared resources object
    virtual std::shared_ptr<GpuResources> getResources() = 0;
};

/// A simple wrapper for a GpuResources object to make a GpuResourcesProvider
/// out of it again
class GpuResourcesProviderFromInstance : public GpuResourcesProvider {
   public:
    explicit GpuResourcesProviderFromInstance(std::shared_ptr<GpuResources> p);
    ~GpuResourcesProviderFromInstance() override;

    std::shared_ptr<GpuResources> getResources() override;

   private:
    std::shared_ptr<GpuResources> res_;
};

} // namespace gpu
} // namespace faiss
