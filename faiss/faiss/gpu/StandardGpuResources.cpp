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

#if defined USE_NVIDIA_CUVS
#include <raft/core/device_resources.hpp>
#include <rmm/mr/device/managed_memory_resource.hpp>
#include <rmm/mr/device/per_device_resource.hpp>
#include <rmm/mr/host/pinned_memory_resource.hpp>
#include <memory>
#endif

#include <faiss/gpu/MemoryPoolIPC.h>
#include <faiss/gpu/StandardGpuResources.h>
#include <faiss/gpu/utils/DeviceUtils.h>
#include <faiss/gpu/utils/StaticUtils.h>
#include <faiss/impl/FaissAssert.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <fcntl.h>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <queue>
#include <set>
#include <sstream>
#include <sys/mman.h>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

namespace faiss {
namespace gpu {

namespace {

// How many streams per device we allocate by default (for multi-streaming)
constexpr int kNumStreams = 2;

// Use 256 MiB of pinned memory for async CPU <-> GPU copies by default
constexpr size_t kDefaultPinnedMemoryAllocation = (size_t)256 * 1024 * 1024;

// NOTE: Proportional temp memory defaults instead of fixed tiers.
// Old logic: 512 MiB (<=4 GiB GPU), 1 GiB (<=8 GiB), 1.5 GiB (>8 GiB).
// New logic: min(kMinTempMem, max(kMaxTempMem, totalVRAM * kTempMemFraction)).
// This reduces Reserved Memory on small GPUs (10 GiB → 500 MiB vs 1.5 GiB)
// while keeping the 1.5 GiB cap for large GPUs. See docs/infuma_shrink_safety_AUDIT.md.
constexpr size_t kMinTempMem = (size_t)128 * 1024 * 1024;   // Floor: 128 MiB
constexpr double kTempMemFraction = 0.05;                   // 5% of total VRAM
constexpr size_t kMaxTempMem = (size_t)1536 * 1024 * 1024;  // Cap: 1.5 GiB (unchanged)

inline uint64_t scaleProfileWallNs_() {
    using clock = std::chrono::system_clock;
    auto now = clock::now().time_since_epoch();
    return static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(now).count());
}

inline uint64_t scaleProfileSteadyNs_() {
    using clock = std::chrono::steady_clock;
    auto now = clock::now().time_since_epoch();
    return static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(now).count());
}

inline uint64_t elapsedNs_(
        std::chrono::steady_clock::time_point start,
        std::chrono::steady_clock::time_point end) {
    return static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                    end - start).count());
}

inline double nsToMs_(uint64_t ns) {
    return static_cast<double>(ns) / 1000000.0;
}

const char* resizeStatusName_(ResizeStatus status) {
    switch (status) {
        case ResizeStatus::Pending:
            return "pending";
        case ResizeStatus::Success:
            return "success";
        case ResizeStatus::Failed:
            return "failed";
        case ResizeStatus::Partial:
            return "partial";
    }
    return "unknown";
}

const char* resizeCommandName_(ResizeCommand command) {
    switch (command) {
        case ResizeCommand::Nop:
            return "nop";
        case ResizeCommand::ExpandTo:
            return "expand_to";
        case ResizeCommand::ShrinkTo:
            return "shrink_to";
        case ResizeCommand::Query:
            return "query";
        case ResizeCommand::ExpandBy:
            return "expand_by";
    }
    return "unknown";
}

std::string jsonEscape_(const std::string& s) {
    std::ostringstream out;
    for (char ch : s) {
        switch (ch) {
            case '"':
                out << "\\\"";
                break;
            case '\\':
                out << "\\\\";
                break;
            case '\n':
                out << "\\n";
                break;
            case '\r':
                out << "\\r";
                break;
            case '\t':
                out << "\\t";
                break;
            default:
                out << ch;
                break;
        }
    }
    return out.str();
}

bool scaleProfileEnabled_() {
    static bool enabled = []() {
        const char* path = std::getenv("FAISS_SCALE_PROFILE_LOG");
        return path && path[0] != '\0';
    }();
    return enabled;
}

void writeScaleProfileEvent_(
        const char* source,
        const char* event,
        int device,
        const std::string& extraJson = std::string()) {
    if (!scaleProfileEnabled_()) {
        return;
    }
    const char* path = std::getenv("FAISS_SCALE_PROFILE_LOG");
    if (!path || path[0] == '\0') {
        return;
    }

    std::ostringstream line;
    line << "{\"ts_ns\":" << scaleProfileWallNs_()
         << ",\"steady_ns\":" << scaleProfileSteadyNs_()
         << ",\"source\":\"" << source << "\""
         << ",\"event\":\"" << event << "\""
         << ",\"device\":" << device;
    if (!extraJson.empty()) {
        line << "," << extraJson;
    }
    line << "}\n";

    static std::mutex logMutex;
    std::lock_guard<std::mutex> lk(logMutex);
    std::ofstream out(path, std::ios::out | std::ios::app);
    if (out) {
        out << line.str();
    }
}

std::string allocsToString(const std::unordered_map<void*, AllocRequest>& map) {
    // Produce a sorted list of all outstanding allocations by type
    std::unordered_map<AllocType, std::pair<int, size_t>> stats;

    for (auto& entry : map) {
        auto& a = entry.second;

        auto it = stats.find(a.type);
        if (it != stats.end()) {
            stats[a.type].first++;
            stats[a.type].second += a.size;
        } else {
            stats[a.type] = std::make_pair(1, a.size);
        }
    }

    std::stringstream ss;
    for (auto& entry : stats) {
        ss << "Alloc type " << allocTypeToString(entry.first) << ": "
           << entry.second.first << " allocations, " << entry.second.second
           << " bytes\n";
    }

    return ss.str();
}

// NOTE: PIN T-2 — thread-local routing toggle for pinned oversized
// IVF list allocation. When active, AllocType::IVFLists requests are rewritten
// to AllocType::PinnedIVFOversized and bypass the pool (direct cudaMalloc),
// mirroring the TemporaryMemoryBuffer routing. The toggle is scoped per-thread
// so concurrent normal search paths on other threads are unaffected.
// Set/cleared exclusively via GpuIndexIVFFlat::pinOversizedList (T-3), which
// wraps the tls assignment with try/finally semantics to guarantee restoration
// even on exception. Exposed through StandardGpuResources/Impl static helpers
// so SWIG / Python side can also query (useful for tests).
thread_local bool tls_pinOversizedMode_ = false;

// Resize callbacks run on pool maintenance threads and may call back into IVF
// code that allocates short-lived temporary DeviceTensors while online search
// is also using the per-device LIFO StackDeviceMemory. Route those callback
// temporaries through cudaMalloc/cudaFree to keep the stack ordering intact.
thread_local int tls_forceTempOverflowDepth_ = 0;

// IVF list migration can isolate persistent low-budget data from capacity
// added by the latest expansion. The mode is thread-local so searches and
// unrelated allocations retain the default best-fit policy.
thread_local int tls_poolAllocationDomain_ = 0;

struct ForceTempOverflowGuard_ {
    ForceTempOverflowGuard_() {
        ++tls_forceTempOverflowDepth_;
    }
    ~ForceTempOverflowGuard_() {
        --tls_forceTempOverflowDepth_;
    }
};

struct PendingPoolChunkAlloc_ {
    void* base = nullptr;
    size_t size = 0;
};

uint64_t freePendingPoolChunks_(
        int device,
        std::vector<PendingPoolChunkAlloc_>& chunks) {
    auto freeStart = std::chrono::steady_clock::now();
    DeviceScope scope(device);
    for (auto& chunk : chunks) {
        if (chunk.base) {
            auto err = cudaFree(chunk.base);
            if (err != cudaSuccess) {
                std::cerr << "Warning: failed to rollback pool chunk "
                          << chunk.base << " of size " << chunk.size
                          << " on device " << device << " (error "
                          << cudaGetErrorString(err) << ")\n";
                cudaGetLastError();
            }
            chunk.base = nullptr;
        }
    }
    auto freeEnd = std::chrono::steady_clock::now();
    return elapsedNs_(freeStart, freeEnd);
}

} // namespace

// Every advertised 64 MiB target must be an exact retained chunk prefix.
// Keep backing and fresh chunks on the same quantum; mixed 64/256 MiB
// geometry makes legal targets such as 128 MiB unreachable after expansion.
// Pool chunks only hold IVF data; TemporaryMemoryBuffer is allocated separately.
constexpr size_t kDefaultMinChunkSize = (size_t)64 * 1024 * 1024;
constexpr size_t kDefaultFreshChunkSize = kDefaultMinChunkSize;

// IPC polling interval in milliseconds
constexpr int kIPCPollIntervalMs = 10;

// Async expansion check interval in milliseconds
constexpr int kAsyncExpandCheckIntervalMs = 5;

/// Request for async expansion
struct AsyncExpandRequest {
    size_t targetSize;
    uint64_t requestId;
    std::chrono::steady_clock::time_point timestamp;
    bool publishCtrl;
};

/// Status of async expansion
enum class AsyncExpandStatus {
    Idle,        // No expansion in progress
    Pending,     // Expansion requested, waiting to start
    InProgress,  // Expansion is currently being processed
    Completed,   // Expansion completed successfully
    Failed       // Expansion failed
};

/// A single memory chunk within the preallocated pool.
struct MemoryChunk {
    void* base;      // Base address of this chunk
    size_t size;     // Total size of this chunk
    size_t usedBytes; // Currently allocated bytes within this chunk
    int chunkId;     // Unique identifier
    std::map<char*, size_t> freeBlocks; // Free blocks within this chunk

    MemoryChunk() : base(nullptr), size(0), usedBytes(0), chunkId(-1) {}

    bool isFullyFree() const {
        return usedBytes == 0;
    }

    bool owns(const void* p) const {
        if (!base || !p) {
            return false;
        }
        const char* basePtr = static_cast<const char*>(base);
        const char* ptr = static_cast<const char*>(p);
        return ptr >= basePtr && ptr < (basePtr + size);
    }
};

/// Shrink strategy selection for chunk-aware eviction.
enum class ShrinkStrategy {
    /// Legacy: only evict lists within existing chunks, without clearing
    /// entire chunks. May leave pool unable to shrink.
    kLegacy,
    /// Chunk-Evacuation: select and evict entire coldest chunks, then
    /// shrinkLocked() can free those fully-empty chunks.
    kChunkEvacuation,
    /// Hot-Cold Swap: evict cold chunks, shrink, then swap cold/hot IVF lists
    /// within remaining chunks to maximize GPU working-set quality.
    kHotColdSwap,
};

// NOTE: PreallocMemoryPool is a class that manages a pool of memory
// with support for online elastic scaling via shared memory IPC.
// Supports async expansion that runs in background without blocking user requests.
class PreallocMemoryPool {
   public:
    using PoolEvictionCallback = GpuResources::PoolEvictionCallback;
    using PoolFetchCallback = GpuResources::PoolFetchCallback;
    using PoolChunkActivationCallback =
            GpuResources::PoolChunkActivationCallback;
    using PoolChunkActivationBatchCallback =
            GpuResources::PoolChunkActivationBatchCallback;
    using PoolChunkEvictionCallback =
            GpuResources::PoolChunkEvictionCallback;
    using PoolChunkEvictionBatchCallback =
            GpuResources::PoolChunkEvictionBatchCallback;

    PreallocMemoryPool(int device,
                       size_t initialSize,
                       bool enableIPC = true,
                       size_t reservedBytes = 0,
                       size_t minChunkSize = 0)
            : device_(device),
              totalSize_(0),
              minChunkSize_(minChunkSize > 0 ? minChunkSize
                                             : kDefaultMinChunkSize),
              expansionChunkSize_(minChunkSize > 0 ? minChunkSize
                                                   : kDefaultFreshChunkSize),
              reservedBytes_(reservedBytes),
              nextChunkId_(0),
              latestExpansionFirstChunkId_(0),
              shmFd_(-1),
              shmPtr_(nullptr),
              stopPolling_(false),
              nextAsyncRequestId_(0),
              asyncExpandStatus_(AsyncExpandStatus::Idle),
              stopAsyncExpand_(false),
              memInfoShmFd_(-1),
              memInfoShmPtr_(nullptr),
              lastObservedBudget_(0),
              shrinkStrategy_(ShrinkStrategy::kChunkEvacuation) {
        // Allocate initial pool as multiple chunks of minChunkSize_ each,
        // so that shrinkLocked can release fully-free chunks individually.
        if (initialSize > 0) {
            size_t alignedSize = utils::roundUp(initialSize, (size_t)256);
            size_t chunkSize = minChunkSize_;  // 64 MiB (or override)
            size_t remaining = alignedSize;
            DeviceScope scope(device_);

            while (remaining > 0) {
                size_t allocSize = std::min(chunkSize, remaining);
                void* base = nullptr;
                auto err = cudaMalloc(&base, allocSize);
                FAISS_ASSERT_FMT(
                        err == cudaSuccess,
                        "Failed to pre-allocate device memory pool "
                        "(chunk %d, size %zu) on device %d (error %d %s)",
                        nextChunkId_,
                        allocSize,
                        device_,
                        (int)err,
                        cudaGetErrorString(err));

                auto chunk = std::make_unique<MemoryChunk>();
                chunk->base = base;
                chunk->size = allocSize;
                chunk->usedBytes = 0;
                chunk->chunkId = nextChunkId_++;
                chunk->freeBlocks.emplace(
                        static_cast<char*>(base), allocSize);

                chunks_.push_back(std::move(chunk));
                totalSize_ += allocSize;
                remaining -= allocSize;
            }
        }

        // All startup chunks form the initial backing extent. The first
        // successful expansion advances this boundary to its first new chunk.
        latestExpansionFirstChunkId_ = nextChunkId_;

        // Initialize shared memory IPC if enabled
        if (enableIPC) {
            initSharedMemory();
            initMemInfoShm();
            startPollingThread();
        }

        // Start async expansion thread
        startAsyncExpandThread();
    }

    ~PreallocMemoryPool() {
        // Stop async expansion thread first
        stopAsyncExpandThread();

        // Stop the polling thread
        stopPollingThread();

        // Clean up shared memory
        cleanupSharedMemory();
        cleanupMemInfoShm();

        // Free all chunks
        DeviceScope scope(device_);
        for (auto& chunk : chunks_) {
            if (chunk && chunk->base) {
                auto err = cudaFree(chunk->base);
                if (err != cudaSuccess) {
                    std::cerr << "Warning: Failed to free chunk " << chunk->chunkId
                              << " on device " << device_ << " (error "
                              << cudaGetErrorString(err) << ")\n";
                }
            }
        }
        chunks_.clear();
        totalSize_ = 0;
    }

    /// Check if pointer belongs to any chunk in the pool
    bool owns(const void* p) const {
        std::lock_guard<std::mutex> lock(mutex_);
        return ownsLocked(p);
    }

    /// Get total available (free) memory across all chunks
    size_t getSizeAvailable() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return getSizeAvailableLocked();
    }

    /// Get total pool size
    size_t getTotalSize() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return totalSize_;
    }

    bool isShrinkBarrierActive() const {
        return shrinkBarrierActive_.load(std::memory_order_acquire);
    }

    bool waitForShrinkBarrierClear(
            uint64_t* epoch = nullptr,
            int64_t* targetBytes = nullptr,
            uint64_t* waitNs = nullptr) {
        if (!shrinkBarrierActive_.load(std::memory_order_acquire)) {
            return false;
        }

        uint64_t observedEpoch =
                shrinkBarrierEpoch_.load(std::memory_order_acquire);
        int64_t observedTarget =
                shrinkBarrierTargetBytes_.load(std::memory_order_acquire);
        auto waitStart = std::chrono::steady_clock::now();
        std::unique_lock<std::mutex> lk(shrinkBarrierMutex_);
        shrinkBarrierCv_.wait(lk, [this]() {
            return !shrinkBarrierActive_.load(std::memory_order_acquire);
        });
        auto waitEnd = std::chrono::steady_clock::now();

        if (epoch) {
            *epoch = observedEpoch;
        }
        if (targetBytes) {
            *targetBytes = observedTarget;
        }
        if (waitNs) {
            *waitNs = elapsedNs_(waitStart, waitEnd);
        }
        return true;
    }

    /// NOTE: PIN T-2 — pinned oversized list byte count
    /// accessors. Invoked by allocMemory (add) / deallocMemory (sub) from
    /// the outer StandardGpuResourcesImpl; read by pollLoop and getMemInfo
    /// for the `total_size` SHM contract.
    size_t getPinnedOversizedBytes() const {
        return pinnedOversizedBytes_.load(std::memory_order_acquire);
    }

    void addPinnedOversizedBytes(size_t n) {
        pinnedOversizedBytes_.fetch_add(n, std::memory_order_acq_rel);
        syncMemInfoFixedSizeAfterExternalChange_();
    }

    void subPinnedOversizedBytes(size_t n) {
        size_t previous = pinnedOversizedBytes_.fetch_sub(
                n, std::memory_order_acq_rel);
        FAISS_ASSERT_FMT(
                previous >= n,
                "pinned oversized accounting underflow: have %zu, remove %zu",
                previous,
                n);
        syncMemInfoFixedSizeAfterExternalChange_();
    }

    // Persistent non-IVF device allocations must not consume elastic IVF pool
    // chunks. Track them as fixed overhead while serving them via cudaMalloc.
    void addFixedDeviceBytes(size_t n) {
        fixedDeviceBytes_.fetch_add(n, std::memory_order_acq_rel);
        syncMemInfoFixedSizeAfterExternalChange_();
    }

    void subFixedDeviceBytes(size_t n) {
        size_t previous =
                fixedDeviceBytes_.fetch_sub(n, std::memory_order_acq_rel);
        FAISS_ASSERT_FMT(
                previous >= n,
                "fixed device accounting underflow: have %zu, remove %zu",
                previous,
                n);
        syncMemInfoFixedSizeAfterExternalChange_();
    }

    // Reconcile FAISS-owned fixed overhead without changing the elastic pool
    // budget. The SHM may not exist yet during index construction; atomics keep
    // the authoritative counts until initMemInfoShm publishes them.
    void syncMemInfoFixedSizeAfterExternalChange_() {
        if (!memInfoShmPtr_) return;
        auto* mi = static_cast<MemInfoBlock*>(memInfoShmPtr_);
        size_t pinnedBytes = pinnedOversizedBytes_.load(std::memory_order_acquire);
        size_t fixedDeviceBytes =
                fixedDeviceBytes_.load(std::memory_order_acquire);
        mi->fixed_size = static_cast<int64_t>(
                reservedBytes_ + pinnedBytes + fixedDeviceBytes);
        mi->pinned_size = static_cast<int64_t>(pinnedBytes);
        updateMemInfoDerivedFields_(mi);
        std::atomic_thread_fence(std::memory_order_release);
    }

    void updateMemInfoDerivedFields_(MemInfoBlock* mi) {
        // Budget unification: total_size IS elastic budget (no subtraction needed).
        // utilization_hint = (used + fixed) / (total + fixed) * 10000
        size_t pinnedBytes = pinnedOversizedBytes_.load(std::memory_order_acquire);
        size_t fixedDeviceBytes =
                fixedDeviceBytes_.load(std::memory_order_acquire);
        mi->fixed_size = static_cast<int64_t>(
                reservedBytes_ + pinnedBytes + fixedDeviceBytes);
        mi->pinned_size = static_cast<int64_t>(pinnedBytes);
        int64_t total_plus_fixed = mi->total_size + mi->fixed_size;
        int64_t used_plus_fixed = mi->used_size + mi->fixed_size;
        mi->utilization_hint = (total_plus_fixed > 0)
                ? (used_plus_fixed * 10000) / total_plus_fixed
                : 0;
    }

    size_t getNumChunks() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return chunks_.size();
    }

    size_t getReservedBytes() const {
        return reservedBytes_;
    }

    size_t getFixedDeviceBytes() const {
        return fixedDeviceBytes_.load(std::memory_order_acquire);
    }

    size_t getChunkSizeBytes() const {
        return minChunkSize_;
    }

    /// Get per-chunk information for BFD placement strategy
    std::vector<ChunkInfo> getChunkInfo() const {
        std::lock_guard<std::mutex> lock(mutex_);
        std::vector<ChunkInfo> info;
        for (const auto& chunk : chunks_) {
            ChunkInfo ci;
            ci.chunkId = chunk->chunkId;
            ci.baseAddr = reinterpret_cast<uintptr_t>(chunk->base);
            ci.totalBytes = chunk->size;
            ci.freeBytes = chunk->size - chunk->usedBytes;
            ci.freshExtent =
                    chunk->chunkId >= latestExpansionFirstChunkId_;
            // NOTE: Find the largest contiguous free block.
            // allocateLocked() uses best-fit within freeBlocks, so a list
            // can only be placed in a chunk if it fits in some freeBlock.
            ci.maxContiguousFreeBytes = 0;
            for (const auto& fb : chunk->freeBlocks) {
                if (fb.second > ci.maxContiguousFreeBytes) {
                    ci.maxContiguousFreeBytes = fb.second;
                }
            }
            info.push_back(ci);
        }
        return info;
    }

    bool prepareBackingExtent(size_t targetBytes) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (targetBytes > totalSize_) {
            return false;
        }

        std::vector<const MemoryChunk*> ordered;
        ordered.reserve(chunks_.size());
        for (const auto& chunk : chunks_) {
            ordered.push_back(chunk.get());
        }
        std::sort(
                ordered.begin(),
                ordered.end(),
                [](const MemoryChunk* a, const MemoryChunk* b) {
                    return a->chunkId < b->chunkId;
                });

        size_t prefixBytes = 0;
        size_t prefixChunks = 0;
        while (prefixChunks < ordered.size() && prefixBytes < targetBytes) {
            const size_t chunkBytes = ordered[prefixChunks]->size;
            if (chunkBytes > targetBytes - prefixBytes) {
                return false;
            }
            prefixBytes += chunkBytes;
            ++prefixChunks;
        }
        if (prefixBytes != targetBytes) {
            return false;
        }

        latestExpansionFirstChunkId_ = prefixChunks < ordered.size()
                ? ordered[prefixChunks]->chunkId
                : nextChunkId_;
        return true;
    }

    /// Allocate memory from the pool. domain=0 uses global best-fit,
    /// domain=1 prefers the retained backing extent, and domain=2 prefers
    /// chunks introduced by the latest expansion; either scoped mode falls
    /// back to global best-fit to preserve allocation correctness.
    void* allocate(size_t size, int domain = 0) {
        std::lock_guard<std::mutex> lock(mutex_);
        void* p = allocateLocked(size, domain);
        if (p) {
            updateMemInfoUsage();
        }
        return p;
    }

    /// Deallocate memory back to the pool
    void deallocate(void* p, size_t size) {
        std::lock_guard<std::mutex> lock(mutex_);
        deallocateLocked(p, size);
        updateMemInfoUsage();
    }

    /// Expand the pool to at least targetSize bytes
    ResizeResult expand(size_t targetSize) {
        std::lock_guard<std::mutex> lock(mutex_);
        return expandLocked(targetSize);
    }

    /// Shrink the pool to at most targetSize bytes.
    /// Uses chunk-aware eviction (chunkActivationCb_ + chunkEvictionCb_) to
    /// clear entire coldest chunks, enabling shrinkLocked to free them.
    /// Falls back to legacy evictionCb_ if chunk callbacks are not set.
    ResizeResult shrink(size_t targetSize) {
        auto shrinkStart = std::chrono::steady_clock::now();
        fprintf(stderr,
            "[FAISS shrink] called: targetSize=%zu (%.2f GB), "
            "strategy=%d (0=legacy, 1=chunkEvac, 2=hotColdSwap)\n",
            targetSize, targetSize / (1024.0*1024*1024),
            static_cast<int>(shrinkStrategy_));

        size_t curTotal, curFree, fullyFreeBytes;
        auto preStart = std::chrono::steady_clock::now();
        {
            std::lock_guard<std::mutex> poolLk(mutex_);
            curTotal = totalSize_;
            curFree = getSizeAvailableLocked();
            fullyFreeBytes = 0;
            for (const auto& chunk : chunks_) {
                if (chunk->isFullyFree()) {
                    fullyFreeBytes += chunk->size;
                }
            }
        }
        auto preEnd = std::chrono::steady_clock::now();
        size_t curUsed = curTotal - curFree;
        fprintf(stderr,
            "[FAISS shrink] pre-evict state: total=%zu, free=%zu, used=%zu, "
            "fullyFreeChunkBytes=%zu\n",
            curTotal, curFree, curUsed, fullyFreeBytes);

        struct ShrinkBarrierScope {
            PreallocMemoryPool* pool = nullptr;
            uint64_t epoch = 0;
            size_t target = 0;
            std::chrono::steady_clock::time_point start;
            bool active = false;

            ~ShrinkBarrierScope() {
                if (!active || !pool) {
                    return;
                }
                ResizeResult interrupted{
                        ResizeStatus::Failed,
                        pool->getTotalSize(),
                        pool->getSizeAvailable(),
                        "shrink interrupted before barrier exit"};
                auto now = std::chrono::steady_clock::now();
                pool->endShrinkBarrier_(
                        epoch,
                        target,
                        interrupted,
                        static_cast<uint64_t>(
                                std::chrono::duration_cast<
                                        std::chrono::nanoseconds>(
                                        now - start)
                                        .count()));
            }

            void begin(
                    PreallocMemoryPool* p,
                    uint64_t e,
                    size_t t,
                    std::chrono::steady_clock::time_point s) {
                pool = p;
                epoch = e;
                target = t;
                start = s;
                active = true;
            }

            void finish(
                    const ResizeResult& result,
                    std::chrono::steady_clock::time_point end) {
                if (!active || !pool) {
                    return;
                }
                pool->endShrinkBarrier_(
                        epoch,
                        target,
                        result,
                        static_cast<uint64_t>(
                                std::chrono::duration_cast<
                                        std::chrono::nanoseconds>(
                                        end - start)
                                        .count()));
                active = false;
            }
        };

        ShrinkBarrierScope barrier;
        if (targetSize < curTotal) {
            uint64_t epoch = beginShrinkBarrier_(targetSize, curTotal);
            barrier.begin(
                    this,
                    epoch,
                    targetSize,
                    std::chrono::steady_clock::now());
        }

        size_t evictNeeded = 0;
        size_t evictFreed = 0;
        uint64_t chunkEvictNs = 0;
        if (targetSize < curTotal) {
            // shrinkLocked needs (curTotal - targetSize) bytes of fully-free
            // chunks. If we don't have enough, evict from partially-used
            // chunks to consolidate free space into whole chunks.
            size_t toShrink = curTotal - targetSize;
            evictNeeded = (toShrink > fullyFreeBytes)
                    ? (toShrink - fullyFreeBytes)
                    : 0;
            if (evictNeeded > 0) {
                fprintf(stderr,
                    "[FAISS shrink] need to evict %zu bytes to consolidate "
                    "%zu fully-free chunk bytes (need %zu)\n",
                    evictNeeded, fullyFreeBytes, toShrink);
                auto evictStart = std::chrono::steady_clock::now();
                evictFreed = chunkAwareEvict_(toShrink, fullyFreeBytes);
                auto evictEnd = std::chrono::steady_clock::now();
                chunkEvictNs = elapsedNs_(evictStart, evictEnd);
                fprintf(stderr, "[FAISS shrink] chunk-aware eviction returned\n");
            }
        }

        auto lockWaitStart = std::chrono::steady_clock::now();
        std::unique_lock<std::mutex> lock(mutex_);
        auto lockAcquired = std::chrono::steady_clock::now();
        fprintf(stderr,
            "[FAISS shrink] acquired mutex, calling shrinkLocked. "
            "totalSize_=%zu, available=%zu\n",
            totalSize_, getSizeAvailableLocked());
        auto lockedStart = std::chrono::steady_clock::now();
        ResizeResult result = shrinkLocked(targetSize);
        auto lockedEnd = std::chrono::steady_clock::now();
        auto shrinkEnd = lockedEnd;
        lock.unlock();

        barrier.finish(result, shrinkEnd);

        std::ostringstream fields;
        fields << "\"target_bytes\":" << targetSize
               << ",\"before_total_bytes\":" << curTotal
               << ",\"before_used_bytes\":" << curUsed
               << ",\"before_free_bytes\":" << curFree
               << ",\"fully_free_chunk_bytes\":" << fullyFreeBytes
               << ",\"target_fully_free_bytes\":"
               << ((targetSize < curTotal) ? (curTotal - targetSize) : 0)
               << ",\"evict_needed_bytes\":" << evictNeeded
               << ",\"evict_freed_bytes\":" << evictFreed
               << ",\"actual_size_bytes\":" << result.actualSize
               << ",\"available_bytes\":" << result.availableSize
               << ",\"status\":\"" << resizeStatusName_(result.status) << "\""
               << ",\"pre_snapshot_ms\":"
               << nsToMs_(elapsedNs_(preStart, preEnd))
               << ",\"chunk_evict_ms\":" << nsToMs_(chunkEvictNs)
               << ",\"lock_wait_ms\":"
               << nsToMs_(elapsedNs_(lockWaitStart, lockAcquired))
               << ",\"shrink_locked_ms\":"
               << nsToMs_(elapsedNs_(lockedStart, lockedEnd))
               << ",\"total_ms\":"
               << nsToMs_(elapsedNs_(shrinkStart, shrinkEnd));
        if (!result.errorMsg.empty()) {
            fields << ",\"error\":\"" << jsonEscape_(result.errorMsg) << "\"";
        }
        writeScaleProfileEvent_(
                "cpp_pool", "pool_shrink", device_, fields.str());
        return result;
    }

    /// Query current pool state
    ResizeResult query() {
        std::lock_guard<std::mutex> lock(mutex_);
        return {ResizeStatus::Success, totalSize_, getSizeAvailableLocked(), ""};
    }

    /// Submit an async expansion request (non-blocking)
    /// Returns a request ID that can be used to query the status
    uint64_t expandAsync(size_t targetSize, bool publishCtrl = true) {
        std::lock_guard<std::mutex> lock(asyncMutex_);
        
        uint64_t requestId = nextAsyncRequestId_++;
        AsyncExpandRequest req;
        req.targetSize = targetSize;
        req.requestId = requestId;
        req.timestamp = std::chrono::steady_clock::now();
        req.publishCtrl = publishCtrl;
        
        asyncExpandQueue_.push(req);
        asyncExpandStatus_.store(AsyncExpandStatus::Pending, std::memory_order_release);
        asyncExpandCv_.notify_one();
        
        return requestId;
    }

    /// Query the status of async expansion
    AsyncExpandStatus getAsyncExpandStatus() const {
        return asyncExpandStatus_.load(std::memory_order_acquire);
    }

    /// Get the last async expansion result (thread-safe)
    ResizeResult getLastAsyncExpandResult() const {
        std::lock_guard<std::mutex> lock(asyncMutex_);
        return lastAsyncExpandResult_;
    }

    /// Check if there's a pending async expansion
    bool hasAsyncExpandPending() const {
        std::lock_guard<std::mutex> lock(asyncMutex_);
        return !asyncExpandQueue_.empty() ||
                asyncExpandStatus_.load(std::memory_order_acquire) ==
                        AsyncExpandStatus::Pending ||
                asyncExpandStatus_.load(std::memory_order_acquire) ==
                        AsyncExpandStatus::InProgress;
    }

    // NOTE: Set/clear eviction callback (invoked before shrink, outside pool mutex)
    void setEvictionCallback(PoolEvictionCallback cb) {
        std::lock_guard<std::mutex> lk(callbackMutex_);
        evictionCb_ = std::move(cb);
    }
    void clearEvictionCallback() {
        std::lock_guard<std::mutex> lk(callbackMutex_);
        evictionCb_ = nullptr;
    }

    // NOTE: Set/clear fetch callback (invoked after expand, outside pool mutex)
    void setFetchCallback(PoolFetchCallback cb) {
        std::lock_guard<std::mutex> lk(callbackMutex_);
        fetchCb_ = std::move(cb);
    }
    void clearFetchCallback() {
        std::lock_guard<std::mutex> lk(callbackMutex_);
        fetchCb_ = nullptr;
    }

    // NOTE: Set/clear chunk-level activation/eviction callbacks
    void setChunkActivationCallback(PoolChunkActivationCallback cb) {
        std::lock_guard<std::mutex> lk(callbackMutex_);
        chunkActivationCb_ = std::move(cb);
    }
    void setChunkActivationBatchCallback(PoolChunkActivationBatchCallback cb) {
        std::lock_guard<std::mutex> lk(callbackMutex_);
        chunkActivationBatchCb_ = std::move(cb);
    }
    void clearChunkActivationCallback() {
        std::lock_guard<std::mutex> lk(callbackMutex_);
        chunkActivationCb_ = nullptr;
        chunkActivationBatchCb_ = nullptr;
    }
    void setChunkEvictionCallback(PoolChunkEvictionCallback cb) {
        std::lock_guard<std::mutex> lk(callbackMutex_);
        chunkEvictionCb_ = std::move(cb);
    }
    void setChunkEvictionBatchCallback(PoolChunkEvictionBatchCallback cb) {
        std::lock_guard<std::mutex> lk(callbackMutex_);
        chunkEvictionBatchCb_ = std::move(cb);
    }
    void clearChunkEvictionCallback() {
        std::lock_guard<std::mutex> lk(callbackMutex_);
        chunkEvictionCb_ = nullptr;
        chunkEvictionBatchCb_ = nullptr;
    }
    void setShrinkStrategy(ShrinkStrategy s) { shrinkStrategy_ = s; }

    // NOTE: MUB T-3 — setter/getter for the expand upper bound.
    // No callbackMutex_ here: upperBound_ is std::atomic, and single-writer
    // (Python publish path) / multi-reader (pollLoop) access is the only
    // use case. 0 means "unset" (INV-MUB-4).
    //
    // MUB T-4: also mirror the value to MemInfo SHM offset 24 so InfUMA
    // reads it via mmap without waiting for the next updateMemInfoUsage().
    // No pool mutex needed — mi->upper_bound_size is int64_t, store is
    // atomic on x86-64, and the release fence publishes the write to
    // Infuma's acquire-side read.
    void setExpandUpperBound(int64_t bytes) {
        upperBound_.store(bytes, std::memory_order_release);
        if (memInfoShmPtr_) {
            auto* mi = static_cast<MemInfoBlock*>(memInfoShmPtr_);
            mi->upper_bound_size = bytes;
            mi->domain_max_size = bytes;
            std::atomic_thread_fence(std::memory_order_release);
        }
    }
    int64_t getExpandUpperBound() const {
        return upperBound_.load(std::memory_order_acquire);
    }

   private:
    uint64_t beginShrinkBarrier_(size_t targetSize, size_t currentTotal) {
        uint64_t epoch =
                shrinkBarrierEpoch_.fetch_add(1, std::memory_order_acq_rel) + 1;
        {
            std::lock_guard<std::mutex> lk(shrinkBarrierMutex_);
            shrinkBarrierTargetBytes_.store(
                    static_cast<int64_t>(targetSize),
                    std::memory_order_release);
            shrinkBarrierActive_.store(true, std::memory_order_release);
        }
        shrinkBarrierCv_.notify_all();

        std::ostringstream fields;
        fields << "\"op\":\"shrink\""
               << ",\"epoch\":" << epoch
               << ",\"target_bytes\":" << targetSize
               << ",\"current_total_bytes\":" << currentTotal;
        writeScaleProfileEvent_(
                "cpp_pool", "resize_barrier_enter", device_, fields.str());
        return epoch;
    }

    void endShrinkBarrier_(
            uint64_t epoch,
            size_t targetSize,
            const ResizeResult& result,
            uint64_t activeNs) {
        {
            std::lock_guard<std::mutex> lk(shrinkBarrierMutex_);
            shrinkBarrierActive_.store(false, std::memory_order_release);
            shrinkBarrierTargetBytes_.store(-1, std::memory_order_release);
        }
        shrinkBarrierCv_.notify_all();

        std::ostringstream fields;
        fields << "\"op\":\"shrink\""
               << ",\"epoch\":" << epoch
               << ",\"target_bytes\":" << targetSize
               << ",\"actual_size_bytes\":" << result.actualSize
               << ",\"available_bytes\":" << result.availableSize
               << ",\"status\":\"" << resizeStatusName_(result.status) << "\""
               << ",\"active_ms\":" << nsToMs_(activeNs);
        if (!result.errorMsg.empty()) {
            fields << ",\"error\":\"" << jsonEscape_(result.errorMsg) << "\"";
        }
        writeScaleProfileEvent_(
                "cpp_pool", "resize_barrier_exit", device_, fields.str());
    }

    std::unique_ptr<MemoryChunk> makeFreeChunk_(void* base, size_t size) {
        auto chunk = std::make_unique<MemoryChunk>();
        chunk->base = base;
        chunk->size = size;
        chunk->usedBytes = 0;
        chunk->chunkId = nextChunkId_++;
        chunk->freeBlocks.emplace(static_cast<char*>(base), size);
        return chunk;
    }

    bool ownsLocked(const void* p) const {
        for (const auto& chunk : chunks_) {
            if (chunk && chunk->owns(p)) {
                return true;
            }
        }
        return false;
    }

    size_t getSizeAvailableLocked() const {
        size_t total = 0;
        for (const auto& chunk : chunks_) {
            for (const auto& entry : chunk->freeBlocks) {
                total += entry.second;
            }
        }
        return total;
    }

    void* allocateLocked(size_t size, int domain) {
        if (size == 0 || totalSize_ == 0) {
            return nullptr;
        }

        FAISS_ASSERT(domain >= 0 && domain <= 2);
        size = utils::roundUp(size, (size_t)256);

        // Keep the low-budget resident set in the retained backing extent and
        // expansion-only data in newly added chunks. Best-fit is still used
        // inside each domain. If a scoped domain cannot satisfy an allocation,
        // fall back to the full pool so placement never changes correctness.
        MemoryChunk* bestChunk = nullptr;
        std::map<char*, size_t>::iterator bestIt;
        size_t bestBlockSize = std::numeric_limits<size_t>::max();

        auto scanDomain = [&](int requestedDomain) {
            for (auto& chunk : chunks_) {
                const bool inBacking =
                        chunk->chunkId < latestExpansionFirstChunkId_;
                if ((requestedDomain == 1 && !inBacking) ||
                    (requestedDomain == 2 && inBacking)) {
                    continue;
                }
                for (auto it = chunk->freeBlocks.begin();
                     it != chunk->freeBlocks.end();
                     ++it) {
                    if (it->second >= size && it->second < bestBlockSize) {
                        bestChunk = chunk.get();
                        bestIt = it;
                        bestBlockSize = it->second;
                    }
                }
            }
        };

        scanDomain(domain);
        if (!bestChunk && domain != 0) {
            scanDomain(0);
        }
        if (!bestChunk) {
            return nullptr; // OOM within pool
        }

        char* ptr = bestIt->first;
        size_t remaining = bestIt->second - size;
        bestChunk->freeBlocks.erase(bestIt);
        if (remaining > 0) {
            bestChunk->freeBlocks.emplace(ptr + size, remaining);
        }
        bestChunk->usedBytes += size;
        return ptr;
    }

    void deallocateLocked(void* p, size_t size) {
        if (!p || totalSize_ == 0) {
            return;
        }

        char* ptr = static_cast<char*>(p);
        size = utils::roundUp(size, (size_t)256);

        // Find the owning chunk
        MemoryChunk* ownerChunk = nullptr;
        for (auto& chunk : chunks_) {
            if (chunk->owns(ptr)) {
                ownerChunk = chunk.get();
                break;
            }
        }

        FAISS_ASSERT_FMT(
                ownerChunk != nullptr,
                "Pointer %p does not belong to any chunk on device %d",
                p,
                device_);

        char* chunkBase = static_cast<char*>(ownerChunk->base);
        FAISS_ASSERT_FMT(
                ptr + size <= chunkBase + ownerChunk->size,
                "Invalid deallocation: pointer %p with size %zu exceeds chunk bounds",
                p,
                size);

        auto& freeBlocks = ownerChunk->freeBlocks;

        // Merge with adjacent free blocks
        auto next = freeBlocks.lower_bound(ptr);
        if (next != freeBlocks.begin()) {
            auto prev = std::prev(next);
            FAISS_ASSERT(prev->first + prev->second <= ptr);
            if (prev->first + prev->second == ptr) {
                ptr = prev->first;
                size += prev->second;
                freeBlocks.erase(prev);
            }
        }

        if (next != freeBlocks.end()) {
            FAISS_ASSERT(ptr + size <= next->first);
            if (ptr + size == next->first) {
                size += next->second;
                freeBlocks.erase(next);
            }
        }

        freeBlocks.emplace(ptr, size);
        ownerChunk->usedBytes -= utils::roundUp(
                static_cast<size_t>(static_cast<char*>(p) - ptr == 0 ? size : size),
                (size_t)256);
        
        // Recalculate usedBytes properly
        size_t totalFree = 0;
        for (const auto& fb : ownerChunk->freeBlocks) {
            totalFree += fb.second;
        }
        ownerChunk->usedBytes = ownerChunk->size - totalFree;
    }

    ResizeResult expandLocked(size_t targetSize) {
        auto t0 = std::chrono::steady_clock::now();
        if (targetSize <= totalSize_) {
            std::ostringstream fields;
            fields << "\"target_bytes\":" << targetSize
                   << ",\"before_total_bytes\":" << totalSize_
                   << ",\"actual_size_bytes\":" << totalSize_
                   << ",\"available_bytes\":" << getSizeAvailableLocked()
                   << ",\"status\":\"success\""
                   << ",\"noop\":true"
                   << ",\"total_ms\":"
                   << nsToMs_(elapsedNs_(t0, std::chrono::steady_clock::now()));
            writeScaleProfileEvent_(
                    "cpp_pool", "pool_expand_locked", device_, fields.str());
            return {ResizeStatus::Success,
                    totalSize_,
                    getSizeAvailableLocked(),
                    ""};
        }

        size_t beforeTotal = totalSize_;
        size_t delta = targetSize - beforeTotal;
        delta = utils::roundUp(delta, minChunkSize_);
        // Rebuild from the all-CPU state with fine-grained chunks so a later
        // low-budget backing prefix remains densely packable. Once any backing
        // exists, expansions can use the larger transient geometry.
        const size_t allocationChunkSize =
                beforeTotal == 0 ? minChunkSize_ : expansionChunkSize_;

        DeviceScope scope(device_);
        std::vector<PendingPoolChunkAlloc_> pendingChunks;
        pendingChunks.reserve(
                (delta + allocationChunkSize - 1) / allocationChunkSize);
        auto mallocStart = std::chrono::steady_clock::now();
        cudaError_t err = cudaSuccess;
        size_t allocatedBytes = 0;
        size_t failedAllocSize = 0;
        while (allocatedBytes < delta) {
            const size_t allocSize =
                    std::min(allocationChunkSize, delta - allocatedBytes);
            void* base = nullptr;
            err = cudaMalloc(&base, allocSize);
            if (err != cudaSuccess) {
                failedAllocSize = allocSize;
                break;
            }
            pendingChunks.push_back({base, allocSize});
            allocatedBytes += allocSize;
        }
        auto mallocEnd = std::chrono::steady_clock::now();

        if (err != cudaSuccess) {
            cudaGetLastError(); // Clear error
            uint64_t rollbackNs = freePendingPoolChunks_(device_, pendingChunks);
            std::ostringstream fields;
            fields << "\"target_bytes\":" << targetSize
                   << ",\"before_total_bytes\":" << beforeTotal
                   << ",\"delta_bytes\":" << delta
                   << ",\"chunk_size_bytes\":" << allocationChunkSize
                   << ",\"cuda_malloc_count\":" << pendingChunks.size()
                   << ",\"allocated_bytes\":" << allocatedBytes
                   << ",\"failed_alloc_bytes\":" << failedAllocSize
                   << ",\"rollback_chunks\":" << pendingChunks.size()
                   << ",\"rollback_free_ms\":" << nsToMs_(rollbackNs)
                   << ",\"actual_size_bytes\":" << totalSize_
                   << ",\"available_bytes\":" << getSizeAvailableLocked()
                   << ",\"status\":\"failed\""
                   << ",\"cuda_malloc_ms\":"
                   << nsToMs_(elapsedNs_(mallocStart, mallocEnd))
                   << ",\"total_ms\":"
                   << nsToMs_(elapsedNs_(t0, std::chrono::steady_clock::now()))
                   << ",\"error\":\""
                   << jsonEscape_(std::string("cudaMalloc failed: ") +
                                  cudaGetErrorString(err))
                   << "\"";
            writeScaleProfileEvent_(
                    "cpp_pool", "pool_expand_locked", device_, fields.str());
            return {ResizeStatus::Failed,
                    totalSize_,
                    getSizeAvailableLocked(),
                    std::string("cudaMalloc failed: ") + cudaGetErrorString(err)};
        }

        auto commitStart = std::chrono::steady_clock::now();
        const int expansionFirstChunkId = nextChunkId_;
        const bool hadFreshExtent = std::any_of(
                chunks_.begin(), chunks_.end(), [this](const auto& chunk) {
                    return chunk->chunkId >= latestExpansionFirstChunkId_;
                });
        std::vector<std::unique_ptr<MemoryChunk>> chunksToAdd;
        try {
            chunksToAdd.reserve(pendingChunks.size());
            for (const auto& pending : pendingChunks) {
                chunksToAdd.push_back(makeFreeChunk_(pending.base, pending.size));
            }
            chunks_.reserve(chunks_.size() + chunksToAdd.size());
            for (auto& chunk : chunksToAdd) {
                totalSize_ += chunk->size;
                chunks_.push_back(std::move(chunk));
            }
            if (!hadFreshExtent) {
                latestExpansionFirstChunkId_ = expansionFirstChunkId;
            }
        } catch (const std::exception& e) {
            uint64_t rollbackNs = freePendingPoolChunks_(device_, pendingChunks);
            std::ostringstream fields;
            fields << "\"target_bytes\":" << targetSize
                   << ",\"before_total_bytes\":" << beforeTotal
                   << ",\"delta_bytes\":" << delta
                   << ",\"chunk_size_bytes\":" << allocationChunkSize
                   << ",\"cuda_malloc_count\":" << pendingChunks.size()
                   << ",\"allocated_bytes\":" << allocatedBytes
                   << ",\"rollback_chunks\":" << pendingChunks.size()
                   << ",\"rollback_free_ms\":" << nsToMs_(rollbackNs)
                   << ",\"actual_size_bytes\":" << totalSize_
                   << ",\"available_bytes\":" << getSizeAvailableLocked()
                   << ",\"status\":\"failed\""
                   << ",\"cuda_malloc_ms\":"
                   << nsToMs_(elapsedNs_(mallocStart, mallocEnd))
                   << ",\"commit_chunks_ms\":"
                   << nsToMs_(elapsedNs_(
                              commitStart,
                              std::chrono::steady_clock::now()))
                   << ",\"total_ms\":"
                   << nsToMs_(elapsedNs_(t0, std::chrono::steady_clock::now()))
                   << ",\"error\":\""
                   << jsonEscape_(std::string("commit expanded chunks failed: ") +
                                  e.what())
                   << "\"";
            writeScaleProfileEvent_(
                    "cpp_pool", "pool_expand_locked", device_, fields.str());
            return {ResizeStatus::Failed,
                    totalSize_,
                    getSizeAvailableLocked(),
                    std::string("commit expanded chunks failed: ") + e.what()};
        }
        for (auto& pending : pendingChunks) {
            pending.base = nullptr;
        }
        auto commitEnd = std::chrono::steady_clock::now();

        // NOTE: Sync MemInfo SHM after expansion.
        auto updateStart = std::chrono::steady_clock::now();
        updateMemInfoUsage();
        auto updateEnd = std::chrono::steady_clock::now();

        ResizeResult result{
                ResizeStatus::Success, totalSize_, getSizeAvailableLocked(), ""};
        std::ostringstream fields;
        fields << "\"target_bytes\":" << targetSize
               << ",\"before_total_bytes\":" << beforeTotal
               << ",\"delta_bytes\":" << delta
               << ",\"chunk_size_bytes\":" << allocationChunkSize
               << ",\"new_chunks\":" << pendingChunks.size()
               << ",\"cuda_malloc_count\":" << pendingChunks.size()
               << ",\"allocated_bytes\":" << allocatedBytes
               << ",\"actual_size_bytes\":" << result.actualSize
               << ",\"available_bytes\":" << result.availableSize
               << ",\"status\":\"success\""
               << ",\"cuda_malloc_ms\":"
               << nsToMs_(elapsedNs_(mallocStart, mallocEnd))
               << ",\"commit_chunks_ms\":"
               << nsToMs_(elapsedNs_(commitStart, commitEnd))
               << ",\"meminfo_update_ms\":"
               << nsToMs_(elapsedNs_(updateStart, updateEnd))
               << ",\"total_ms\":"
               << nsToMs_(elapsedNs_(t0, std::chrono::steady_clock::now()));
        writeScaleProfileEvent_(
                "cpp_pool", "pool_expand_locked", device_, fields.str());
        return result;
    }

    /// Perform expansion without holding the main mutex during cudaMalloc.
    /// This allows allocations to continue from existing chunks during expansion.
    ResizeResult expandNonBlocking(size_t targetSize) {
        auto totalStart = std::chrono::steady_clock::now();
        // Phase 1: Check if expansion is needed and calculate delta (with lock)
        size_t delta = 0;
        size_t beforeTotal = 0;
        uint64_t checkNs = 0;
        {
            auto checkStart = std::chrono::steady_clock::now();
            std::lock_guard<std::mutex> lock(mutex_);
            beforeTotal = totalSize_;
            if (targetSize <= totalSize_) {
                auto checkEnd = std::chrono::steady_clock::now();
                std::ostringstream fields;
                fields << "\"target_bytes\":" << targetSize
                       << ",\"before_total_bytes\":" << beforeTotal
                       << ",\"actual_size_bytes\":" << totalSize_
                       << ",\"available_bytes\":" << getSizeAvailableLocked()
                       << ",\"status\":\"success\""
                       << ",\"noop\":true"
                       << ",\"check_ms\":"
                       << nsToMs_(elapsedNs_(checkStart, checkEnd))
                       << ",\"total_ms\":"
                       << nsToMs_(elapsedNs_(
                                  totalStart,
                                  std::chrono::steady_clock::now()));
                writeScaleProfileEvent_(
                        "cpp_pool",
                        "pool_expand_nonblocking",
                        device_,
                        fields.str());
                return {ResizeStatus::Success,
                        totalSize_,
                        getSizeAvailableLocked(),
                        ""};
            }
            delta = targetSize - totalSize_;
            delta = utils::roundUp(delta, minChunkSize_);
            auto checkEnd = std::chrono::steady_clock::now();
            checkNs = elapsedNs_(checkStart, checkEnd);
        }

        // Phase 2: Allocate memory WITHOUT holding the lock. Rebuild from
        // zero with the backing quantum; otherwise use larger fresh chunks.
        const size_t allocationChunkSize =
                beforeTotal == 0 ? minChunkSize_ : expansionChunkSize_;
        // This is the slow operation that we don't want to block other threads.
        DeviceScope scope(device_);
        std::vector<PendingPoolChunkAlloc_> pendingChunks;
        pendingChunks.reserve(
                (delta + allocationChunkSize - 1) / allocationChunkSize);
        auto mallocStart = std::chrono::steady_clock::now();
        cudaError_t err = cudaSuccess;
        size_t allocatedBytes = 0;
        size_t failedAllocSize = 0;
        while (allocatedBytes < delta) {
            const size_t allocSize =
                    std::min(allocationChunkSize, delta - allocatedBytes);
            void* base = nullptr;
            err = cudaMalloc(&base, allocSize);
            if (err != cudaSuccess) {
                failedAllocSize = allocSize;
                break;
            }
            pendingChunks.push_back({base, allocSize});
            allocatedBytes += allocSize;
        }
        auto mallocEnd = std::chrono::steady_clock::now();

        if (err != cudaSuccess) {
            cudaGetLastError(); // Clear error
            uint64_t rollbackNs = freePendingPoolChunks_(device_, pendingChunks);
            std::lock_guard<std::mutex> lock(mutex_);
            std::ostringstream fields;
            fields << "\"target_bytes\":" << targetSize
                   << ",\"before_total_bytes\":" << beforeTotal
                   << ",\"delta_bytes\":" << delta
                   << ",\"chunk_size_bytes\":" << allocationChunkSize
                   << ",\"cuda_malloc_count\":" << pendingChunks.size()
                   << ",\"allocated_bytes\":" << allocatedBytes
                   << ",\"failed_alloc_bytes\":" << failedAllocSize
                   << ",\"rollback_chunks\":" << pendingChunks.size()
                   << ",\"rollback_free_ms\":" << nsToMs_(rollbackNs)
                   << ",\"actual_size_bytes\":" << totalSize_
                   << ",\"available_bytes\":" << getSizeAvailableLocked()
                   << ",\"status\":\"failed\""
                   << ",\"check_ms\":" << nsToMs_(checkNs)
                   << ",\"cuda_malloc_ms\":"
                   << nsToMs_(elapsedNs_(mallocStart, mallocEnd))
                   << ",\"total_ms\":"
                   << nsToMs_(elapsedNs_(
                              totalStart,
                              std::chrono::steady_clock::now()))
                   << ",\"error\":\""
                   << jsonEscape_(std::string("cudaMalloc failed: ") +
                                  cudaGetErrorString(err))
                   << "\"";
            writeScaleProfileEvent_(
                    "cpp_pool",
                    "pool_expand_nonblocking",
                    device_,
                    fields.str());
            return {ResizeStatus::Failed,
                    totalSize_,
                    getSizeAvailableLocked(),
                    std::string("cudaMalloc failed: ") + cudaGetErrorString(err)};
        }

        // Phase 3: Add new chunk to pool (with lock)
        uint64_t addLockWaitNs = 0;
        uint64_t addCommitNs = 0;
        {
            auto lockWaitStart = std::chrono::steady_clock::now();
            std::unique_lock<std::mutex> lock(mutex_);
            auto lockAcquired = std::chrono::steady_clock::now();
            addLockWaitNs = elapsedNs_(lockWaitStart, lockAcquired);

            // Double-check: another thread may have expanded while we were allocating
            // In that case, we still add our chunks (more memory doesn't hurt)
            auto commitStart = std::chrono::steady_clock::now();
            const int expansionFirstChunkId = nextChunkId_;
            const bool hadFreshExtent = std::any_of(
                    chunks_.begin(), chunks_.end(), [this](const auto& chunk) {
                        return chunk->chunkId >= latestExpansionFirstChunkId_;
                    });
            try {
                std::vector<std::unique_ptr<MemoryChunk>> chunksToAdd;
                chunksToAdd.reserve(pendingChunks.size());
                for (const auto& pending : pendingChunks) {
                    chunksToAdd.push_back(
                            makeFreeChunk_(pending.base, pending.size));
                }
                chunks_.reserve(chunks_.size() + chunksToAdd.size());
                for (auto& chunk : chunksToAdd) {
                    totalSize_ += chunk->size;
                    chunks_.push_back(std::move(chunk));
                }
                if (!hadFreshExtent) {
                    latestExpansionFirstChunkId_ = expansionFirstChunkId;
                }
                for (auto& pending : pendingChunks) {
                    pending.base = nullptr;
                }
            } catch (const std::exception& e) {
                auto commitEnd = std::chrono::steady_clock::now();
                addCommitNs = elapsedNs_(commitStart, commitEnd);
                uint64_t rollbackNs =
                        freePendingPoolChunks_(device_, pendingChunks);
                std::ostringstream fields;
                fields << "\"target_bytes\":" << targetSize
                       << ",\"before_total_bytes\":" << beforeTotal
                       << ",\"delta_bytes\":" << delta
                       << ",\"chunk_size_bytes\":" << allocationChunkSize
                       << ",\"cuda_malloc_count\":" << pendingChunks.size()
                       << ",\"allocated_bytes\":" << allocatedBytes
                       << ",\"rollback_chunks\":" << pendingChunks.size()
                       << ",\"rollback_free_ms\":" << nsToMs_(rollbackNs)
                       << ",\"actual_size_bytes\":" << totalSize_
                       << ",\"available_bytes\":" << getSizeAvailableLocked()
                       << ",\"status\":\"failed\""
                       << ",\"check_ms\":" << nsToMs_(checkNs)
                       << ",\"cuda_malloc_ms\":"
                       << nsToMs_(elapsedNs_(mallocStart, mallocEnd))
                       << ",\"add_lock_wait_ms\":"
                       << nsToMs_(addLockWaitNs)
                       << ",\"add_commit_ms\":" << nsToMs_(addCommitNs)
                       << ",\"total_ms\":"
                       << nsToMs_(elapsedNs_(
                                  totalStart,
                                  std::chrono::steady_clock::now()))
                       << ",\"error\":\""
                       << jsonEscape_(
                                  std::string("commit expanded chunks failed: ") +
                                  e.what())
                       << "\"";
                writeScaleProfileEvent_(
                        "cpp_pool",
                        "pool_expand_nonblocking",
                        device_,
                        fields.str());
                return {ResizeStatus::Failed,
                        totalSize_,
                        getSizeAvailableLocked(),
                        std::string("commit expanded chunks failed: ") +
                                e.what()};
            }

            // NOTE: Sync MemInfo SHM after non-blocking expansion.
            updateMemInfoUsage();
            auto commitEnd = std::chrono::steady_clock::now();
            addCommitNs = elapsedNs_(commitStart, commitEnd);
        }

        // NOTE: Post-expand: invoke fetch callback outside pool mutex.
        // Copy callback under callbackMutex_, then invoke without any lock held,
        // so the callback (loadCentroidToGpu -> allocMemory -> allocateLocked) can
        // safely acquire pool mutex_ without deadlock.
        PoolFetchCallback localFetchCb;
        {
            std::lock_guard<std::mutex> cbLk(callbackMutex_);
            localFetchCb = fetchCb_;
        }
        uint64_t fetchCbNs = 0;
        if (localFetchCb) {
            auto fetchStart = std::chrono::steady_clock::now();
            ForceTempOverflowGuard_ tempGuard;
            localFetchCb(delta);
            auto fetchEnd = std::chrono::steady_clock::now();
            fetchCbNs = elapsedNs_(fetchStart, fetchEnd);
        }

        // NOTE: Sync MemInfo SHM after fetch callback may have consumed pool space.
        size_t actualSize = 0;
        size_t availableSize = 0;
        uint64_t finalUpdateNs = 0;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            auto updateStart = std::chrono::steady_clock::now();
            updateMemInfoUsage();
            auto updateEnd = std::chrono::steady_clock::now();
            finalUpdateNs = elapsedNs_(updateStart, updateEnd);
            actualSize = totalSize_;
            availableSize = getSizeAvailableLocked();
        }
        ResizeResult result{
                ResizeStatus::Success, actualSize, availableSize, ""};
        std::ostringstream fields;
        fields << "\"target_bytes\":" << targetSize
               << ",\"before_total_bytes\":" << beforeTotal
               << ",\"delta_bytes\":" << delta
               << ",\"chunk_size_bytes\":" << allocationChunkSize
               << ",\"new_chunks\":" << pendingChunks.size()
               << ",\"cuda_malloc_count\":" << pendingChunks.size()
               << ",\"allocated_bytes\":" << allocatedBytes
               << ",\"actual_size_bytes\":" << result.actualSize
               << ",\"available_bytes\":" << result.availableSize
               << ",\"status\":\"success\""
               << ",\"check_ms\":" << nsToMs_(checkNs)
               << ",\"cuda_malloc_ms\":"
               << nsToMs_(elapsedNs_(mallocStart, mallocEnd))
               << ",\"add_lock_wait_ms\":" << nsToMs_(addLockWaitNs)
               << ",\"add_commit_ms\":" << nsToMs_(addCommitNs)
               << ",\"fetch_cb_ms\":" << nsToMs_(fetchCbNs)
               << ",\"final_update_ms\":" << nsToMs_(finalUpdateNs)
               << ",\"total_ms\":"
               << nsToMs_(elapsedNs_(
                          totalStart,
                          std::chrono::steady_clock::now()));
        writeScaleProfileEvent_(
                "cpp_pool",
                "pool_expand_nonblocking",
                device_,
                fields.str());
        return result;
    }

    ResizeResult shrinkLocked(size_t targetSize) {
        auto totalStart = std::chrono::steady_clock::now();
        if (targetSize >= totalSize_) {
            fprintf(stderr,
                "[FAISS shrinkLocked] targetSize(%zu) >= totalSize_(%zu), "
                "returning Success (no-op)\n", targetSize, totalSize_);
            std::ostringstream fields;
            fields << "\"target_bytes\":" << targetSize
                   << ",\"before_total_bytes\":" << totalSize_
                   << ",\"actual_size_bytes\":" << totalSize_
                   << ",\"available_bytes\":" << getSizeAvailableLocked()
                   << ",\"status\":\"success\""
                   << ",\"noop\":true"
                   << ",\"total_ms\":"
                   << nsToMs_(elapsedNs_(
                              totalStart,
                              std::chrono::steady_clock::now()));
            writeScaleProfileEvent_(
                    "cpp_pool", "pool_shrink_locked", device_, fields.str());
            return {ResizeStatus::Success,
                    totalSize_,
                    getSizeAvailableLocked(),
                    ""};
        }

        size_t beforeTotal = totalSize_;
        size_t beforeAvailable = getSizeAvailableLocked();
        size_t currentUsed = totalSize_ - getSizeAvailableLocked();
        if (targetSize < currentUsed) {
            // NOTE: targetSize is smaller than current usage.
            // This can happen when pool contains non-IVF data (e.g., quantizer,
            // temp buffers) that cannot be evicted. We still release all
            // fully-free chunks and return Partial so pollLoop writes back
            // the actual size instead of retrying infinitely.
            fprintf(stderr,
                "[FAISS shrinkLocked] targetSize(%zu, %.2f GB) < "
                "currentUsed(%zu, %.2f GB). Will release all fully-free "
                "chunks and return Partial. totalSize_=%zu, available=%zu\n",
                targetSize, targetSize / (1024.0*1024*1024),
                currentUsed, currentUsed / (1024.0*1024*1024),
                totalSize_, getSizeAvailableLocked());
        } else {
            fprintf(stderr,
                "[FAISS shrinkLocked] proceeding: targetSize=%zu, totalSize_=%zu, "
                "currentUsed=%zu, toRelease=%zu\n",
                targetSize, totalSize_, currentUsed, totalSize_ - targetSize);
        }

        // Collect fully-free chunk indices
        auto collectStart = std::chrono::steady_clock::now();
        std::vector<size_t> freeableIndices;
        for (size_t i = 0; i < chunks_.size(); ++i) {
            if (chunks_[i]->isFullyFree()) {
                freeableIndices.push_back(i);
            }
        }
        fprintf(stderr,
            "[FAISS shrinkLocked] %zu/%zu chunks are fully-free "
            "(toRelease=%zu)\n",
            freeableIndices.size(), chunks_.size(),
            totalSize_ - targetSize);

        // Release the latest expansion extent before touching retained
        // backing capacity. Equal-size chunks previously had an unspecified
        // order, so std::sort could strand fresh chunks while freeing backing
        // slack; the next expansion would then reclassify those survivors and
        // break the extent invariant. Within one domain, prefer smaller chunks
        // and then newer chunk IDs for deterministic compact retention.
        std::sort(
                freeableIndices.begin(),
                freeableIndices.end(),
                [this](size_t a, size_t b) {
                    const auto& left = chunks_[a];
                    const auto& right = chunks_[b];
                    const bool leftFresh =
                            left->chunkId >= latestExpansionFirstChunkId_;
                    const bool rightFresh =
                            right->chunkId >= latestExpansionFirstChunkId_;
                    if (leftFresh != rightFresh) {
                        return leftFresh;
                    }
                    if (left->size != right->size) {
                        return left->size < right->size;
                    }
                    return left->chunkId > right->chunkId;
                });
        auto collectEnd = std::chrono::steady_clock::now();

        DeviceScope scope(device_);

        // Synchronize to ensure no kernels are using the memory
        auto syncStart = std::chrono::steady_clock::now();
        cudaDeviceSynchronize();
        auto syncEnd = std::chrono::steady_clock::now();

        size_t toRelease = totalSize_ - targetSize;
        size_t released = 0;
        std::vector<size_t> toRemove;

        auto freeStart = std::chrono::steady_clock::now();
        for (size_t idx : freeableIndices) {
            if (released >= toRelease) {
                break;
            }

            auto& chunk = chunks_[idx];
            auto err = cudaFree(chunk->base);
            if (err != cudaSuccess) {
                // Log warning but continue
                std::cerr << "Warning: Failed to free chunk " << chunk->chunkId
                          << " (error " << cudaGetErrorString(err) << ")\n";
                continue;
            }
            released += chunk->size;
            toRemove.push_back(idx);
        }
        auto freeEnd = std::chrono::steady_clock::now();

        // Remove chunks from back to front to keep indices valid
        auto removeStart = std::chrono::steady_clock::now();
        std::sort(toRemove.rbegin(), toRemove.rend());
        for (size_t idx : toRemove) {
            chunks_.erase(chunks_.begin() + idx);
        }
        totalSize_ -= released;
        auto removeEnd = std::chrono::steady_clock::now();

        // NOTE: Sync MemInfo SHM after shrink.
        auto updateStart = std::chrono::steady_clock::now();
        updateMemInfoUsage();
        auto updateEnd = std::chrono::steady_clock::now();

        auto logShrinkLocked = [&](ResizeStatus status,
                                   const char* reason,
                                   const std::string& errorMsg) {
            std::ostringstream fields;
            fields << "\"target_bytes\":" << targetSize
                   << ",\"before_total_bytes\":" << beforeTotal
                   << ",\"before_available_bytes\":" << beforeAvailable
                   << ",\"before_used_bytes\":" << currentUsed
                   << ",\"to_release_bytes\":" << toRelease
                   << ",\"released_bytes\":" << released
                   << ",\"actual_size_bytes\":" << totalSize_
                   << ",\"available_bytes\":" << getSizeAvailableLocked()
                   << ",\"freeable_chunks\":" << freeableIndices.size()
                   << ",\"released_chunks\":" << toRemove.size()
                   << ",\"status\":\"" << resizeStatusName_(status) << "\""
                   << ",\"reason\":\"" << reason << "\""
                   << ",\"collect_ms\":"
                   << nsToMs_(elapsedNs_(collectStart, collectEnd))
                   << ",\"cuda_sync_ms\":"
                   << nsToMs_(elapsedNs_(syncStart, syncEnd))
                   << ",\"cuda_free_ms\":"
                   << nsToMs_(elapsedNs_(freeStart, freeEnd))
                   << ",\"remove_chunks_ms\":"
                   << nsToMs_(elapsedNs_(removeStart, removeEnd))
                   << ",\"meminfo_update_ms\":"
                   << nsToMs_(elapsedNs_(updateStart, updateEnd))
                   << ",\"total_ms\":"
                   << nsToMs_(elapsedNs_(
                              totalStart,
                              std::chrono::steady_clock::now()));
            if (!errorMsg.empty()) {
                fields << ",\"error\":\"" << jsonEscape_(errorMsg) << "\"";
            }
            writeScaleProfileEvent_(
                    "cpp_pool", "pool_shrink_locked", device_, fields.str());
        };

        if (released >= toRelease) {
            fprintf(stderr,
                "[FAISS shrinkLocked] SUCCESS: released=%zu, totalSize_=%zu (%.2f GB)\n",
                released, totalSize_, totalSize_ / (1024.0*1024*1024));
            logShrinkLocked(ResizeStatus::Success, "released_target", "");
            return {ResizeStatus::Success,
                    totalSize_,
                    getSizeAvailableLocked(),
                    ""};
        }

        // Check if the remaining gap is smaller than the smallest chunk.
        // If so, no further progress is possible — accept current size.
        size_t remaining = toRelease - released;
        size_t smallestChunk = SIZE_MAX;
        for (const auto& c : chunks_) {
            smallestChunk = std::min(smallestChunk, c->size);
        }
        if (!chunks_.empty() && remaining < smallestChunk) {
            fprintf(stderr,
                "[FAISS shrinkLocked] SUCCESS (gap %zu < smallest chunk %zu): "
                "totalSize_=%zu (%.2f GB)\n",
                remaining, smallestChunk,
                totalSize_, totalSize_ / (1024.0*1024*1024));
            logShrinkLocked(ResizeStatus::Success, "gap_lt_smallest_chunk", "");
            return {ResizeStatus::Success,
                    totalSize_,
                    getSizeAvailableLocked(),
                    ""};
        }

        fprintf(stderr,
            "[FAISS shrinkLocked] PARTIAL: released=%zu/%zu, "
            "totalSize_=%zu (%.2f GB), %zu chunks still in use\n",
            released, toRelease, totalSize_,
            totalSize_ / (1024.0*1024*1024),
            chunks_.size());
        logShrinkLocked(
                ResizeStatus::Partial,
                "chunks_still_in_use",
                "Some chunks still in use");
        return {ResizeStatus::Partial,
                totalSize_,
                getSizeAvailableLocked(),
                "Some chunks still in use"};
    }

    size_t chunkAwareEvict_(
            size_t targetFullyFreeBytes,
            size_t initialFullyFreeBytes) {
        auto totalStart = std::chrono::steady_clock::now();
        size_t logicalNeeded = targetFullyFreeBytes > initialFullyFreeBytes
                ? targetFullyFreeBytes - initialFullyFreeBytes
                : 0;
        PoolChunkActivationCallback localActCb;
        PoolChunkActivationBatchCallback localBatchActCb;
        PoolChunkEvictionCallback localEvictCb;
        PoolChunkEvictionBatchCallback localBatchEvictCb;
        {
            std::lock_guard<std::mutex> cbLk(callbackMutex_);
            localActCb = chunkActivationCb_;
            localBatchActCb = chunkActivationBatchCb_;
            localEvictCb = chunkEvictionCb_;
            localBatchEvictCb = chunkEvictionBatchCb_;
        }
        if ((!localActCb && !localBatchActCb) ||
            (!localEvictCb && !localBatchEvictCb)) {
            fprintf(stderr,
                "[FAISS chunkAwareEvict] WARNING: chunk callbacks not set, "
                "falling back to legacy eviction\n");
            // Fall back to legacy evictionCb_
            PoolEvictionCallback localLegacyCb;
            {
                std::lock_guard<std::mutex> cbLk(callbackMutex_);
                localLegacyCb = evictionCb_;
            }
            if (localLegacyCb) {
                auto cbStart = std::chrono::steady_clock::now();
                ForceTempOverflowGuard_ tempGuard;
                size_t freed = localLegacyCb(logicalNeeded);
                auto cbEnd = std::chrono::steady_clock::now();
                std::ostringstream fields;
                fields << "\"requested_bytes\":" << logicalNeeded
                       << ",\"freed_bytes\":" << freed
                       << ",\"logical_freed_bytes\":" << freed
                       << ",\"target_fully_free_bytes\":"
                       << targetFullyFreeBytes
                       << ",\"initial_fully_free_bytes\":"
                       << initialFullyFreeBytes
                       << ",\"final_fully_free_bytes\":"
                       << initialFullyFreeBytes
                       << ",\"newly_free_chunk_bytes\":0"
                       << ",\"stop_reason\":\"legacy_fallback\""
                       << ",\"fallback\":\"legacy\""
                       << ",\"callback_ms\":"
                       << nsToMs_(elapsedNs_(cbStart, cbEnd))
                       << ",\"total_ms\":"
                       << nsToMs_(elapsedNs_(totalStart, cbEnd));
                writeScaleProfileEvent_(
                        "cpp_pool",
                        "chunk_aware_evict",
                        device_,
                        fields.str());
                return freed;
            }
            std::ostringstream fields;
            fields << "\"requested_bytes\":" << logicalNeeded
                   << ",\"freed_bytes\":0"
                   << ",\"logical_freed_bytes\":0"
                   << ",\"target_fully_free_bytes\":" << targetFullyFreeBytes
                   << ",\"initial_fully_free_bytes\":"
                   << initialFullyFreeBytes
                   << ",\"final_fully_free_bytes\":"
                   << initialFullyFreeBytes
                   << ",\"newly_free_chunk_bytes\":0"
                   << ",\"stop_reason\":\"no_callback\""
                   << ",\"fallback\":\"none\""
                   << ",\"total_ms\":"
                   << nsToMs_(elapsedNs_(
                              totalStart,
                              std::chrono::steady_clock::now()));
            writeScaleProfileEvent_(
                    "cpp_pool", "chunk_aware_evict", device_, fields.str());
            return 0;
        }

        struct ChunkInfo {
            size_t index;
            int chunkId;
            const void* base;
            size_t size;
            size_t freeBytes;
            size_t maxContiguousFreeBytes;
            size_t residentBytes;
            float score;  // activation score (higher = hotter)
        };

        uint64_t snapshotNs = 0;
        uint64_t activationNs = 0;
        uint64_t sortNs = 0;
        uint64_t callbackNs = 0;
        size_t activationSkipped = 0;
        size_t scoredChunksTotal = 0;
        size_t evictedChunks = 0;
        size_t selectedChunksTotal = 0;
        size_t selectedChunkBytesTotal = 0;
        size_t batchCalls = 0;
        size_t logicalFreed = 0;
        size_t iterations = 0;
        std::set<int> attemptedChunkIds;
        std::string stopReason = "target_fully_free_reached";

        auto snapshotChunks = [&](std::vector<ChunkInfo>& out) -> size_t {
            auto snapshotStart = std::chrono::steady_clock::now();
            out.clear();
            size_t fullyFree = 0;
            std::lock_guard<std::mutex> lk(mutex_);
            for (size_t i = 0; i < chunks_.size(); ++i) {
                if (chunks_[i]->isFullyFree()) {
                    fullyFree += chunks_[i]->size;
                    continue;
                }
                ChunkInfo ci;
                ci.index = i;
                ci.chunkId = chunks_[i]->chunkId;
                ci.base = chunks_[i]->base;
                ci.size = chunks_[i]->size;
                ci.freeBytes = 0;
                ci.maxContiguousFreeBytes = 0;
                for (const auto& fb : chunks_[i]->freeBlocks) {
                    ci.freeBytes += fb.second;
                    ci.maxContiguousFreeBytes =
                            std::max(ci.maxContiguousFreeBytes, fb.second);
                }
                ci.residentBytes = ci.size > ci.freeBytes
                        ? ci.size - ci.freeBytes
                        : 0;
                ci.score = 0.0f;
                out.push_back(ci);
            }
            auto snapshotEnd = std::chrono::steady_clock::now();
            snapshotNs += elapsedNs_(snapshotStart, snapshotEnd);
            return fullyFree;
        };

        auto scoreCandidates = [&](const std::vector<ChunkInfo>& candidates) {
            auto activationStart = std::chrono::steady_clock::now();
            std::vector<ChunkInfo> scored;
            scored.reserve(candidates.size());
            bool batchUsable = false;
            if (localBatchActCb) {
                std::vector<::faiss::gpu::ChunkInfo> batch;
                batch.reserve(candidates.size());
                for (const auto& ci : candidates) {
                    ::faiss::gpu::ChunkInfo info;
                    info.chunkId = ci.chunkId;
                    info.baseAddr = reinterpret_cast<uintptr_t>(ci.base);
                    info.totalBytes = ci.size;
                    info.freeBytes = ci.freeBytes;
                    info.maxContiguousFreeBytes = ci.maxContiguousFreeBytes;
                    batch.push_back(info);
                }
                std::vector<float> scores = localBatchActCb(batch);
                if (scores.size() == candidates.size()) {
                    batchUsable = true;
                    for (size_t i = 0; i < candidates.size(); ++i) {
                        auto ci = candidates[i];
                        ci.score = scores[i];
                        if (!std::isfinite(ci.score)) {
                            activationSkipped++;
                            continue;
                        }
                        scored.push_back(ci);
                    }
                } else {
                    std::ostringstream fields;
                    fields << "\"requested_bytes\":" << logicalNeeded
                           << ",\"target_fully_free_bytes\":"
                           << targetFullyFreeBytes
                           << ",\"candidate_chunks\":" << candidates.size()
                           << ",\"returned_scores\":" << scores.size()
                           << ",\"fallback\":\"single_chunk\""
                           << ",\"total_ms\":"
                           << nsToMs_(elapsedNs_(
                                      activationStart,
                                      std::chrono::steady_clock::now()));
                    writeScaleProfileEvent_(
                            "cpp_pool",
                            "chunk_activation_batch_bad_size",
                            device_,
                            fields.str());
                    if (!localActCb) {
                        activationSkipped += candidates.size();
                    }
                }
            }
            if (!batchUsable && localActCb) {
                for (auto ci : candidates) {
                    ci.score = localActCb(ci.base, ci.size);
                    if (!std::isfinite(ci.score)) {
                        activationSkipped++;
                        continue;
                    }
                    scored.push_back(ci);
                }
            }
            auto activationEnd = std::chrono::steady_clock::now();
            activationNs += elapsedNs_(activationStart, activationEnd);
            scoredChunksTotal += scored.size();
            return scored;
        };

        std::vector<ChunkInfo> candidates;
        size_t finalFullyFreeBytes = snapshotChunks(candidates);
        size_t initialPartialChunks = candidates.size();
        while (finalFullyFreeBytes < targetFullyFreeBytes) {
            std::vector<ChunkInfo> eligible;
            eligible.reserve(candidates.size());
            for (const auto& ci : candidates) {
                if (attemptedChunkIds.count(ci.chunkId) == 0) {
                    eligible.push_back(ci);
                }
            }
            if (eligible.empty()) {
                stopReason = candidates.empty() ? "no_candidates"
                                                : "candidates_exhausted";
                break;
            }

            auto scored = scoreCandidates(eligible);
            if (scored.empty()) {
                stopReason = "all_candidates_skipped";
                break;
            }

            auto sortStart = std::chrono::steady_clock::now();
            std::sort(scored.begin(), scored.end(),
                [](const ChunkInfo& a, const ChunkInfo& b) {
                    if (a.score != b.score) {
                        return a.score < b.score;
                    }
                    if (a.residentBytes != b.residentBytes) {
                        return a.residentBytes < b.residentBytes;
                    }
                    if (a.freeBytes != b.freeBytes) {
                        return a.freeBytes > b.freeBytes;
                    }
                    return a.chunkId < b.chunkId;
                });
            auto sortEnd = std::chrono::steady_clock::now();
            sortNs += elapsedNs_(sortStart, sortEnd);

            size_t remainingFullyFreeBytes =
                    targetFullyFreeBytes > finalFullyFreeBytes
                    ? targetFullyFreeBytes - finalFullyFreeBytes
                    : 0;
            std::vector<ChunkInfo> selected;
            selected.reserve(scored.size());
            size_t selectedBytes = 0;
            for (const auto& ci : scored) {
                selected.push_back(ci);
                attemptedChunkIds.insert(ci.chunkId);
                selectedBytes += ci.size;
                if (selectedBytes >= remainingFullyFreeBytes) {
                    break;
                }
            }
            if (selected.empty()) {
                stopReason = "all_candidates_skipped";
                break;
            }
            iterations++;
            selectedChunksTotal += selected.size();
            selectedChunkBytesTotal += selectedBytes;
            if (localBatchEvictCb) {
                batchCalls++;
            }
            fprintf(stderr,
                "[FAISS chunkAwareEvict] evicting %zu chunk(s), "
                "selected_bytes=%zu, need_fully_free=%zu\n",
                selected.size(), selectedBytes, remainingFullyFreeBytes);
            auto cbStart = std::chrono::steady_clock::now();
            size_t chunkFreed = 0;
            {
                ForceTempOverflowGuard_ tempGuard;
                if (localBatchEvictCb) {
                    std::vector<::faiss::gpu::ChunkInfo> batch;
                    batch.reserve(selected.size());
                    for (const auto& ci : selected) {
                        ::faiss::gpu::ChunkInfo info;
                        info.chunkId = ci.chunkId;
                        info.baseAddr = reinterpret_cast<uintptr_t>(ci.base);
                        info.totalBytes = ci.size;
                        info.freeBytes = ci.freeBytes;
                        info.maxContiguousFreeBytes =
                                ci.maxContiguousFreeBytes;
                        batch.push_back(info);
                    }
                    chunkFreed = localBatchEvictCb(batch);
                } else {
                    for (const auto& ci : selected) {
                        chunkFreed += localEvictCb(ci.base, ci.size);
                    }
                }
            }
            auto cbEnd = std::chrono::steady_clock::now();
            callbackNs += elapsedNs_(cbStart, cbEnd);
            logicalFreed += chunkFreed;
            evictedChunks += selected.size();
            fprintf(stderr,
                "[FAISS chunkAwareEvict] batch freed %zu bytes\n",
                chunkFreed);

            finalFullyFreeBytes = snapshotChunks(candidates);
        }

        fprintf(stderr,
            "[FAISS chunkAwareEvict] total evicted %zu chunks, logical_freed %zu "
            "(fully-free %zu/%zu)\n",
            evictedChunks, logicalFreed,
            finalFullyFreeBytes, targetFullyFreeBytes);
        std::ostringstream fields;
        fields << "\"requested_bytes\":" << logicalNeeded
               << ",\"freed_bytes\":" << logicalFreed
               << ",\"logical_freed_bytes\":" << logicalFreed
               << ",\"target_fully_free_bytes\":" << targetFullyFreeBytes
               << ",\"initial_fully_free_bytes\":" << initialFullyFreeBytes
               << ",\"final_fully_free_bytes\":" << finalFullyFreeBytes
               << ",\"newly_free_chunk_bytes\":"
               << (finalFullyFreeBytes > initialFullyFreeBytes
                          ? finalFullyFreeBytes - initialFullyFreeBytes
                          : 0)
               << ",\"partial_chunks\":" << initialPartialChunks
               << ",\"final_partial_chunks\":" << candidates.size()
               << ",\"scored_chunks\":" << scoredChunksTotal
               << ",\"activation_skipped_chunks\":" << activationSkipped
               << ",\"evicted_chunks\":" << evictedChunks
               << ",\"selected_chunks\":" << selectedChunksTotal
               << ",\"selected_chunk_bytes\":" << selectedChunkBytesTotal
               << ",\"batch_mode\":"
               << (localBatchEvictCb ? "true" : "false")
               << ",\"batch_calls\":" << batchCalls
               << ",\"iterations\":" << iterations
               << ",\"stop_reason\":\"" << stopReason << "\""
               << ",\"snapshot_ms\":" << nsToMs_(snapshotNs)
               << ",\"activation_ms\":" << nsToMs_(activationNs)
               << ",\"sort_ms\":" << nsToMs_(sortNs)
               << ",\"callback_ms\":" << nsToMs_(callbackNs)
               << ",\"total_ms\":"
               << nsToMs_(elapsedNs_(
                          totalStart,
                          std::chrono::steady_clock::now()));
        writeScaleProfileEvent_(
                "cpp_pool", "chunk_aware_evict", device_, fields.str());
        return logicalFreed;
    }

    void hotColdSwap_(size_t availableBytes) {
        // No-op stub: strategy 3 (Defragmentation) is handled separately.
        // hotColdSwap_ for strategy 2 is implemented in pollLoop.
        fprintf(stderr,
            "[FAISS hotColdSwap] called with avail=%zu (stub — hot-cold swap "
            "is performed in pollLoop after SHRINK SUCCESS)\n",
            availableBytes);
    }

    void initSharedMemory() {
        std::string shmName = getShmName(device_);

        shmFd_ = shm_open(shmName.c_str(), O_CREAT | O_RDWR, 0666);
        if (shmFd_ < 0) {
            std::cerr << "Warning: Failed to open shared memory " << shmName
                      << ": " << strerror(errno) << "\n";
            return;
        }

        if (ftruncate(shmFd_, sizeof(ShmControlBlock)) < 0) {
            std::cerr << "Warning: Failed to resize shared memory: "
                      << strerror(errno) << "\n";
            close(shmFd_);
            shmFd_ = -1;
            return;
        }

        shmPtr_ = mmap(
                nullptr,
                sizeof(ShmControlBlock),
                PROT_READ | PROT_WRITE,
                MAP_SHARED,
                shmFd_,
                0);
        if (shmPtr_ == MAP_FAILED) {
            std::cerr << "Warning: Failed to mmap shared memory: "
                      << strerror(errno) << "\n";
            close(shmFd_);
            shmFd_ = -1;
            shmPtr_ = nullptr;
            return;
        }

        // Initialize control block using helper method
        auto* ctrl = static_cast<ShmControlBlock*>(shmPtr_);
        ctrl->init(device_);
        ctrl->actualSizeBytes = static_cast<int64_t>(totalSize_);
        ctrl->availableBytes = static_cast<int64_t>(getSizeAvailableLocked());
    }

    void cleanupSharedMemory() {
        if (shmPtr_ && shmPtr_ != MAP_FAILED) {
            munmap(shmPtr_, sizeof(ShmControlBlock));
            shmPtr_ = nullptr;
        }
        if (shmFd_ >= 0) {
            close(shmFd_);
            shmFd_ = -1;
        }
        // Unlink the SHM segment so /dev/shm is not polluted after shutdown.
        std::string shmName = getShmName(device_);
        shm_unlink(shmName.c_str());  // Ignore errors (may already be gone)
    }

    // NOTE: MemInfo SHM lifecycle: create Infuma-facing state segment.
    // The first 24 bytes match MEM_INFO_FIELDS; Faiss appends optional fields.
    void initMemInfoShm() {
        std::string shmName = getMemInfoShmName(device_);

        memInfoShmFd_ = shm_open(shmName.c_str(), O_CREAT | O_RDWR, 0666);
        if (memInfoShmFd_ < 0) {
            std::cerr << "Warning: Failed to open MemInfo SHM " << shmName
                      << ": " << strerror(errno) << "\n";
            return;
        }

        if (ftruncate(memInfoShmFd_, sizeof(MemInfoBlock)) < 0) {
            std::cerr << "Warning: Failed to resize MemInfo SHM: "
                      << strerror(errno) << "\n";
            close(memInfoShmFd_);
            memInfoShmFd_ = -1;
            return;
        }

        memInfoShmPtr_ = mmap(
                nullptr,
                sizeof(MemInfoBlock),
                PROT_READ | PROT_WRITE,
                MAP_SHARED,
                memInfoShmFd_,
                0);
        if (memInfoShmPtr_ == MAP_FAILED) {
            std::cerr << "Warning: Failed to mmap MemInfo SHM: "
                      << strerror(errno) << "\n";
            close(memInfoShmFd_);
            memInfoShmFd_ = -1;
            memInfoShmPtr_ = nullptr;
            return;
        }

        auto* mi = static_cast<MemInfoBlock*>(memInfoShmPtr_);
        // total_size is elastic IVF capacity. Fixed overhead includes temp,
        // pinned oversized lists, and persistent non-IVF device allocations.
        int64_t fixedBytes = static_cast<int64_t>(
                reservedBytes_ +
                pinnedOversizedBytes_.load(std::memory_order_acquire) +
                fixedDeviceBytes_.load(std::memory_order_acquire));
        int64_t pinnedBudget = static_cast<int64_t>(
                pinnedOversizedBytes_.load(std::memory_order_acquire));
        mi->init(
                static_cast<int64_t>(totalSize_),
                fixedBytes,
                pinnedBudget,
                static_cast<int64_t>(minChunkSize_));
        lastObservedBudget_ = static_cast<int64_t>(totalSize_);
    }

    void cleanupMemInfoShm() {
        if (memInfoShmPtr_ && memInfoShmPtr_ != MAP_FAILED) {
            munmap(memInfoShmPtr_, sizeof(MemInfoBlock));
            memInfoShmPtr_ = nullptr;
        }
        if (memInfoShmFd_ >= 0) {
            close(memInfoShmFd_);
            memInfoShmFd_ = -1;
        }
        // Unlink the MemInfo SHM segment on shutdown.
        std::string shmName = getMemInfoShmName(device_);
        shm_unlink(shmName.c_str());  // Ignore errors
    }

    // NOTE: Update MemInfo SHM usage fields after pool mutation.
    // Caller must hold mutex_ or call from within a locked context.
    //
    // INV-1: This function NEVER writes mi->total_size. total_size is single-
    // writer (Infuma); C++ side only initializes it in initMemInfoShm() and
    // observes it in pollLoop. used_size / prealloc_size remain C++-owned.
    //
    // MUB T-4: also mirror upperBound_ into mi->upper_bound_size (FAISS-owned
    // at offset 24, INV-MUB-4 semantics — 0 means "not yet published"). This
    // keeps the SHM view consistent with the atomic value pollLoop reads,
    // providing InfUMA a single authoritative source via mmap (no RPC).
    void updateMemInfoUsage() {
        if (!memInfoShmPtr_) return;
        auto* mi = static_cast<MemInfoBlock*>(memInfoShmPtr_);
        size_t avail = getSizeAvailableLocked();
        size_t used = totalSize_ - avail;
        mi->used_size = static_cast<int64_t>(used);
        mi->prealloc_size = static_cast<int64_t>(avail);
        mi->upper_bound_size = upperBound_.load(std::memory_order_acquire);
        mi->domain_min_size = static_cast<int64_t>(minChunkSize_);
        mi->domain_max_size = upperBound_.load(std::memory_order_acquire);
        mi->domain_quantum_size = static_cast<int64_t>(minChunkSize_);
        updateMemInfoDerivedFields_(mi);
        std::atomic_thread_fence(std::memory_order_release);
    }

    // NOTE: Publish budget-driven shrink/expand state to the
    // ShmControlBlock so Infuma can poll for terminal status.
    //
    // Protocol (INV-1b):
    //   - targetSizeBytes is the correlation key: written last under a release
    //     fence. Infuma reads targetSizeBytes first; only when it equals the
    //     requested budget does status/actual/available/errorMsg become valid.
    //   - status ∈ {Pending, Success, Partial, Failed}.
    //
    // INV-1c: do not clobber an in-flight explicit ResizeCommand response
    // (command != Nop means processCommand has staged a reply; skip our write
    // and retry on the next poll iteration). InfUMA's two paths must be used
    // exclusively per device.
    void writeBudgetCtrlStatus_(
            ResizeStatus status,
            int64_t targetBudget,
            int64_t actualPoolBudget,
            int64_t availablePool,
            const char* msg) {
        if (!shmPtr_) {
            return;
        }
        auto* ctrl = static_cast<ShmControlBlock*>(shmPtr_);
        // Skip if an explicit command response is in flight to avoid races.
        if (ctrl->command != static_cast<uint32_t>(ResizeCommand::Nop)) {
            return;
        }
        // Write all non-marker fields first, then the marker (targetSizeBytes)
        // last with a release fence so Infuma sees a consistent snapshot.
        ctrl->status = static_cast<uint32_t>(status);
        ctrl->actualSizeBytes = actualPoolBudget;
        ctrl->availableBytes = availablePool;
        ctrl->setErrorMsg(msg ? msg : "");
        std::atomic_thread_fence(std::memory_order_release);
        ctrl->targetSizeBytes = targetBudget;
        std::atomic_thread_fence(std::memory_order_release);
    }

    void startPollingThread() {
        if (!shmPtr_) {
            return; // IPC not initialized
        }

        stopPolling_.store(false, std::memory_order_release);
        pollingThread_ = std::thread([this]() { pollLoop(); });
    }

    void stopPollingThread() {
        stopPolling_.store(true, std::memory_order_release);
        if (pollingThread_.joinable()) {
            pollingThread_.join();
        }
    }

    void pollLoop() {
        if (!shmPtr_) {
            return;
        }

        auto* ctrl = static_cast<ShmControlBlock*>(shmPtr_);
        uint32_t lastVersion = 0;

        while (!stopPolling_.load(std::memory_order_acquire)) {
            uint32_t curVersion = ctrl->version;
            // Use a memory fence to ensure we see consistent data
            std::atomic_thread_fence(std::memory_order_acquire);

            if (curVersion != lastVersion && ctrl->command != 0) {
                lastVersion = curVersion;
                processCommand(ctrl);
            }

            // NOTE: Budget observation: detect Infuma total_size changes.
            // When Infuma writes a new budget to MemInfo SHM, map it to pool resize.
            // The SHM total_size is the *elastic budget* (pool-only, does NOT include
            // fixed_size), so rawBudget IS the pool target — no subtraction needed.
            if (memInfoShmPtr_) {
                auto* mi = static_cast<MemInfoBlock*>(memInfoShmPtr_);
                std::atomic_thread_fence(std::memory_order_acquire);

                // Post-expandAsync writeback: pollLoop owns the budget ctrl
                // correlation key. Publish terminal status when the pool grew
                // or when async expand reports failure/completion without a
                // size change (cudaMalloc failure / target became a no-op).
                //
                // INV-1: do NOT touch mi->total_size; that field is owned by
                // Infuma. Pool size is observable via mi->used_size +
                // mi->prealloc_size and via ctrl->actualSizeBytes.
                if (pendingExpandWriteback_) {
                    size_t curPool = getTotalSize();
                    AsyncExpandStatus expandStatus = getAsyncExpandStatus();
                    bool expandTerminal =
                            (curPool != pendingExpandPrevSize_) ||
                            expandStatus == AsyncExpandStatus::Completed ||
                            expandStatus == AsyncExpandStatus::Failed;
                    if (expandTerminal) {
                        ResizeResult asyncResult = getLastAsyncExpandResult();
                        std::lock_guard<std::mutex> lk(mutex_);
                        updateMemInfoUsage();
                        int64_t actualBudget = static_cast<int64_t>(
                                totalSize_);
                        bool expandFailed =
                                expandStatus == AsyncExpandStatus::Failed;
                        bool expandClamped =
                                !expandFailed &&
                                (pendingExpandRequestedBudget_ > actualBudget);
                        writeBudgetCtrlStatus_(
                                expandFailed
                                    ? ResizeStatus::Failed
                                    : expandClamped
                                    ? ResizeStatus::Partial
                                    : ResizeStatus::Success,
                                pendingExpandRequestedBudget_,
                                actualBudget,
                                static_cast<int64_t>(getSizeAvailableLocked()),
                                expandFailed
                                    ? (asyncResult.errorMsg.empty()
                                            ? "budget expand failed"
                                            : asyncResult.errorMsg.c_str())
                                    : expandClamped
                                    ? "budget clamped at expand upper bound"
                                    : "budget expand success");
                        pendingExpandWriteback_ = false;
                        fprintf(stderr,
                            "[FAISS pollLoop] EXPAND %s: poolSize=%zu "
                            "(%.2f GB), ctrl actual=%ld%s\n",
                            expandFailed ? "failed" : "done",
                            totalSize_, totalSize_ / (1024.0*1024*1024),
                            (long)actualBudget,
                            expandClamped ? " (clamped)" : "");
                        std::ostringstream fields;
                        fields << "\"op\":\"expand\""
                               << ",\"requested_budget_bytes\":"
                               << pendingExpandRequestedBudget_
                               << ",\"actual_size_bytes\":" << actualBudget
                               << ",\"available_bytes\":"
                               << getSizeAvailableLocked()
                               << ",\"status\":\""
                               << (expandFailed ? "failed" :
                                   (expandClamped ? "partial" : "success"))
                               << "\""
                               << ",\"clamped\":"
                               << (expandClamped ? "true" : "false")
                               << ",\"total_ms\":"
                               << nsToMs_(scaleProfileSteadyNs_() -
                                          pendingExpandStartNs_);
                        if (expandFailed && !asyncResult.errorMsg.empty()) {
                            fields << ",\"error\":\""
                                   << jsonEscape_(asyncResult.errorMsg) << "\"";
                        }
                        writeScaleProfileEvent_(
                                "cpp_pool",
                                "poll_budget_expand_done",
                                device_,
                                fields.str());
                    }
                }

                int64_t rawBudget = mi->total_size;

                // INV-1b: do NOT pre-commit lastObservedBudget_ here. Commit
                // only on terminal/in-flight transitions so that deferred or
                // mid-retry shrinks naturally re-enter on the next poll.
                if (rawBudget != lastObservedBudget_ && rawBudget >= 0) {
                    // NOTE: Budget semantic unification (2025-05):
                    // total_size in SHM is now the *elastic budget* (pool-only).
                    // rawBudget IS the pool target — no subtraction needed.
                    // Fixed overhead (temp + pinned oversized lists +
                    // persistent non-IVF device data) is tracked separately
                    // in fixed_size (offset 32).
                    size_t poolTarget = static_cast<size_t>(rawBudget);
                    size_t currentTotal = getTotalSize();
                    auto budgetDecisionStartNs = scaleProfileSteadyNs_();
                    fprintf(stderr,
                        "[FAISS pollLoop] Budget change detected: "
                        "elasticBudget=%ld (%.2f GB), "
                        "poolTarget=%zu (%.2f GB), currentTotal=%zu (%.2f GB)\n",
                        (long)rawBudget, rawBudget / (1024.0*1024*1024),
                        poolTarget, poolTarget / (1024.0*1024*1024),
                        currentTotal, currentTotal / (1024.0*1024*1024));

                    // NOTE: MUB T-5 — expand upper bound clamp.
                    // upperBound is now elastic-only (pool-only, INV-MUB-4),
                    // so it directly caps poolTarget with no subtraction.
                    // Clamp does NOT touch the shrink path (poolTarget <
                    // currentTotal) — shrink is always allowed down to
                    // used_bytes (INV-MUB-7).
                    //
                    // expandClampActive flag is read later by:
                    //   1. the expand Pending-message variant (clamp vs normal)
                    //   2. the Success path (Partial instead) — via writeback
                    //      comparing pendingExpandRequestedBudget_ > actual
                    //   3. the no-op (poolTarget == currentTotal) branch, to
                    //      emit Partial when pool is already at MUB
                    //   4. INV-MUB-3: lastObservedBudget_ is NOT advanced in
                    //      clamp branches, so changes to upperBound_ (via
                    //      reinit or new MUB publication) re-enter the
                    //      decision automatically.
                    int64_t upperBound = upperBound_.load(std::memory_order_acquire);
                    bool expandClampActive = false;
                    if (upperBound > 0 && rawBudget > upperBound &&
                        poolTarget > currentTotal) {
                        // upperBound is elastic-only (pool-only). Direct clamp.
                        size_t clampedPoolTarget =
                                static_cast<size_t>(upperBound);
                        fprintf(stderr,
                            "[FAISS pollLoop] EXPAND CLAMPED: elasticBudget=%ld "
                            "(%.2f GB) > elasticUpperBound=%ld (%.2f GB); "
                            "poolTarget %zu (%.2f GB) -> %zu (%.2f GB)\n",
                            (long)rawBudget, rawBudget / (1024.0*1024*1024),
                            (long)upperBound, upperBound / (1024.0*1024*1024),
                            poolTarget, poolTarget / (1024.0*1024*1024),
                            clampedPoolTarget,
                            clampedPoolTarget / (1024.0*1024*1024));
                        poolTarget = clampedPoolTarget;
                        expandClampActive = true;
                    }

                    {
                        std::ostringstream fields;
                        const char* op = poolTarget > currentTotal
                                ? "expand"
                                : (poolTarget < currentTotal ? "shrink" : "noop");
                        fields << "\"op\":\"" << op << "\""
                               << ",\"raw_budget_bytes\":" << rawBudget
                               << ",\"pool_target_bytes\":" << poolTarget
                               << ",\"current_total_bytes\":" << currentTotal
                               << ",\"upper_bound_bytes\":" << upperBound
                               << ",\"clamped\":"
                               << (expandClampActive ? "true" : "false");
                        writeScaleProfileEvent_(
                                "cpp_pool",
                                "poll_budget_detected",
                                device_,
                                fields.str());
                    }

                    if (poolTarget > currentTotal) {
                        if (pendingExpandWriteback_ || hasAsyncExpandPending()) {
                            writeBudgetCtrlStatus_(
                                    ResizeStatus::Pending,
                                    rawBudget,
                                    static_cast<int64_t>(currentTotal),
                                    static_cast<int64_t>(getSizeAvailable()),
                                    "budget expand pending: previous expand in flight");
                            std::this_thread::sleep_for(
                                    std::chrono::milliseconds(kIPCPollIntervalMs));
                            continue;
                        }

                        // Budget increased: kick off async expand and mark
                        // in flight. Async thread + pendingExpandWriteback_
                        // block above will publish the terminal status.
                        fprintf(stderr,
                            "[FAISS pollLoop] EXPAND: %zu -> %zu%s\n",
                            currentTotal, poolTarget,
                            expandClampActive ? " (clamped at MUB)" : "");
                        // INV-MUB-3 (T-5): when clamp is active, do NOT
                        // advance lastObservedBudget_. This guarantees that
                        // a subsequent change to upperBound_ (e.g., reinit
                        // published a larger MUB) re-enters the decision
                        // next poll even if Infuma hasn't rewritten total_size.
                        if (!expandClampActive) {
                            lastObservedBudget_ = rawBudget;
                        }
                        pendingExpandPrevSize_ = currentTotal;
                        pendingExpandRequestedBudget_ = rawBudget;
                        pendingExpandStartNs_ = budgetDecisionStartNs;
                        pendingExpandWriteback_ = true;
                        writeBudgetCtrlStatus_(
                                ResizeStatus::Pending,
                                rawBudget,
                                static_cast<int64_t>(currentTotal),
                                static_cast<int64_t>(getSizeAvailable()),
                                expandClampActive
                                    ? "budget clamped at expand upper bound (pending)"
                                    : "budget expand pending");
                        expandAsync(poolTarget, false);
                    } else if (poolTarget < currentTotal) {
                        // Budget decreased: shrink pool (triggers eviction callback)
                        fprintf(stderr,
                            "[FAISS pollLoop] SHRINK: %zu (%.2f GB) -> %zu (%.2f GB)\n",
                            currentTotal, currentTotal / (1024.0*1024*1024),
                            poolTarget, poolTarget / (1024.0*1024*1024));
                        auto shrinkOpStartNs = scaleProfileSteadyNs_();
                        auto shrinkResult = shrink(poolTarget);
                        {
                            std::lock_guard<std::mutex> lk(mutex_);
                            int64_t actualBudget = static_cast<int64_t>(
                                    totalSize_);
                            int64_t availBudget = static_cast<int64_t>(
                                    getSizeAvailableLocked());
                            if (shrinkResult.isSuccess() || shrinkResult.isPartial()) {
                                updateMemInfoUsage();
                                lastObservedBudget_ = rawBudget;
                                shrinkRetryCount_ = 0;  // success: reset counter
                                ResizeStatus reportStatus =
                                        shrinkResult.isPartial()
                                        ? ResizeStatus::Partial
                                        : ResizeStatus::Success;
                                std::string msg =
                                        shrinkResult.isPartial()
                                        ? std::string("budget shrink partial: ")
                                                  + shrinkResult.errorMsg
                                        : std::string("budget shrink success");
                                writeBudgetCtrlStatus_(
                                        reportStatus,
                                        rawBudget,
                                        actualBudget,
                                        availBudget,
                                        msg.c_str());
                                if (shrinkResult.isPartial()) {
                                    fprintf(stderr,
                                        "[FAISS pollLoop] SHRINK PARTIAL (accepted): "
                                        "poolSize=%zu (%.2f GB), ctrl actual=%ld, "
                                        "msg=%s\n",
                                        totalSize_, totalSize_ / (1024.0*1024*1024),
                                        (long)actualBudget,
                                        shrinkResult.errorMsg.c_str());
                                } else {
                                    fprintf(stderr,
                                        "[FAISS pollLoop] SHRINK SUCCESS: "
                                        "poolSize=%zu (%.2f GB), ctrl actual=%ld\n",
                                        totalSize_, totalSize_ / (1024.0*1024*1024),
                                        (long)actualBudget);
                                }
                            } else {
                                // NOTE: Limit retry attempts to prevent
                                // infinite loop when shrink keeps failing.
                                shrinkRetryCount_++;
                                if (shrinkRetryCount_ >= kMaxShrinkRetries) {
                                    // Abandon: publish Failed status. INV-1
                                    // forbids touching mi->total_size here.
                                    // Infuma reads ctrl status to learn the
                                    // outcome.
                                    updateMemInfoUsage();
                                    lastObservedBudget_ = rawBudget;
                                    char abandonMsg[128];
                                    snprintf(abandonMsg, sizeof(abandonMsg),
                                        "abandoned after %d retries; pool=%lld",
                                        kMaxShrinkRetries,
                                        (long long)actualBudget);
                                    writeBudgetCtrlStatus_(
                                            ResizeStatus::Failed,
                                            rawBudget,
                                            actualBudget,
                                            availBudget,
                                            abandonMsg);
                                    shrinkRetryCount_ = 0;
                                    size_t curUsed = totalSize_ - getSizeAvailableLocked();
                                    fprintf(stderr,
                                        "[FAISS pollLoop] SHRINK ABANDONED after %d retries. "
                                        "ctrl actual=%ld (pool=%zu, used=%zu).\n",
                                        kMaxShrinkRetries, (long)actualBudget,
                                        totalSize_, curUsed);
                                } else {
                                    // Retry on next poll. Don't commit
                                    // lastObservedBudget_ so the budget will
                                    // be re-detected.
                                    updateMemInfoUsage();
                                    char retryMsg[128];
                                    snprintf(retryMsg, sizeof(retryMsg),
                                        "shrink retry %d/%d: %s",
                                        shrinkRetryCount_, kMaxShrinkRetries,
                                        shrinkResult.errorMsg.c_str());
                                    writeBudgetCtrlStatus_(
                                            ResizeStatus::Pending,
                                            rawBudget,
                                            actualBudget,
                                            availBudget,
                                            retryMsg);
                                    size_t curUsed = totalSize_ - getSizeAvailableLocked();
                                    fprintf(stderr,
                                        "[FAISS pollLoop] SHRINK FAILED: retry %d/%d, "
                                        "status=%d, poolSize=%zu (%.2f GB), used=%zu (%.2f GB), "
                                        "available=%zu, msg=%s\n",
                                        shrinkRetryCount_, kMaxShrinkRetries,
                                        static_cast<int>(shrinkResult.status),
                                        totalSize_, totalSize_ / (1024.0*1024*1024),
                                        curUsed, curUsed / (1024.0*1024*1024),
                                        getSizeAvailableLocked(),
                                        shrinkResult.errorMsg.c_str());
                                }
                            }
                            std::atomic_thread_fence(std::memory_order_release);
                            std::ostringstream fields;
                            fields << "\"op\":\"shrink\""
                                   << ",\"requested_budget_bytes\":"
                                   << rawBudget
                                   << ",\"pool_target_bytes\":" << poolTarget
                                   << ",\"actual_size_bytes\":"
                                   << actualBudget
                                   << ",\"available_bytes\":" << availBudget
                                   << ",\"status\":\""
                                   << resizeStatusName_(shrinkResult.status)
                                   << "\""
                                   << ",\"retry_count\":"
                                   << shrinkRetryCount_
                                   << ",\"total_ms\":"
                                   << nsToMs_(scaleProfileSteadyNs_() -
                                              shrinkOpStartNs);
                            if (!shrinkResult.errorMsg.empty()) {
                                fields << ",\"error\":\""
                                       << jsonEscape_(shrinkResult.errorMsg)
                                       << "\"";
                            }
                            writeScaleProfileEvent_(
                                    "cpp_pool",
                                    "poll_budget_shrink_done",
                                    device_,
                                    fields.str());
                        }
                    } else {
                        // poolTarget == currentTotal (no-op shrink/expand).
                        //
                        // MUB T-5: if we arrived here via clamp (Infuma asked
                        // for more than MUB, but MUB-reservedBytes happens to
                        // equal the current pool size), pool is already at
                        // the upper bound. Report Partial so Infuma sees the
                        // clamp outcome, and do NOT advance lastObservedBudget_
                        // (INV-MUB-3) — a later change in upperBound_ or
                        // rawBudget must re-enter this block.
                        std::lock_guard<std::mutex> lk(mutex_);
                        if (expandClampActive) {
                            writeBudgetCtrlStatus_(
                                    ResizeStatus::Partial,
                                    rawBudget,
                                    static_cast<int64_t>(totalSize_),
                                    static_cast<int64_t>(getSizeAvailableLocked()),
                                    "budget clamped at expand upper bound");
                            std::ostringstream fields;
                            fields << "\"op\":\"noop\""
                                   << ",\"requested_budget_bytes\":"
                                   << rawBudget
                                   << ",\"actual_size_bytes\":" << totalSize_
                                   << ",\"available_bytes\":"
                                   << getSizeAvailableLocked()
                                   << ",\"status\":\"partial\""
                                   << ",\"clamped\":true";
                            writeScaleProfileEvent_(
                                    "cpp_pool",
                                    "poll_budget_noop",
                                    device_,
                                    fields.str());
                        } else {
                            lastObservedBudget_ = rawBudget;
                            writeBudgetCtrlStatus_(
                                    ResizeStatus::Success,
                                    rawBudget,
                                    static_cast<int64_t>(totalSize_),
                                    static_cast<int64_t>(getSizeAvailableLocked()),
                                    "budget no-op (already at target)");
                            std::ostringstream fields;
                            fields << "\"op\":\"noop\""
                                   << ",\"requested_budget_bytes\":"
                                   << rawBudget
                                   << ",\"actual_size_bytes\":" << totalSize_
                                   << ",\"available_bytes\":"
                                   << getSizeAvailableLocked()
                                   << ",\"status\":\"success\""
                                   << ",\"clamped\":false";
                            writeScaleProfileEvent_(
                                    "cpp_pool",
                                    "poll_budget_noop",
                                    device_,
                                    fields.str());
                        }
                    }
                } else if (rawBudget == lastObservedBudget_ && rawBudget >= 0 &&
                           ctrl->targetSizeBytes == 0 &&
                           ctrl->status ==
                                   static_cast<uint32_t>(
                                           ResizeStatus::Pending)) {
                    // INV-1d: courtesy publish for re-issued same-value budget.
                    //
                    // When InfUMA's first set_budget call after startup happens
                    // to match the value the pool was launched at (e.g. pool=
                    // 10GB, set_budget(10GB)), rawBudget == lastObservedBudget_
                    // and the main change-detect branch above short-circuits,
                    // leaving the ShmControlBlock in its memset(0) initial
                    // state (targetSizeBytes=0, status=Pending). InfUMA's
                    // Python side then polls for target_size_bytes ==
                    // requested_budget && status terminal -- which never
                    // happens, so set_budget times out at ~2s and rolls back.
                    //
                    // Detect "ctrl never published" via targetSizeBytes == 0
                    // AND status == Pending (both are memset zeros), and
                    // publish a Success carrying the current pool capacity.
                    // Subsequent same-value re-issues are handled by the
                    // Python connector noticing target_size_bytes == requested
                    // && status terminal on the very first poll, so this
                    // branch only fires at most once per device lifetime.
                    //
                    // Do NOT advance lastObservedBudget_ here -- the main
                    // branch's invariant is "advance only on a real change".
                    // Idempotence comes from the ctrl->targetSizeBytes != 0
                    // post-condition this branch establishes.
                    std::lock_guard<std::mutex> lk(mutex_);
                    updateMemInfoUsage();
                    int64_t actualBudget = static_cast<int64_t>(totalSize_);
                    int64_t availableBudget =
                            static_cast<int64_t>(getSizeAvailableLocked());
                    writeBudgetCtrlStatus_(
                            ResizeStatus::Success,
                            rawBudget,
                            actualBudget,
                            availableBudget,
                            "budget already at target "
                            "(pool launched at this value)");
                    fprintf(stderr,
                        "[FAISS pollLoop] COURTESY PUBLISH: rawBudget==lastObs"
                        "=%ld (%.2f GB), ctrl was memset(0); publishing Success"
                        " so InfUMA convergence loop sees terminal state\n",
                        (long)rawBudget, rawBudget / (1024.0*1024*1024));
                    std::ostringstream fields;
                    fields << "\"op\":\"courtesy_publish\""
                           << ",\"requested_budget_bytes\":" << rawBudget
                           << ",\"actual_size_bytes\":" << actualBudget
                           << ",\"available_bytes\":" << availableBudget
                           << ",\"status\":\"success\""
                           << ",\"reason\":\"ctrl_initial_state\"";
                    writeScaleProfileEvent_(
                            "cpp_pool",
                            "poll_budget_courtesy_publish",
                            device_,
                            fields.str());
                }
            }

            std::this_thread::sleep_for(
                    std::chrono::milliseconds(kIPCPollIntervalMs));
        }
    }

    void processCommand(ShmControlBlock* ctrl) {
        auto commandStart = std::chrono::steady_clock::now();
        auto cmd = static_cast<ResizeCommand>(ctrl->command);
        ResizeResult result;

        switch (cmd) {
            case ResizeCommand::ExpandTo: {
                // Use async expansion for expand commands
                size_t targetSize = static_cast<size_t>(ctrl->targetSizeBytes);
                size_t currentSize = getTotalSize();
                
                if (targetSize > currentSize) {
                    // Submit async expand request
                    expandAsync(targetSize);
                    
                    // Return immediately with pending status
                    result.status = ResizeStatus::Pending;
                    result.actualSize = currentSize;
                    result.availableSize = getSizeAvailable();
                    result.errorMsg = "Async expansion submitted";
                } else {
                    // No expansion needed
                    result = query();
                }
                break;
            }
            case ResizeCommand::ShrinkTo:
                result = shrink(static_cast<size_t>(ctrl->targetSizeBytes));
                break;
            case ResizeCommand::Query: {
                result = query();
                // Also include async expand status in the response
                auto asyncStatus = getAsyncExpandStatus();
                if (asyncStatus == AsyncExpandStatus::InProgress ||
                    asyncStatus == AsyncExpandStatus::Pending) {
                    result.errorMsg = "Async expansion in progress";
                }
                break;
            }
            case ResizeCommand::ExpandBy: {
                // Use async expansion for expand-by commands
                size_t currentSize = getTotalSize();
                size_t targetSize = currentSize + static_cast<size_t>(ctrl->deltaBytes);
                
                expandAsync(targetSize);
                
                result.status = ResizeStatus::Pending;
                result.actualSize = currentSize;
                result.availableSize = getSizeAvailable();
                result.errorMsg = "Async expansion submitted";
                break;
            }
            case ResizeCommand::Nop:
            default:
                return;
        }

        // Write response
        ctrl->status = static_cast<uint32_t>(result.status);
        ctrl->actualSizeBytes = static_cast<int64_t>(result.actualSize);
        ctrl->availableBytes = static_cast<int64_t>(result.availableSize);
        ctrl->setErrorMsg(result.errorMsg);

        // Memory fence before clearing command
        std::atomic_thread_fence(std::memory_order_release);

        // Clear command to signal completion
        ctrl->command = static_cast<uint32_t>(ResizeCommand::Nop);

        std::ostringstream fields;
        fields << "\"command\":\"" << resizeCommandName_(cmd) << "\""
               << ",\"target_bytes\":" << ctrl->targetSizeBytes
               << ",\"delta_bytes\":" << ctrl->deltaBytes
               << ",\"actual_size_bytes\":" << result.actualSize
               << ",\"available_bytes\":" << result.availableSize
               << ",\"status\":\"" << resizeStatusName_(result.status) << "\""
               << ",\"total_ms\":"
               << nsToMs_(elapsedNs_(
                          commandStart,
                          std::chrono::steady_clock::now()));
        if (!result.errorMsg.empty()) {
            fields << ",\"error\":\"" << jsonEscape_(result.errorMsg) << "\"";
        }
        writeScaleProfileEvent_(
                "cpp_pool", "process_command", device_, fields.str());
    }

    void startAsyncExpandThread() {
        stopAsyncExpand_.store(false, std::memory_order_release);
        asyncExpandThread_ = std::thread([this]() { asyncExpandLoop(); });
    }

    void stopAsyncExpandThread() {
        stopAsyncExpand_.store(true, std::memory_order_release);
        asyncExpandCv_.notify_all();
        if (asyncExpandThread_.joinable()) {
            asyncExpandThread_.join();
        }
    }

    void asyncExpandLoop() {
        while (!stopAsyncExpand_.load(std::memory_order_acquire)) {
            AsyncExpandRequest req;
            bool hasRequest = false;
            
            {
                std::unique_lock<std::mutex> lock(asyncMutex_);
                
                // Wait for a request or stop signal
                asyncExpandCv_.wait_for(
                    lock,
                    std::chrono::milliseconds(kAsyncExpandCheckIntervalMs),
                    [this]() {
                        return !asyncExpandQueue_.empty() || 
                               stopAsyncExpand_.load(std::memory_order_acquire);
                    });
                
                if (stopAsyncExpand_.load(std::memory_order_acquire)) {
                    break;
                }
                
                if (!asyncExpandQueue_.empty()) {
                    req = asyncExpandQueue_.front();
                    asyncExpandQueue_.pop();
                    hasRequest = true;
                    asyncExpandStatus_.store(AsyncExpandStatus::InProgress, std::memory_order_release);
                }
            }
            
            if (hasRequest) {
                auto expandStart = std::chrono::steady_clock::now();
                uint64_t queueWaitNs = static_cast<uint64_t>(
                        std::chrono::duration_cast<std::chrono::nanoseconds>(
                                expandStart - req.timestamp)
                                .count());
                // Perform the expansion using non-blocking method
                // This doesn't hold mutex_ during cudaMalloc, allowing other
                // allocations to continue using existing pool memory
                ResizeResult result = expandNonBlocking(req.targetSize);
                auto expandEnd = std::chrono::steady_clock::now();
                
                // Update status and result
                {
                    std::lock_guard<std::mutex> lock(asyncMutex_);
                    lastAsyncExpandResult_ = result;
                    
                    if (result.isSuccess()) {
                        asyncExpandStatus_.store(AsyncExpandStatus::Completed, std::memory_order_release);
                    } else {
                        asyncExpandStatus_.store(AsyncExpandStatus::Failed, std::memory_order_release);
                    }
                }
                
                if (req.publishCtrl && shmPtr_) {
                    auto* ctrl = static_cast<ShmControlBlock*>(shmPtr_);
                    ctrl->actualSizeBytes =
                            static_cast<int64_t>(result.actualSize);
                    ctrl->availableBytes =
                            static_cast<int64_t>(result.availableSize);
                    ctrl->status = static_cast<uint32_t>(result.status);
                    std::atomic_thread_fence(std::memory_order_release);
                }
                std::ostringstream fields;
                fields << "\"request_id\":" << req.requestId
                       << ",\"target_bytes\":" << req.targetSize
                       << ",\"actual_size_bytes\":" << result.actualSize
                       << ",\"available_bytes\":" << result.availableSize
                       << ",\"status\":\""
                       << resizeStatusName_(result.status) << "\""
                       << ",\"queue_wait_ms\":" << nsToMs_(queueWaitNs)
                       << ",\"expand_ms\":"
                       << nsToMs_(elapsedNs_(expandStart, expandEnd))
                       << ",\"total_since_submit_ms\":"
                       << nsToMs_(static_cast<uint64_t>(
                                  std::chrono::duration_cast<
                                          std::chrono::nanoseconds>(
                                          expandEnd - req.timestamp)
                                          .count()))
                       << ",\"publish_ctrl\":"
                       << (req.publishCtrl ? "true" : "false");
                if (!result.errorMsg.empty()) {
                    fields << ",\"error\":\""
                           << jsonEscape_(result.errorMsg) << "\"";
                }
                writeScaleProfileEvent_(
                        "cpp_pool", "async_expand_done", device_, fields.str());
            }
        }
    }

   private:
    int device_;
    mutable std::mutex mutex_;
    std::vector<std::unique_ptr<MemoryChunk>> chunks_;
    size_t totalSize_;
    // Budget/backing quantum and fresh expansion allocation granularity. The
    // default 64/256 MiB split reduces cudaMalloc/cudaFree calls without making
    // the retained hot extent coarser. Explicit overrides keep both identical.
    size_t minChunkSize_;
    size_t expansionChunkSize_;
    /// Bytes reserved outside the pool (e.g. TemporaryMemoryBuffer) but counted
    /// in the total budget Infuma writes to SHM.  pollLoop subtracts this from
    /// the SHM budget before comparing with pool totalSize_.
    size_t reservedBytes_;

    /// Bytes outside the elastic IVF pool. Both counters are atomic because
    /// allocMemory/deallocMemory update them outside the pool mutex.
    std::atomic<size_t> pinnedOversizedBytes_{0};
    /// Persistent non-IVF device data (quantizer, flat data, metadata). Keeping
    /// it out of the pool makes every elastic chunk reclaimable at Budget=0.
    std::atomic<size_t> fixedDeviceBytes_{0};
    int nextChunkId_;
    // Chunks with id below this boundary are the retained backing extent;
    // chunks at/above it were added by the most recent successful expansion.
    // Protected by mutex_.
    int latestExpansionFirstChunkId_;

    // IPC shared memory
    int shmFd_;
    void* shmPtr_;
    std::atomic<bool> stopPolling_;
    std::thread pollingThread_;

    // NOTE: MemInfo SHM for Infuma budget interface
    int memInfoShmFd_;
    void* memInfoShmPtr_;          // -> MemInfoBlock in shared memory
    int64_t lastObservedBudget_;   // tracks Infuma's elastic budget (SHM total_size)
    bool pendingExpandWriteback_ = false;  // true after expandAsync until writeback
    size_t pendingExpandPrevSize_ = 0;     // pool size before the pending expand
    int64_t pendingExpandRequestedBudget_ = 0; // Infuma rawBudget for pending expand (used as ctrl correlation key)
    uint64_t pendingExpandStartNs_ = 0;    // steady-clock start for budget expand latency

    // Async expansion support
    mutable std::mutex asyncMutex_;
    std::condition_variable asyncExpandCv_;
    std::queue<AsyncExpandRequest> asyncExpandQueue_;
    std::thread asyncExpandThread_;
    std::atomic<bool> stopAsyncExpand_;
    uint64_t nextAsyncRequestId_;
    std::atomic<AsyncExpandStatus> asyncExpandStatus_;
    ResizeResult lastAsyncExpandResult_;

    // NOTE: Callbacks for pool resize coupling with IVF eviction/fetch
    // Protected by callbackMutex_; invoked without pool mutex_ held to avoid deadlock
    mutable std::mutex callbackMutex_;
    PoolEvictionCallback evictionCb_;
    PoolFetchCallback fetchCb_;
    PoolChunkActivationCallback chunkActivationCb_;
    PoolChunkActivationBatchCallback chunkActivationBatchCb_;
    PoolChunkEvictionCallback chunkEvictionCb_;
    PoolChunkEvictionBatchCallback chunkEvictionBatchCb_;
    ShrinkStrategy shrinkStrategy_;

    // Shrink barrier published by shrink() before chunk-aware eviction starts.
    // Search callers wait on this so a pending shrink drains the current batch
    // and is not starved by newly admitted searches.
    std::atomic<bool> shrinkBarrierActive_{false};
    std::atomic<uint64_t> shrinkBarrierEpoch_{0};
    std::atomic<int64_t> shrinkBarrierTargetBytes_{-1};
    std::mutex shrinkBarrierMutex_;
    std::condition_variable shrinkBarrierCv_;

    // NOTE: Shrink retry counter to prevent infinite retry loops
    // when shrink fails because chunks still hold IVF data.
    int shrinkRetryCount_ = 0;
    static constexpr int kMaxShrinkRetries = 3;

    // NOTE: MUB T-3 — per-pool expand upper bound, elastic-only
    // (pool bytes, does NOT include reservedBytes_/fixed_size). Matches
    // MemInfo.upper_bound_size contract. 0 means "not published" (INV-MUB-4)
    // and pollLoop's clamp is inactive. Written by setExpandUpperBound() with
    // memory_order_release; read by pollLoop (T-5) with memory_order_acquire.
    // No pool-mutex held on either side — hot-read, cold-write control field.
    std::atomic<int64_t> upperBound_{0};

};

//
// StandardGpuResourcesImpl
//

StandardGpuResourcesImpl::StandardGpuResourcesImpl()
        :
#if defined USE_NVIDIA_CUVS
          mmr_(new rmm::mr::managed_memory_resource),
          pmr_(new rmm::mr::pinned_memory_resource),
#endif
          pinnedMemAlloc_(nullptr),
          pinnedMemAllocSize_(0),
          // let the adjustment function determine the memory size for us by
          // passing in a huge value that will then be adjusted
          tempMemSize_(getDefaultTempMemForGPU(
                  -1,
                  std::numeric_limits<size_t>::max())),
          deviceMemSize_(0),
          poolEnabled_(false),
          pinnedMemSize_(kDefaultPinnedMemoryAllocation),
          allocLogging_(false),
          poolMinChunkSizeOverride_(0) {
}

StandardGpuResourcesImpl::~StandardGpuResourcesImpl() {
    // The temporary memory allocator has allocated memory through us, so clean
    // that up before we finish fully de-initializing ourselves
    tempMemory_.clear();

    // Make sure all allocations have been freed
    bool allocError = false;

    for (auto& entry : allocs_) {
        auto& map = entry.second;

        if (!map.empty()) {
            std::cerr
                    << "StandardGpuResources destroyed with allocations outstanding:\n"
                    << "Device " << entry.first
                    << " outstanding allocations:\n";
            std::cerr << allocsToString(map);
            allocError = true;
        }
    }

    FAISS_ASSERT_MSG(
            !allocError, "GPU memory allocations not properly cleaned up");

    preallocPools_.clear();

#if defined USE_NVIDIA_CUVS
    raftHandles_.clear();
#endif

    for (auto& entry : defaultStreams_) {
        DeviceScope scope(entry.first);

        // We created these streams, so are responsible for destroying them
        CUDA_VERIFY(cudaStreamDestroy(entry.second));
    }

    for (auto& entry : alternateStreams_) {
        DeviceScope scope(entry.first);

        for (auto stream : entry.second) {
            CUDA_VERIFY(cudaStreamDestroy(stream));
        }
    }

    for (auto& entry : asyncCopyStreams_) {
        DeviceScope scope(entry.first);

        CUDA_VERIFY(cudaStreamDestroy(entry.second));
    }

    for (auto& entry : blasHandles_) {
        DeviceScope scope(entry.first);

        auto blasStatus = cublasDestroy(entry.second);
        FAISS_ASSERT(blasStatus == CUBLAS_STATUS_SUCCESS);
    }

    if (pinnedMemAlloc_) {
#if defined USE_NVIDIA_CUVS
        pmr_->deallocate(pinnedMemAlloc_, pinnedMemAllocSize_);
#else
        auto err = cudaFreeHost(pinnedMemAlloc_);
        FAISS_ASSERT_FMT(
                err == cudaSuccess,
                "Failed to cudaFreeHost pointer %p (error %d %s)",
                pinnedMemAlloc_,
                (int)err,
                cudaGetErrorString(err));
#endif
    }
}

size_t StandardGpuResourcesImpl::getDefaultTempMemForGPU(
        int device,
        size_t requested) {
    auto totalMem = device != -1 ? getDeviceProperties(device).totalGlobalMem
                                 : std::numeric_limits<size_t>::max();

    // NOTE: Proportional formula: min(kMaxTempMem, max(kMinTempMem, total * 5%))
    // Replaces old 3-tier logic (512 MiB / 1 GiB / 1.5 GiB) that wasted space on small GPUs.
    size_t proportional = static_cast<size_t>(
            static_cast<double>(totalMem) * kTempMemFraction);
    size_t autoDefault = std::min(kMaxTempMem,
                                  std::max(kMinTempMem, proportional));

    // Honor user-requested values that are below the proportional ceiling;
    // values above it are capped to avoid over-reserving on small GPUs.
    return std::min(requested, autoDefault);
}

/// Does the given GPU support bfloat16?
bool StandardGpuResourcesImpl::supportsBFloat16(int device) {
    initializeForDevice(device);
    auto& prop = getDeviceProperties(device);
    return prop.major >= 8;
}

void StandardGpuResourcesImpl::noTempMemory() {
    setTempMemory(0);
}

void StandardGpuResourcesImpl::setTempMemory(size_t size) {
    if (tempMemSize_ != size) {
        // adjust based on general limits
        tempMemSize_ = getDefaultTempMemForGPU(-1, size);

        // We need to re-initialize memory resources for all current devices
        // that have been initialized. This should be safe to do, even if we are
        // currently running work, because the cudaFree call that this implies
        // will force-synchronize all GPUs with the CPU
        for (auto& p : tempMemory_) {
            int device = p.first;
            // Free the existing memory first
            p.second.reset();

            // Allocate new
            p.second = std::make_unique<StackDeviceMemory>(
                    this,
                    p.first,
                    // adjust for this specific device
                    getDefaultTempMemForGPU(device, tempMemSize_));
        }
    }
}

void StandardGpuResourcesImpl::setDeviceMemoryReservation(size_t size) {
    // Should not call this after devices have been initialized
    FAISS_ASSERT(defaultStreams_.size() == 0);
    FAISS_ASSERT(preallocPools_.empty());

    deviceMemSize_ = size;
    poolEnabled_ = true;
}

void StandardGpuResourcesImpl::setPoolMinChunkSize(size_t bytes) {
    // INV-HET-SC-1: must be called before pool init. Late calls after any
    // pool has been constructed are treated as user error (the pool has
    // already captured minChunkSize_ in its ctor and cannot be resized).
    FAISS_ASSERT(preallocPools_.empty());
    poolMinChunkSizeOverride_ = bytes;
}

void StandardGpuResourcesImpl::setPinnedMemory(size_t size) {
    // Should not call this after devices have been initialized
    FAISS_ASSERT(defaultStreams_.size() == 0);
    FAISS_ASSERT(!pinnedMemAlloc_);

    pinnedMemSize_ = size;
}

void StandardGpuResourcesImpl::setDefaultStream(
        int device,
        cudaStream_t stream) {
    if (isInitialized(device)) {
        // A new series of calls may not be ordered with what was the previous
        // stream, so if the stream being specified is different, then we need
        // to ensure ordering between the two (new stream waits on old).
        auto it = userDefaultStreams_.find(device);
        cudaStream_t prevStream = nullptr;

        if (it != userDefaultStreams_.end()) {
            prevStream = it->second;
        } else {
            FAISS_ASSERT(defaultStreams_.count(device));
            prevStream = defaultStreams_[device];
        }

        if (prevStream != stream) {
            streamWait({stream}, {prevStream});
        }
#if defined USE_NVIDIA_CUVS
        // delete the raft handle for this device, which will be initialized
        // with the updated stream during any subsequent calls to getRaftHandle
        auto it2 = raftHandles_.find(device);
        if (it2 != raftHandles_.end()) {
            raft::resource::set_cuda_stream(it2->second, stream);
        }
#endif
    }

    userDefaultStreams_[device] = stream;
}

void StandardGpuResourcesImpl::revertDefaultStream(int device) {
    if (isInitialized(device)) {
        auto it = userDefaultStreams_.find(device);

        if (it != userDefaultStreams_.end()) {
            // There was a user stream set that we need to synchronize against
            cudaStream_t prevStream = userDefaultStreams_[device];

            FAISS_ASSERT(defaultStreams_.count(device));
            cudaStream_t newStream = defaultStreams_[device];

            streamWait({newStream}, {prevStream});

#if defined USE_NVIDIA_CUVS
            // update the stream on the raft handle for this device
            auto it2 = raftHandles_.find(device);
            if (it2 != raftHandles_.end()) {
                raft::resource::set_cuda_stream(it2->second, newStream);
            }
#endif
        } else {
#if defined USE_NVIDIA_CUVS
            // delete the raft handle for this device, which will be initialized
            // with the updated stream during any subsequent calls to
            // getRaftHandle
            auto it2 = raftHandles_.find(device);
            if (it2 != raftHandles_.end()) {
                raftHandles_.erase(it2);
            }
#endif
        }
    }

    userDefaultStreams_.erase(device);
}

void StandardGpuResourcesImpl::setDefaultNullStreamAllDevices() {
    for (int dev = 0; dev < getNumDevices(); ++dev) {
        setDefaultStream(dev, nullptr);
    }
}

void StandardGpuResourcesImpl::setLogMemoryAllocations(bool enable) {
    allocLogging_ = enable;
}

bool StandardGpuResourcesImpl::isInitialized(int device) const {
    // Use default streams as a marker for whether or not a certain
    // device has been initialized
    return defaultStreams_.count(device) != 0;
}

void StandardGpuResourcesImpl::initializeForDevice(int device) {
    if (isInitialized(device)) {
        return;
    }

    FAISS_ASSERT(device < getNumDevices());
    DeviceScope scope(device);

    // If this is the first device that we're initializing, create our
    // pinned memory allocation
    if (defaultStreams_.empty() && pinnedMemSize_ > 0) {
#if defined USE_NVIDIA_CUVS
        // If this is the first device that we're initializing, create our
        // pinned memory allocation
        if (defaultStreams_.empty() && pinnedMemSize_ > 0) {
            try {
                pinnedMemAlloc_ = pmr_->allocate(pinnedMemSize_);
            } catch (const std::bad_alloc& rmm_ex) {
                FAISS_THROW_MSG("CUDA memory allocation error");
            }

            pinnedMemAllocSize_ = pinnedMemSize_;
        }
#else
        auto err = cudaHostAlloc(
                &pinnedMemAlloc_, pinnedMemSize_, cudaHostAllocDefault);

        FAISS_THROW_IF_NOT_FMT(
                err == cudaSuccess,
                "failed to cudaHostAlloc %zu bytes for CPU <-> GPU "
                "async copy buffer (error %d %s)",
                pinnedMemSize_,
                (int)err,
                cudaGetErrorString(err));

        pinnedMemAllocSize_ = pinnedMemSize_;
#endif
    }

    // Make sure that device properties for all devices are cached
    auto& prop = getDeviceProperties(device);

    // Also check to make sure we meet our minimum compute capability (3.0)
    FAISS_ASSERT_FMT(
            prop.major >= 3,
            "Device id %d with CC %d.%d not supported, "
            "need 3.0+ compute capability",
            device,
            prop.major,
            prop.minor);

#if USE_AMD_ROCM
    // Our code is pre-built with and expects warpSize == 32 or 64, validate
    // that
    FAISS_ASSERT_FMT(
            prop.warpSize == 32 || prop.warpSize == 64,
            "Device id %d does not have expected warpSize of 32 or 64",
            device);
#else
    // Our code is pre-built with and expects warpSize == 32, validate that
    FAISS_ASSERT_FMT(
            prop.warpSize == 32,
            "Device id %d does not have expected warpSize of 32",
            device);
#endif

    // Create streams
    cudaStream_t defaultStream = nullptr;
    CUDA_VERIFY(
            cudaStreamCreateWithFlags(&defaultStream, cudaStreamNonBlocking));

    defaultStreams_[device] = defaultStream;

#if defined USE_NVIDIA_CUVS
    raftHandles_.emplace(std::make_pair(device, defaultStream));
#endif

    cudaStream_t asyncCopyStream = nullptr;
    CUDA_VERIFY(
            cudaStreamCreateWithFlags(&asyncCopyStream, cudaStreamNonBlocking));

    asyncCopyStreams_[device] = asyncCopyStream;

    std::vector<cudaStream_t> deviceStreams;
    for (int j = 0; j < kNumStreams; ++j) {
        cudaStream_t stream = nullptr;
        CUDA_VERIFY(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

        deviceStreams.push_back(stream);
    }

    alternateStreams_[device] = std::move(deviceStreams);

    // Create cuBLAS handle
    cublasHandle_t blasHandle = nullptr;
    auto blasStatus = cublasCreate(&blasHandle);
    FAISS_ASSERT(blasStatus == CUBLAS_STATUS_SUCCESS);
    blasHandles_[device] = blasHandle;

    // For CUDA 10 on V100, enabling tensor core usage would enable automatic
    // rounding down of inputs to f16 (though accumulate in f32) which results
    // in unacceptable loss of precision in general. For CUDA 11 / A100, only
    // enable tensor core support if it doesn't result in a loss of precision.
#if CUDA_VERSION >= 11000
    cublasSetMathMode(
            blasHandle, CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION);
#endif

    FAISS_ASSERT(allocs_.count(device) == 0);
    allocs_[device] = std::unordered_map<void*, AllocRequest>();

    if (poolEnabled_) {
        FAISS_ASSERT(preallocPools_.count(device) == 0);

        // NOTE: Budget semantic unification:
        // deviceMemSize_ is the elastic pool size (Infuma-managed budget).
        // TemporaryMemoryBuffer (tempMemActual) is allocated via separate cudaMalloc
        // and tracked in SHM fixed_size — it does NOT reduce the elastic pool.
        // Pool size = deviceMemSize_ directly (elastic only).
        size_t tempMemActual = getDefaultTempMemForGPU(device, tempMemSize_);

        preallocPools_.emplace(
                device,
                std::make_unique<PreallocMemoryPool>(
                        device, deviceMemSize_ /* poolSize = elastic budget */,
                        true /* enableIPC */,
                        tempMemActual /* reservedBytes (stored in fixed_size) */,
                        poolMinChunkSizeOverride_ /* 0 = default 64 MiB */));

        // NOTE: Apply pending eviction/fetch callbacks to the newly created pool.
        // GpuIndexIVFFlat may register callbacks before initializeForDevice() is called,
        // so we store them as pending and forward them here.
        auto& pool = preallocPools_[device];
        auto evictIt = pendingEvictionCallbacks_.find(device);
        if (evictIt != pendingEvictionCallbacks_.end()) {
            pool->setEvictionCallback(evictIt->second);
        }
        auto fetchIt = pendingFetchCallbacks_.find(device);
        if (fetchIt != pendingFetchCallbacks_.end()) {
            pool->setFetchCallback(fetchIt->second);
        }
        auto chunkActIt = pendingChunkActivationCallbacks_.find(device);
        if (chunkActIt != pendingChunkActivationCallbacks_.end()) {
            pool->setChunkActivationCallback(chunkActIt->second);
        }
        auto chunkActBatchIt =
                pendingChunkActivationBatchCallbacks_.find(device);
        if (chunkActBatchIt != pendingChunkActivationBatchCallbacks_.end()) {
            pool->setChunkActivationBatchCallback(chunkActBatchIt->second);
        }
        auto chunkEvictIt = pendingChunkEvictionCallbacks_.find(device);
        if (chunkEvictIt != pendingChunkEvictionCallbacks_.end()) {
            pool->setChunkEvictionCallback(chunkEvictIt->second);
        }
        auto chunkEvictBatchIt =
                pendingChunkEvictionBatchCallbacks_.find(device);
        if (chunkEvictBatchIt != pendingChunkEvictionBatchCallbacks_.end()) {
            pool->setChunkEvictionBatchCallback(chunkEvictBatchIt->second);
        }
        // NOTE: MUB T-3 — forward pending upper bound to the
        // newly created pool. Default 0 (INV-MUB-4) if nothing pending.
        auto upperBoundIt = pendingUpperBounds_.find(device);
        if (upperBoundIt != pendingUpperBounds_.end()) {
            pool->setExpandUpperBound(upperBoundIt->second);
        }
    }

    FAISS_ASSERT(tempMemory_.count(device) == 0);
    auto mem = std::make_unique<StackDeviceMemory>(
            this,
            device,
            // adjust for this specific device
            getDefaultTempMemForGPU(device, tempMemSize_));

    tempMemory_.emplace(device, std::move(mem));
}

cublasHandle_t StandardGpuResourcesImpl::getBlasHandle(int device) {
    initializeForDevice(device);
    return blasHandles_[device];
}

cudaStream_t StandardGpuResourcesImpl::getDefaultStream(int device) {
    initializeForDevice(device);

    auto it = userDefaultStreams_.find(device);
    if (it != userDefaultStreams_.end()) {
        // There is a user override stream set
        return it->second;
    }

    // Otherwise, our base default stream
    return defaultStreams_[device];
}

#if defined USE_NVIDIA_CUVS
raft::device_resources& StandardGpuResourcesImpl::getRaftHandle(int device) {
    initializeForDevice(device);

    auto it = raftHandles_.find(device);
    if (it == raftHandles_.end()) {
        // Make sure we are using the stream the user may have already assigned
        // to the current GpuResources
        raftHandles_.emplace(device, getDefaultStream(device));

        // Initialize cublas handle
        raftHandles_[device].get_cublas_handle();
    }

    // Otherwise, our base default handle
    return raftHandles_[device];
}
#endif

std::vector<cudaStream_t> StandardGpuResourcesImpl::getAlternateStreams(
        int device) {
    initializeForDevice(device);
    return alternateStreams_[device];
}

std::pair<void*, size_t> StandardGpuResourcesImpl::getPinnedMemory() {
    return std::make_pair(pinnedMemAlloc_, pinnedMemAllocSize_);
}

cudaStream_t StandardGpuResourcesImpl::getAsyncCopyStream(int device) {
    initializeForDevice(device);
    return asyncCopyStreams_[device];
}

bool StandardGpuResourcesImpl::requestDeviceMemoryReservationResize(
        int device,
        size_t newSize,
        bool allowShrink) {
    initializeForDevice(device);

    auto it = preallocPools_.find(device);
    if (it == preallocPools_.end() || !it->second) {
        // No preallocated pool for this device
        return false;
    }

    auto* pool = it->second.get();
    size_t currentSize = pool->getTotalSize();

    if (newSize > currentSize) {
        // Expand
        auto result = pool->expand(newSize);
        return result.isSuccess();
    } else if (newSize < currentSize && allowShrink) {
        // Shrink
        auto result = pool->shrink(newSize);
        return result.isSuccess() || result.isPartial();
    }

    // No change needed
    return true;
}

void StandardGpuResourcesImpl::setPreallocPoolIpc(
        const std::string& /* name */,
        size_t /* capacity */) {
    // IPC is handled internally by the PreallocMemoryPool
    // This is a no-op for StandardGpuResourcesImpl as the pool
    // already initializes its own shared memory IPC
}

size_t StandardGpuResourcesImpl::pollPreallocPoolIpc() {
    // IPC polling is handled internally by the PreallocMemoryPool's
    // background thread. This is a no-op that returns 0.
    return 0;
}

std::map<int, PreallocPoolStats> StandardGpuResourcesImpl::getPreallocPoolStats()
        const {
    std::map<int, PreallocPoolStats> stats;

    for (const auto& kv : preallocPools_) {
        if (kv.second) {
            PreallocPoolStats s;
            s.totalBytes = kv.second->getTotalSize();
            s.freeBytes = kv.second->getSizeAvailable();
            s.slabCount = 0;  // Not tracked in current implementation
            s.targetBytes = s.totalBytes;
            s.shrinkPending = kv.second->isShrinkBarrierActive();
            s.chunkCount = kv.second->getNumChunks();
            s.reservedBytes = kv.second->getReservedBytes();
            s.fixedDeviceBytes = kv.second->getFixedDeviceBytes();
            s.chunkSizeBytes = kv.second->getChunkSizeBytes();
            stats[kv.first] = s;
        }
    }

    return stats;
}

PreallocPoolStats StandardGpuResourcesImpl::getPreallocPoolStatsForDevice(
        int device) const {
    auto it = preallocPools_.find(device);
    if (it != preallocPools_.end() && it->second) {
        PreallocPoolStats s;
        s.totalBytes = it->second->getTotalSize();
        s.freeBytes = it->second->getSizeAvailable();
        s.slabCount = 0;
        s.targetBytes = s.totalBytes;
        s.shrinkPending = it->second->isShrinkBarrierActive();
        s.chunkCount = it->second->getNumChunks();
        s.reservedBytes = it->second->getReservedBytes();
        s.fixedDeviceBytes = it->second->getFixedDeviceBytes();
        s.chunkSizeBytes = it->second->getChunkSizeBytes();
        return s;
    }
    return PreallocPoolStats();
}

std::vector<ChunkInfo> StandardGpuResourcesImpl::getChunkInfo(int device) const {
    auto it = preallocPools_.find(device);
    if (it != preallocPools_.end() && it->second) {
        return it->second->getChunkInfo();
    }
    return {};
}

bool StandardGpuResourcesImpl::preparePoolBackingExtent(
        int device,
        size_t targetBytes) {
    auto it = preallocPools_.find(device);
    return it != preallocPools_.end() && it->second &&
            it->second->prepareBackingExtent(targetBytes);
}

bool StandardGpuResourcesImpl::isPoolShrinkBarrierActive(int device) const {
    auto it = preallocPools_.find(device);
    if (it == preallocPools_.end() || !it->second) {
        return false;
    }
    return it->second->isShrinkBarrierActive();
}

bool StandardGpuResourcesImpl::waitForPoolShrinkBarrier(
        int device,
        uint64_t* epoch,
        int64_t* targetBytes,
        uint64_t* waitNs) {
    auto it = preallocPools_.find(device);
    if (it == preallocPools_.end() || !it->second) {
        return false;
    }
    return it->second->waitForShrinkBarrierClear(
            epoch, targetBytes, waitNs);
}

// NOTE: Register eviction callback; stores pending copy for late-binding
// in case the pool for `device` has not been created yet (before initializeForDevice).
void StandardGpuResourcesImpl::registerPoolEvictionCallback(
        int device,
        PoolEvictionCallback cb) {
    pendingEvictionCallbacks_[device] = cb;
    auto it = preallocPools_.find(device);
    if (it != preallocPools_.end() && it->second) {
        it->second->setEvictionCallback(std::move(cb));
    }
}

void StandardGpuResourcesImpl::unregisterPoolEvictionCallback(int device) {
    pendingEvictionCallbacks_.erase(device);
    auto it = preallocPools_.find(device);
    if (it != preallocPools_.end() && it->second) {
        it->second->clearEvictionCallback();
    }
}

// NOTE: Register fetch callback; stores pending copy for late-binding.
void StandardGpuResourcesImpl::registerPoolFetchCallback(
        int device,
        PoolFetchCallback cb) {
    pendingFetchCallbacks_[device] = cb;
    auto it = preallocPools_.find(device);
    if (it != preallocPools_.end() && it->second) {
        it->second->setFetchCallback(std::move(cb));
    }
}

void StandardGpuResourcesImpl::unregisterPoolFetchCallback(int device) {
    pendingFetchCallbacks_.erase(device);
    auto it = preallocPools_.find(device);
    if (it != preallocPools_.end() && it->second) {
        it->second->clearFetchCallback();
    }
}

void StandardGpuResourcesImpl::registerChunkActivationCallback(
        int device,
        PoolChunkActivationCallback cb) {
    pendingChunkActivationCallbacks_[device] = cb;
    auto it = preallocPools_.find(device);
    if (it != preallocPools_.end() && it->second) {
        it->second->setChunkActivationCallback(std::move(cb));
    }
}

void StandardGpuResourcesImpl::registerChunkActivationBatchCallback(
        int device,
        PoolChunkActivationBatchCallback cb) {
    pendingChunkActivationBatchCallbacks_[device] = cb;
    auto it = preallocPools_.find(device);
    if (it != preallocPools_.end() && it->second) {
        it->second->setChunkActivationBatchCallback(std::move(cb));
    }
}

void StandardGpuResourcesImpl::unregisterChunkActivationCallback(int device) {
    pendingChunkActivationCallbacks_.erase(device);
    pendingChunkActivationBatchCallbacks_.erase(device);
    auto it = preallocPools_.find(device);
    if (it != preallocPools_.end() && it->second) {
        it->second->clearChunkActivationCallback();
    }
}

void StandardGpuResourcesImpl::registerChunkEvictionCallback(
        int device,
        PoolChunkEvictionCallback cb) {
    pendingChunkEvictionCallbacks_[device] = cb;
    auto it = preallocPools_.find(device);
    if (it != preallocPools_.end() && it->second) {
        it->second->setChunkEvictionCallback(std::move(cb));
    }
}

void StandardGpuResourcesImpl::registerChunkEvictionBatchCallback(
        int device,
        PoolChunkEvictionBatchCallback cb) {
    pendingChunkEvictionBatchCallbacks_[device] = cb;
    auto it = preallocPools_.find(device);
    if (it != preallocPools_.end() && it->second) {
        it->second->setChunkEvictionBatchCallback(std::move(cb));
    }
}

void StandardGpuResourcesImpl::unregisterChunkEvictionCallback(int device) {
    pendingChunkEvictionCallbacks_.erase(device);
    pendingChunkEvictionBatchCallbacks_.erase(device);
    auto it = preallocPools_.find(device);
    if (it != preallocPools_.end() && it->second) {
        it->second->clearChunkEvictionCallback();
    }
}

// NOTE: MUB T-3 — publish per-device expand upper bound.
// Late-binding: store in pending map so a publish call that arrives before
// the pool is created (e.g. Python engine __init__ before first allocation)
// is not silently dropped. initializeForDevice() forwards pending entries
// to new pools. The pool-side setter is lock-free (atomic store).
void StandardGpuResourcesImpl::setExpandUpperBound(
        int device, int64_t bytes) {
    pendingUpperBounds_[device] = bytes;
    auto it = preallocPools_.find(device);
    if (it != preallocPools_.end() && it->second) {
        it->second->setExpandUpperBound(bytes);
    }
}

// NOTE: PIN T-2 — Per-device pinned oversized byte accessor.
// Returns 0 when the pool for `device` has not been constructed yet
// (matches INV-PIN-4 "0 is the unpublished signal" for pre-init phase).
size_t StandardGpuResourcesImpl::getPinnedOversizedBytes(int device) const {
    auto it = preallocPools_.find(device);
    if (it == preallocPools_.end() || !it->second) {
        return 0;
    }
    return it->second->getPinnedOversizedBytes();
}

// NOTE: PIN T-2 — TLS routing toggle proxies.  Defined static on
// the class to give a stable symbol for SWIG without requiring callers to
// reach into the anonymous namespace.  Must be called from the same thread
// that will invoke allocMemory (typically GpuIndexIVFFlat::pinOversizedList
// in T-3 wraps the assignment in try/finally).
void StandardGpuResourcesImpl::setPinOversizedMode(bool enable) {
    tls_pinOversizedMode_ = enable;
}

bool StandardGpuResourcesImpl::pinOversizedModeActive() {
    return tls_pinOversizedMode_;
}

void StandardGpuResourcesImpl::setForceTempOverflowMode(bool enable) {
    if (enable) {
        ++tls_forceTempOverflowDepth_;
    } else if (tls_forceTempOverflowDepth_ > 0) {
        --tls_forceTempOverflowDepth_;
    }
}

bool StandardGpuResourcesImpl::forceTempOverflowModeActive() {
    return tls_forceTempOverflowDepth_ > 0;
}

void StandardGpuResourcesImpl::setPoolAllocationDomain(int domain) {
    FAISS_THROW_IF_NOT_FMT(
            domain >= 0 && domain <= 2,
            "invalid IVF pool allocation domain %d",
            domain);
    tls_poolAllocationDomain_ = domain;
}

int StandardGpuResourcesImpl::poolAllocationDomain() {
    return tls_poolAllocationDomain_;
}

void* StandardGpuResourcesImpl::allocMemory(const AllocRequest& req) {
    initializeForDevice(req.device);

    // We don't allocate a placeholder for zero-sized allocations
    if (req.size == 0) {
        return nullptr;
    }

    // cudaMalloc guarantees allocation alignment to 256 bytes; do the same here
    // for alignment purposes (to reduce memory transaction overhead etc)
    auto adjReq = req;
    adjReq.size = utils::roundUp(adjReq.size, (size_t)256);

    void* p = nullptr;
    auto poolIt = preallocPools_.find(adjReq.device);
    bool usePrealloc = poolEnabled_;
    if (usePrealloc) {
        FAISS_ASSERT(poolIt != preallocPools_.end());
    }

    if (adjReq.space == MemorySpace::Temporary) {
        auto& tempMem = tempMemory_[adjReq.device];

        if (tls_forceTempOverflowDepth_ > 0 ||
            adjReq.size > tempMem->getSizeAvailable()) {
            // Overflow: allocate outside the elastic IVF pool. The pool is
            // runtime-resized by InfUMA and must remain shrinkable/defraggable;
            // temporary spill allocations are short-lived scratch buffers and
            // are served from the caller-reserved cudaMalloc headroom instead.
            AllocRequest newReq = adjReq;
            newReq.space = MemorySpace::Device;
            newReq.type = AllocType::TemporaryMemoryOverflow;

            if (allocLogging_) {
                std::cout
                        << "StandardGpuResources: temp overflow "
                        << adjReq.toString()
                        << (tls_forceTempOverflowDepth_ > 0
                                    ? " (resize callback)"
                                    : " (no temp space)")
                        << "; using cudaMalloc outside pool\n";
            }

            DeviceScope scope(adjReq.device);
            auto err = cudaMalloc(&p, newReq.size);
            FAISS_THROW_IF_NOT_FMT(
                    err == cudaSuccess,
                    "temp overflow cudaMalloc(%zu) failed on device %d: %s",
                    newReq.size,
                    adjReq.device,
                    cudaGetErrorString(err));
            allocs_[adjReq.device][p] = newReq;
            return p;
        }

        // Otherwise, we can handle this locally
        p = tempMemory_[adjReq.device]->allocMemory(adjReq.stream, adjReq.size);
    } else if (adjReq.space == MemorySpace::Device) {
        // The elastic pool is exclusively IVF-list storage. Every non-IVF
        // allocation bypasses it so a zero elastic budget can release every
        // pool extent. Long-lived non-IVF allocations are reported as fixed.
        if (tls_pinOversizedMode_ && adjReq.type == AllocType::IVFLists) {
            adjReq.type = AllocType::PinnedIVFOversized;
        }
        const bool bypassPool = adjReq.type != AllocType::IVFLists;
        const bool accountFixedDevice =
                usePrealloc &&
                adjReq.type != AllocType::IVFLists &&
                adjReq.type != AllocType::TemporaryMemoryBuffer &&
                adjReq.type != AllocType::TemporaryMemoryOverflow &&
                adjReq.type != AllocType::PinnedIVFOversized;

        if (usePrealloc && !bypassPool) {
            auto* pool = poolIt->second.get();
            FAISS_ASSERT(pool);
            const int allocationDomain =
                    adjReq.type == AllocType::IVFLists
                    ? tls_poolAllocationDomain_
                    : 0;
            p = pool->allocate(adjReq.size, allocationDomain);
            if (!p) {
                std::stringstream ss;
                ss << "StandardGpuResources: device alloc fail "
                   << adjReq.toString()
                   << " (preallocated pool exhausted; available "
                   << pool->getSizeAvailable() << " bytes)\n";
                auto str = ss.str();
                if (allocLogging_) {
                    std::cout << str;
                }
                FAISS_THROW_FMT("%s", str.c_str());
            }
        } else {
#if defined USE_NVIDIA_CUVS
            try {
                rmm::mr::device_memory_resource* current_mr =
                        rmm::mr::get_per_device_resource(
                                rmm::cuda_device_id{adjReq.device});
                p = current_mr->allocate_async(adjReq.size, adjReq.stream);
                adjReq.mr = current_mr;
            } catch (const std::bad_alloc& rmm_ex) {
                FAISS_THROW_MSG("CUDA memory allocation error");
            }
#else
            auto err = cudaMalloc(&p, adjReq.size);

            // Throw if we fail to allocate
            if (err != cudaSuccess) {
                // FIXME: as of CUDA 11, a memory allocation error appears to be
                // presented via cudaGetLastError as well, and needs to be
                // cleared. Just call the function to clear it
                cudaGetLastError();

                std::stringstream ss;
                ss << "StandardGpuResources: alloc fail " << adjReq.toString()
                   << " (cudaMalloc error " << cudaGetErrorString(err) << " ["
                   << (int)err << "])\n";
                auto str = ss.str();

                if (allocLogging_) {
                    std::cout << str;
                }

                FAISS_THROW_IF_NOT_FMT(err == cudaSuccess, "%s", str.c_str());
            }
#endif
        }

        // PIN T-2: account pinned oversized bytes on the pool so
        // initMemInfoShm / pollLoop can include them in the device-wide
        // `total_size` budget (INV-PIN-9).  Guarded by p != nullptr so a
        // failed cudaMalloc does not inflate the counter.
        if (p && adjReq.type == AllocType::PinnedIVFOversized && usePrealloc) {
            poolIt->second->addPinnedOversizedBytes(adjReq.size);
        } else if (p && accountFixedDevice) {
            poolIt->second->addFixedDeviceBytes(adjReq.size);
        }
    } else if (adjReq.space == MemorySpace::Unified) {
        if (usePrealloc) {
            FAISS_THROW_MSG(
                    "Unified memory allocation is not supported when device "
                    "memory reservation is enabled");
        }
#if defined USE_NVIDIA_CUVS
        try {
            // for now, use our own managed MR to do Unified Memory allocations.
            // TODO: change this to use the current device resource once RMM has
            // a way to retrieve a "guaranteed" managed memory resource for a
            // device.
            p = mmr_->allocate_async(adjReq.size, adjReq.stream);
            adjReq.mr = mmr_.get();
        } catch (const std::bad_alloc& rmm_ex) {
            FAISS_THROW_MSG("CUDA memory allocation error");
        }
#else
        auto err = cudaMallocManaged(&p, adjReq.size);

        if (err != cudaSuccess) {
            // FIXME: as of CUDA 11, a memory allocation error appears to be
            // presented via cudaGetLastError as well, and needs to be cleared.
            // Just call the function to clear it
            cudaGetLastError();

            std::stringstream ss;
            ss << "StandardGpuResources: alloc fail " << adjReq.toString()
               << " failed (cudaMallocManaged error " << cudaGetErrorString(err)
               << " [" << (int)err << "])\n";
            auto str = ss.str();

            if (allocLogging_) {
                std::cout << str;
            }

            FAISS_THROW_IF_NOT_FMT(err == cudaSuccess, "%s", str.c_str());
        }
#endif
    } else {
        FAISS_ASSERT_FMT(false, "unknown MemorySpace %d", (int)adjReq.space);
    }

    if (allocLogging_) {
        std::cout << "StandardGpuResources: alloc ok " << adjReq.toString()
                  << " ptr 0x" << p << "\n";
    }

    allocs_[adjReq.device][p] = adjReq;

    return p;
}

void StandardGpuResourcesImpl::deallocMemory(int device, void* p) {
    FAISS_ASSERT(isInitialized(device));

    if (!p) {
        return;
    }

    auto& a = allocs_[device];
    auto it = a.find(p);
    FAISS_ASSERT(it != a.end());

    auto& req = it->second;

    if (allocLogging_) {
        std::cout << "StandardGpuResources: dealloc " << req.toString() << "\n";
    }

    if (req.space == MemorySpace::Temporary) {
        tempMemory_[device]->deallocMemory(device, req.stream, req.size, p);
    } else if (req.space == MemorySpace::Device) {
        // Only IVF lists are allocated from the elastic pool.
        const bool bypassPool = req.type != AllocType::IVFLists;

        if (req.type == AllocType::TemporaryMemoryOverflow) {
            // Overflow allocs bypass the elastic pool on allocation, so they
            // always bypass it on free as well.
            auto err = cudaFree(p);
            FAISS_ASSERT_FMT(
                    err == cudaSuccess,
                    "Failed to cudaFree overflow pointer %p (error %d %s)",
                    p,
                    (int)err,
                    cudaGetErrorString(err));
        } else if (poolEnabled_ && !bypassPool) {
            auto poolIt = preallocPools_.find(device);
            FAISS_ASSERT(poolIt != preallocPools_.end());
            auto* pool = poolIt->second.get();
            FAISS_ASSERT(pool);
            if (!pool->owns(p)) {
                FAISS_THROW_FMT(
                        "Pointer %p does not belong to preallocated pool on device %d"
                        " (evict may have freed memory still in use)",
                        p,
                        device);
            }
            pool->deallocate(p, req.size);
        } else {
            // PIN T-2: before freeing, decrement the pinned accounting so
            // the device-wide budget (MemInfo total_size) tracks the
            // released bytes (INV-PIN-2 / -9).
            if (poolEnabled_) {
                auto poolIt = preallocPools_.find(device);
                if (poolIt != preallocPools_.end()) {
                    if (req.type == AllocType::PinnedIVFOversized) {
                        poolIt->second->subPinnedOversizedBytes(req.size);
                    } else if (
                            req.type != AllocType::TemporaryMemoryBuffer &&
                            req.type != AllocType::TemporaryMemoryOverflow) {
                        poolIt->second->subFixedDeviceBytes(req.size);
                    }
                }
            }
#if defined USE_NVIDIA_CUVS
            req.mr->deallocate_async(p, req.size, req.stream);
#else
            auto err = cudaFree(p);
            FAISS_ASSERT_FMT(
                    err == cudaSuccess,
                    "Failed to cudaFree pointer %p (error %d %s)",
                    p,
                    (int)err,
                    cudaGetErrorString(err));
#endif
        }
    } else if (req.space == MemorySpace::Unified) {
        if (poolEnabled_) {
            FAISS_THROW_MSG(
                    "Unified memory deallocation not supported when device "
                    "memory reservation is enabled");
        }
#if defined USE_NVIDIA_CUVS
        req.mr->deallocate_async(p, req.size, req.stream);
#else
        auto err = cudaFree(p);
        FAISS_ASSERT_FMT(
                err == cudaSuccess,
                "Failed to cudaFree pointer %p (error %d %s)",
                p,
                (int)err,
                cudaGetErrorString(err));
#endif
    } else {
        FAISS_ASSERT_FMT(false, "unknown MemorySpace %d", (int)req.space);
    }

    a.erase(it);
}

size_t StandardGpuResourcesImpl::getTempMemoryAvailable(int device) const {
    FAISS_ASSERT(isInitialized(device));

    auto it = tempMemory_.find(device);
    FAISS_ASSERT(it != tempMemory_.end());

    return it->second->getSizeAvailable();
}

std::map<int, std::map<std::string, std::pair<int, size_t>>>
StandardGpuResourcesImpl::getMemoryInfo() const {
    using AT = std::map<std::string, std::pair<int, size_t>>;

    std::map<int, AT> out;

    for (auto& entry : allocs_) {
        AT outDevice;

        for (auto& a : entry.second) {
            auto& v = outDevice[allocTypeToString(a.second.type)];
            v.first++;
            v.second += a.second.size;
        }

        out[entry.first] = std::move(outDevice);
    }

    return out;
}

//
// StandardGpuResources
//

StandardGpuResources::StandardGpuResources()
        : res_(std::make_shared<StandardGpuResourcesImpl>()) {}

StandardGpuResources::~StandardGpuResources() = default;

std::shared_ptr<GpuResources> StandardGpuResources::getResources() {
    return res_;
}

bool StandardGpuResources::supportsBFloat16(int device) {
    return res_->supportsBFloat16(device);
}

bool StandardGpuResources::supportsBFloat16CurrentDevice() {
    return res_->supportsBFloat16CurrentDevice();
}

void StandardGpuResources::noTempMemory() {
    res_->noTempMemory();
}

void StandardGpuResources::setTempMemory(size_t size) {
    res_->setTempMemory(size);
}

void StandardGpuResources::setDeviceMemoryReservation(size_t size) {
    res_->setDeviceMemoryReservation(size);
}

// NOTE: INV-HET-SC-1 — single-chunk override for heterag/literag.
void StandardGpuResources::setPoolMinChunkSize(size_t bytes) {
    res_->setPoolMinChunkSize(bytes);
}

// NOTE: MUB T-3 — outer-wrapper proxy to impl.
void StandardGpuResources::setExpandUpperBound(int device, int64_t bytes) {
    res_->setExpandUpperBound(device, bytes);
}

// NOTE: PIN T-2 — outer proxies (see StandardGpuResources.h).
size_t StandardGpuResources::getPinnedOversizedBytes(int device) const {
    return res_->getPinnedOversizedBytes(device);
}

void StandardGpuResources::setPinOversizedMode(bool enable) {
    StandardGpuResourcesImpl::setPinOversizedMode(enable);
}

bool StandardGpuResources::pinOversizedModeActive() {
    return StandardGpuResourcesImpl::pinOversizedModeActive();
}

void StandardGpuResources::setForceTempOverflowMode(bool enable) {
    StandardGpuResourcesImpl::setForceTempOverflowMode(enable);
}

bool StandardGpuResources::forceTempOverflowModeActive() {
    return StandardGpuResourcesImpl::forceTempOverflowModeActive();
}

void StandardGpuResources::setPoolAllocationDomain(int domain) {
    StandardGpuResourcesImpl::setPoolAllocationDomain(domain);
}

int StandardGpuResources::poolAllocationDomain() {
    return StandardGpuResourcesImpl::poolAllocationDomain();
}

void StandardGpuResources::setPinnedMemory(size_t size) {
    res_->setPinnedMemory(size);
}

void StandardGpuResources::setDefaultStream(int device, cudaStream_t stream) {
    res_->setDefaultStream(device, stream);
}

void StandardGpuResources::revertDefaultStream(int device) {
    res_->revertDefaultStream(device);
}

void StandardGpuResources::setDefaultNullStreamAllDevices() {
    res_->setDefaultNullStreamAllDevices();
}

std::map<int, std::map<std::string, std::pair<int, size_t>>>
StandardGpuResources::getMemoryInfo() const {
    return res_->getMemoryInfo();
}

cudaStream_t StandardGpuResources::getDefaultStream(int device) {
    return res_->getDefaultStream(device);
}

#if defined USE_NVIDIA_CUVS
raft::device_resources& StandardGpuResources::getRaftHandle(int device) {
    return res_->getRaftHandle(device);
}
#endif

size_t StandardGpuResources::getTempMemoryAvailable(int device) const {
    return res_->getTempMemoryAvailable(device);
}

void StandardGpuResources::syncDefaultStreamCurrentDevice() {
    res_->syncDefaultStreamCurrentDevice();
}

void StandardGpuResources::setLogMemoryAllocations(bool enable) {
    res_->setLogMemoryAllocations(enable);
}

PreallocPoolStats StandardGpuResources::getPreallocPoolStatsForDevice(
        int device) const {
    return res_->getPreallocPoolStatsForDevice(device);
}

} // namespace gpu
} // namespace faiss
