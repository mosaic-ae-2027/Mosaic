/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <faiss/gpu/GpuIndexIVF.h>
#include <faiss/IVFEvictLoadInterface.h>
#include <faiss/impl/ScalarQuantizer.h>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace faiss {
struct IndexIVFFlat;
}

namespace faiss {
namespace gpu {

class IVFFlat;
class GpuIndexFlat;

/// Policy for handling IVF list misses (when a probed list is not present
/// on the GPU during search).
///
/// - Error:      current default; missing lists are considered an error and
///               will typically result in a failed search.
/// - AutoFetch:  existing behavior; missing lists are automatically fetched
///               from CPU backing storage to the GPU before search.
/// - CpuOffload: new behavior; missing lists remain on CPU and are searched
///               there, with their results merged on CPU with GPU results.
enum class IvfListMissPolicy : uint8_t {
    Error = 0,
    AutoFetch = 1,
    CpuOffload = 2,
};

// NOTE: Strategy for pool-triggered eviction/fetch callbacks.
// Controls how IVF lists are selected during pool shrink (eviction) and
// pool expand (fetch-back). Default LRU uses existing listActivationStats_.
enum class PoolEvictionStrategy : uint8_t {
    Random = 0,  // MVP: random selection (original behavior)
    LRU = 1,     // Evict least-recently-probed first (default)
    LFU = 2,     // Evict least-frequently-probed first
};

struct GpuIndexIVFFlatConfig : public GpuIndexIVFConfig {
    /// Use the alternative memory layout for the IVF lists
    /// (currently the default)
    bool interleavedLayout = true;

    /// How to handle IVF list misses when a probed list is not currently
    /// present on the GPU.
    ///
    /// This setting only affects GpuIndexIVFFlat; other IVF index types
    /// ignore it. By default, behavior matches the historical implementation
    /// (Error + explicit setAutoFetch for auto-fetch semantics).
    IvfListMissPolicy missPolicy = IvfListMissPolicy::Error;

    /// When true (default), copyFrom() automatically enables no-copy
    /// eviction by storing a pointer to the source CPU index.
    /// Set to false to always use the safe GPU->CPU copy path.
    bool noCopyEvict = true;
};

/// Wrapper around the GPU implementation that looks like
/// faiss::IndexIVFFlat
class GpuIndexIVFFlat : public GpuIndexIVF, public IVFEvictLoadInterface {
   public:
    /// Construct from a pre-existing faiss::IndexIVFFlat instance, copying
    /// data over to the given GPU, if the input index is trained.
    GpuIndexIVFFlat(
            GpuResourcesProvider* provider,
            const faiss::IndexIVFFlat* index,
            GpuIndexIVFFlatConfig config = GpuIndexIVFFlatConfig());

    /// Constructs a new instance with an empty flat quantizer; the user
    /// provides the number of IVF lists desired.
    GpuIndexIVFFlat(
            GpuResourcesProvider* provider,
            int dims,
            idx_t nlist,
            faiss::MetricType metric = faiss::METRIC_L2,
            GpuIndexIVFFlatConfig config = GpuIndexIVFFlatConfig());

    /// Constructs a new instance with a provided CPU or GPU coarse quantizer;
    /// the user provides the number of IVF lists desired.
    GpuIndexIVFFlat(
            GpuResourcesProvider* provider,
            Index* coarseQuantizer,
            int dims,
            idx_t nlist,
            faiss::MetricType metric = faiss::METRIC_L2,
            GpuIndexIVFFlatConfig config = GpuIndexIVFFlatConfig());

    ~GpuIndexIVFFlat() override;

    /// Reserve GPU memory in our inverted lists for this number of vectors
    void reserveMemory(size_t numVecs);

    /// Initialize ourselves from the given CPU index; will overwrite
    /// all data in ourselves
    void copyFrom(const faiss::IndexIVFFlat* index);

    /// NOTE: This function is used to initialize a GPU IVF-Flat index by loading only selected IVF lists.
    /// Initialize from a CPU index, but only load selected list IDs to GPU.
    /// All non-loaded lists (with data) are cached in cpuListCache_ for
    /// on-demand loading.
    void copyFromSelective(
            const faiss::IndexIVFFlat* index,
            const std::vector<idx_t>& listIds);

    /// Copy ourselves to the given CPU index; will overwrite all data
    /// in the index instance
    void copyTo(faiss::IndexIVFFlat* index) const;

    /// After adding vectors, one can call this to reclaim device memory
    /// to exactly the amount needed. Returns space reclaimed in bytes
    size_t reclaimMemory();

    /// Clears out all inverted lists, but retains the coarse centroid
    /// information
    void reset() override;

    /// Should be called if the user ever changes the state of the IVF coarse
    /// quantizer manually (e.g., substitutes a new instance or changes vectors
    /// in the coarse quantizer outside the scope of training)
    void updateQuantizer() override;

    /// Trains the coarse quantizer based on the given vector data
    void train(idx_t n, const float* x) override;

    void reconstruct_n(idx_t i0, idx_t n, float* out) const override;

    /// Override preassigned search to apply miss-policy behavior (AutoFetch /
    /// CpuOffload) in multi-index contexts such as IndexShardsIVF that call
    /// search_preassigned directly.
    void search_preassigned(
            idx_t n,
            const float* x,
            idx_t k,
            const idx_t* assign,
            const float* centroid_dis,
            float* distances,
            idx_t* labels,
            bool store_pairs,
            const SearchParametersIVF* params = nullptr,
            IndexIVFStats* stats = nullptr) const override;

    /// Configure how IVF list misses (for probed lists) are handled during
    /// search. See IvfListMissPolicy for details.
    ///
    /// This API is complementary to setAutoFetch():
    /// - setting missPolicy to AutoFetch will also enable auto-fetch;
    /// - setting missPolicy to Error or CpuOffload will disable auto-fetch.
    void setMissPolicy(IvfListMissPolicy policy);

    /// Return the current IVF list miss policy.
    IvfListMissPolicy getMissPolicy() const;

    /// NOTE: This function is used to evict a single IVF list (centroid) to CPU memory and free GPU memory
    /// Evict a single IVF list (centroid) to CPU memory and free GPU memory
    size_t evictCentroidToCpu(idx_t listId) override;

    /// NOTE: This function is used to load a single IVF list (centroid) from CPU memory back to GPU
    /// Load a single IVF list (centroid) from CPU memory back to GPU
    size_t loadCentroidToGpu(idx_t listId) override;

    /// NOTE: PIN T-3 — pin an oversized IVF list (one whose
    /// GPU-interleaved size exceeds the pool chunk size) to GPU via the
    /// bypass-pool AllocType::PinnedIVFOversized path. Once pinned:
    ///   - isListOnGpu(listId) returns true unconditionally
    ///   - evictCentroidToCpu(listId) refuses (returns 0, INV-PIN-4)
    ///   - shrink/expand/compact of the elastic pool never touch it
    ///     (INV-PIN-3 / -11)
    ///   - data is freed only when ~GpuIndexIVFFlat runs (via the normal
    ///     invlists destruction path → deallocMemory → PinnedIVFOversized
    ///     dealloc branch, INV-PIN-14)
    ///
    /// Contract:
    ///   - Caller must ensure the list fits in available GPU memory; on
    ///     cudaMalloc OOM this throws (Python caller in T-5 catches and
    ///     falls back to skip, INV-PIN-7).
    ///   - Calling twice on the same listId is safe (idempotent no-op).
    ///   - Calling on a list already loaded into the pool is a logic error
    ///     — caller must evict first if a migration is desired.
    ///
    /// Returns: bytes loaded (matches loadCentroidToGpu's return value).
    size_t pinOversizedList(idx_t listId);

    /// NOTE: PIN T-3 — query whether a list is pinned (has been
    /// allocated via pinOversizedList). Used by Python _chunk_aware_load
    /// (T-5) to build `protected` sets for eviction policies and by
    /// _print_initialization_stats (T-10) for log output.
    bool isListPinned(idx_t listId) const;

    /// NOTE: This function is used to evict multiple IVF lists (centroids) to CPU memory and free GPU memory
    /// Evict multiple IVF lists (centroids); returns reclaimed bytes per list
    std::vector<uint64_t> evictCentroidsToCpu(
            const std::vector<idx_t>& listIds) override;

    /// NOTE: This function is used to load multiple IVF lists (centroids) from CPU memory back to GPU
    /// Load multiple IVF lists (centroids); returns loaded bytes per list
    std::vector<uint64_t> loadCentroidsToGpu(
            const std::vector<idx_t>& listIds) override;

    /// Load IVF lists while preferring the retained low-budget backing
    /// extent. Falls back to the full pool if that extent cannot fit a list.
    std::vector<uint64_t> loadCentroidsToGpuInBackingExtent(
            const std::vector<idx_t>& listIds);

    /// Load IVF lists while preferring chunks introduced by the latest pool
    /// expansion. This keeps expansion-only data out of the backing extent so
    /// a later shrink can release those chunks without migrating hot lists.
    std::vector<uint64_t> loadCentroidsToGpuInFreshExtent(
            const std::vector<idx_t>& listIds);

    /// Move only requested resident lists that currently touch the latest
    /// expansion extent into the retained backing extent. Returns moved bytes
    /// per input list (zero means already fully backed). The operation is
    /// fail-closed if a list cannot be made fully resident in backing chunks.
    std::vector<uint64_t> moveCentroidsToBackingExtent(
            const std::vector<idx_t>& listIds);

    /// NOTE: DEPRECATED: Redundant with Infuma budget control.
    /// Use FaissConnector.set_memory_budget() via MemInfo SHM instead.
#ifndef SWIG
    [[deprecated("Use Infuma MemInfo SHM budget control instead")]]
#endif
    bool processSharedMemoryCommand(const char* shmName);

    //
    // Page-fault style auto-fetch management
    // NOTE: Below functions implement automatic load-on-demand
    // When a search finds that required centroid data is not on GPU,
    // it will automatically fetch from CPU cache (like a page fault handler)
    //

    /// Enable or disable automatic fetching of evicted lists during search
    /// When enabled, search will automatically load missing lists from CPU cache
    void setAutoFetch(bool enable);

    /// Check if auto-fetch is currently enabled
    bool isAutoFetchEnabled() const;

    /// Enable or disable no-copy eviction for lists that have valid CPU
    /// backing metadata. When enabled, such lists can be evicted without
    /// issuing a GPU->CPU copy; eviction will rely on external CPU backing
    /// recorded in CpuListCache. This mode assumes the external backing
    /// remains valid for the lifetime of this GPU index.
    void setNoCopyEvictEnabled(bool enable) override;

    /// Returns whether no-copy eviction is currently enabled.
    bool isNoCopyEvictEnabled() const override;

    /// Set an external CPU IndexIVFFlat as stable backing for no-copy eviction.
    /// Called after multi-GPU cloning to replace the dangling externalIndex_
    /// with a pointer to the original CPU index that outlives this GPU index.
    /// Validates dimension/nlist compatibility.
    void setExternalBacking(const faiss::IndexIVFFlat* backingIndex) override;

    /// Migrate a list from this GPU to another GpuIndexIVFFlat on a different GPU.
    /// Primary path: NVLink GPU-to-GPU direct copy (if peer access available).
    /// Fallback: evict from source (noCopyEvict) + load to target from CPU.
    /// Returns bytes transferred to target.
    /// NOT thread-safe with concurrent search(). Caller must synchronize.
    size_t migrateListTo(idx_t listId, GpuIndexIVFFlat* target);

    /// Check if a single IVF list (centroid) is currently on GPU
    bool isListOnGpu(idx_t listId) const override;

    /// Get the set of lists that are currently evicted (in CPU cache)
    std::vector<idx_t> getEvictedLists() const override;

    /// NOTE: cpu_offload high-RPS opt (C) —
    /// Return the eventually-consistent count of owned lists resident on
    /// GPU (regular pool + pinned). Used by cpuOffloadSearch_ fast-path
    /// and observability. Lock-free; acquire-ordered read. See
    /// docs/cpu_offload_highrps_AUDIT.md INV-CO-2..6.
    size_t getGpuResidentCount() const;

    /// NOTE: cpu_offload high-RPS opt (C) —
    /// Toggle the all-CPU fast-path in cpuOffloadSearch_ at runtime.
    /// Plumbed from FaissEnginConfig.cpu_offload_fastpath_enabled.
    /// See AUDIT INV-CO-7.
    void setCpuOffloadFastPathEnabled(bool enable);

    /// Experimental CpuOffload fallback threshold. When > 0 and a mixed
    /// GPU+CPU search would send less than this fraction of probes to GPU, the
    /// search skips the GPU side and delegates the full assignment to the CPU
    /// backing index. This keeps correctness by requiring the external backing
    /// to match the owned-list set.
    void setCpuOffloadMinGpuProbeFraction(double fraction);
    double getCpuOffloadMinGpuProbeFraction() const;

    /// Mixed CpuOffload optimization knobs. Compact removes side-local
    /// ``-1`` padding before dispatching GPU/CPU search_preassigned; overlap
    /// runs the GPU side concurrently with the CPU backing search; scratch
    /// reuses per-index temporary host buffers under evictionMutex_.
    void setCpuOffloadCompactMixedEnabled(bool enable);
    bool getCpuOffloadCompactMixedEnabled() const;
    void setCpuOffloadOverlapMixedEnabled(bool enable);
    bool getCpuOffloadOverlapMixedEnabled() const;
    void setCpuOffloadScratchEnabled(bool enable);
    bool getCpuOffloadScratchEnabled() const;

    /// Experimental control for the external CPU backing's IndexIVF
    /// parallel_mode. -1 leaves the backing untouched; 0 restores Faiss default;
    /// 3 enables query-level parallelism inside search_preassigned.
    void setCpuOffloadExternalParallelMode(int mode);
    int getCpuOffloadExternalParallelMode() const;

    /// Hint to prefetch the given IVF lists to GPU memory asynchronously.
    /// MVP: synchronous load gated by prefetchEnabled_ flag for ablation study.
    void prefetchLists(const std::vector<idx_t>& listIds) override;

    /// Enable/disable prefetch for ablation study.
    void setPrefetchEnabled(bool enable);
    bool isPrefetchEnabled() const;

    /// Return per-list activation statistics as a flat vector:
    /// [list_id0, probe_count0, load_count0, last_probe_ts0,
    ///  list_id1, probe_count1, load_count1, last_probe_ts1, ...]
    /// Timestamps are monotonic but otherwise implementation-defined.
    std::vector<uint64_t> getActivationStatsFlatVector() const;

    /// Reset all per-list activation statistics to zero.
    void resetActivationStats();

    /// Apply half-life decay to probeCount values, making LFU eviction
    /// favor recently-accessed lists over historically-hot-but-now-cold ones.
    /// Call periodically (e.g., every N searches or from a management timer).
    void decayActivationStats();

    /// Advance the configured activation-decay clock after one backend search.
    /// Both search() and direct search_preassigned() paths must call this.
    void maybeDecayActivationStats_();

    /// Set the decay interval: decayActivationStats() is auto-called
    /// every N search invocations. 0 = disabled (manual only). Default: 0.
    void setActivationDecayInterval(uint64_t searchCount);
    uint64_t getActivationDecayInterval() const;

    /// Get statistics about auto-fetch operations (for debugging/profiling)
    struct AutoFetchStats {
        uint64_t totalFetches;      // Total number of auto-fetch operations
        uint64_t totalListsFetched; // Total number of lists fetched
        uint64_t totalBytesFetched; // Total bytes fetched from CPU
    };
    AutoFetchStats getAutoFetchStats() const;

    /// Reset auto-fetch statistics
    void resetAutoFetchStats();

    /// Accumulated timing breakdown for CpuOffload searches. Time fields are
    /// wall-clock nanoseconds measured only while CpuOffload profiling is
    /// enabled; enabling profiling synchronizes the GPU stream around GPU-side
    /// stages so those timings include actual device work, not just kernel
    /// enqueue latency.
    struct CpuOffloadStats {
        uint64_t totalSearches = 0;
        uint64_t searchImplSearches = 0;
        uint64_t searchPreassignedSearches = 0;
        uint64_t fastPathSearches = 0;
        uint64_t partitionedSearches = 0;
        uint64_t gpuOnlySearches = 0;
        uint64_t cpuOnlySearches = 0;
        uint64_t mixedSearches = 0;
        uint64_t emptySearches = 0;
        uint64_t totalQueries = 0;
        uint64_t totalProbes = 0;
        uint64_t gpuProbes = 0;
        uint64_t cpuProbes = 0;
        uint64_t ignoredProbes = 0;
        uint64_t outputValues = 0;
        uint64_t lockWaitNs = 0;
        uint64_t hostQueryCopyNs = 0;
        uint64_t coarseQuantizationNs = 0;
        uint64_t activationRecordNs = 0;
        uint64_t partitionNs = 0;
        uint64_t stagingAllocNs = 0;
        uint64_t gpuSearchNs = 0;
        uint64_t cpuSearchNs = 0;
        uint64_t mergeNs = 0;
        uint64_t outputCopyNs = 0;
        uint64_t helperTotalNs = 0;
        uint64_t searchImplTotalNs = 0;
        uint64_t searchPreassignedTotalNs = 0;
        uint64_t fastPathCpuSearchNs = 0;
        uint64_t gpuSideNprobeMax = 0;
        uint64_t cpuSideNprobeMax = 0;
        uint64_t gpuPaddingProbesRemoved = 0;
        uint64_t cpuPaddingProbesRemoved = 0;
        uint64_t compactBuildNs = 0;
        uint64_t mixedCompactSearches = 0;
        uint64_t compactEnabled = 0;
        uint64_t gpuSideWallNs = 0;
        uint64_t cpuSideWallNs = 0;
        uint64_t sideOverlapWaitNs = 0;
        uint64_t mixedOverlapWallNs = 0;
        uint64_t overlapEnabled = 0;
        uint64_t overlapEffectiveSavedNs = 0;
        uint64_t scratchEnabled = 0;
        uint64_t scratchReusedBytes = 0;
        uint64_t scratchCapacityBytes = 0;
        uint64_t scratchGrowNs = 0;
    };

    /// Enable/disable CpuOffload timing. Disabled by default to avoid stream
    /// synchronization overhead in production searches.
    void setCpuOffloadProfilingEnabled(bool enable);
    bool isCpuOffloadProfilingEnabled() const;

    /// Get/reset accumulated CpuOffload timing counters.
    CpuOffloadStats getCpuOffloadStats() const;
    void resetCpuOffloadStats();

    /// Return per-list data sizes in bytes (codes + indices) for all nlist
    /// lists. Works for both GPU-resident and CPU-cached (evicted) lists.
    /// Uses externalIndex_ when available; falls back to GPU-side list info.
    std::vector<size_t> getListDataSizes() const;

    /// Return a flat [listId, gpuPtr, bytes, ...] array for all IVF lists
    /// currently resident on this shard's GPU.
    ///
    /// Triple layout per list: listId (int64), gpuPtr (int64, reinterpreted
    /// from void*), bytes (int64). Chosen to match the shape of
    /// ``getActivationStatsFlatVector`` for consistent SWIG exposure.
    ///
    /// Used by the coordinated-shrink layout RPC (T-E) to atomically pair
    /// each resident list with its owning pool chunk (match via
    /// ``chunk.base <= gpuPtr < chunk.base + chunk.size``). Holds
    /// ``evictionMutex_`` while enumerating ``gpuPtrToListId_`` (INV-6) so
    /// the caller receives a consistent snapshot even when background
    /// eviction/fetch callbacks are active.
    std::vector<int64_t> getResidentListPtrs() const;

    // NOTE: Configure the eviction/fetch strategy used by pool
    // resize callbacks. Default is LRU (least-recently-probed first).
    void setPoolEvictionStrategy(PoolEvictionStrategy s);
    PoolEvictionStrategy getPoolEvictionStrategy() const;

    // NOTE: Options and stats for the rebalance() operation
    struct RebalanceOptions {
        /// Target fraction of pool budget to fill with IVF lists (0.0 ~ 1.0).
        /// Remaining fraction acts as headroom for search and auto-fetch traffic.
        float targetGpuFillFraction = 0.8f;

        /// Minimum free bytes to leave in pool after loading (emergency headroom).
        size_t reserveBytes = 0;

        /// Sorting criterion: true = sort by probe_count (frequency); false = by last_probe_ts (recency)
        bool sortByFrequency = true;

        /// Override pool total bytes for budget calculation.
        /// 0 = auto-detect from getPreallocPoolStats(). Must be set if no preallocated pool.
        size_t overridePoolTotalBytes = 0;

        /// IVF allocation placement: 0=any, 1=retained backing extent,
        /// 2=releasable chunks introduced by expansion.
        int allocationDomain = 0;

        /// Before loading, relocate target-resident lists that touch the fresh
        /// extent into backing. Used by the pre-shrink preparation barrier.
        bool promoteTargetToBacking = false;

        /// If non-zero, redefine backing as the oldest exact physical prefix
        /// of this size before promotion. This makes arbitrary shrink targets
        /// representable without moving already well-placed target lists.
        size_t prepareBackingExtentBytes = 0;
    };

    struct RebalanceStats {
        size_t listsEvicted = 0;           ///< Number of lists moved GPU -> CPU
        size_t listsFetched = 0;           ///< Number of lists moved CPU -> GPU
        size_t bytesFreed = 0;             ///< GPU bytes freed by evictions
        size_t bytesLoaded = 0;            ///< GPU bytes consumed by fetches
        size_t listsOnGpu = 0;             ///< Number of lists on GPU after rebalance
        size_t totalListsWithData = 0;     ///< Total lists with non-zero data
        float actualGpuFillFraction = 0.f; ///< Achieved fill fraction
        bool budgetEstimated = false;      ///< true if pool stats were unavailable
    };

    /// Rebalance IVF lists between GPU and CPU based on access statistics
    /// and current memory pool constraints.
    ///
    /// This function:
    ///   1. Queries pool stats to determine the available GPU budget.
    ///   2. Ranks all non-empty lists by access frequency (probe_count) or recency.
    ///   3. Selects the hottest lists that fit within the budget.
    ///   4. Evicts cold lists from GPU, fetches hot lists from CPU cache.
    ///
    /// NOTE: Not thread-safe with concurrent search().
    /// Call during idle periods or under external synchronization.
    RebalanceStats rebalance();
    RebalanceStats rebalance(const RebalanceOptions& opts);

    /// Command-bound terminal state for a pool-budget performance effect.
    /// Capacity convergence is published separately by ShmControlBlock.  This
    /// state covers the IVF resize worker plus the synchronous hotness
    /// rebalance barrier driven by FaissSocketServer.
    struct BudgetEffectState {
        uint64_t generation = 0;
        uint64_t targetBytes = 0;
        uint64_t pendingShrinkBytes = 0;
        uint64_t pendingFetchBytes = 0;
        uint64_t workerInFlight = 0;
        uint64_t completedGeneration = 0;
        bool armed = false;
    };

    /// Arm a new effect barrier before MemInfo.total_size is mutated. Returns
    /// false when prior resize work is still pending/in-flight or generation
    /// is invalid. The caller must serialize budget commands.
    bool beginBudgetEffect(uint64_t generation, size_t targetBytes);

    /// Close the barrier after exact capacity, deferred resize work, and the
    /// synchronous hotness rebalance have completed. Returns false unless the
    /// generation still matches and pending/in-flight work is exactly zero.
    bool completeBudgetEffect(uint64_t generation);

    /// Cancel a failed/rolled-back command without discarding native pending
    /// work. A later begin remains fail-closed until that work drains.
    void cancelBudgetEffect(uint64_t generation);

    /// Lock-free snapshot consumed through a flat SWIG vector.
    BudgetEffectState getBudgetEffectState() const;

   protected:
    /// Internal helper: fetch missing lists for a search operation
    /// Returns the number of lists fetched
    size_t fetchMissingListsForSearch_(const std::vector<idx_t>& listIds);

    /// Internal list-residency helpers. Callers must hold evictionMutex_.
    size_t evictCentroidToCpuUnlocked_(
            idx_t listId, bool defaultStreamAlreadySynced = false);
    size_t loadCentroidToGpuUnlocked_(idx_t listId);
    std::vector<uint64_t> loadCentroidsToGpuInDomain_(
            const std::vector<idx_t>& listIds, int allocationDomain);
    bool isListOnGpuUnlocked_(idx_t listId) const;
    bool ownsListUnlocked_(idx_t listId) const;
    void setListOwnedUnlocked_(idx_t listId, bool owned);

    /// Drain pool resize work that was deferred by pool callbacks. The
    /// per-index resize worker owns this heavy path; search threads only keep
    /// activation decay in their epilogue. Shrink wins over fetch because
    /// budget correctness is stricter than opportunistic warm-loading.
    void drainDeferredResizeWork_();
    void startResizeWorker_();
    void stopResizeWorker_();
    void notifyResizeWorker_();
    void resizeWorkerLoop_();
    void enqueueDeferredShrink_(size_t bytesNeeded);
    /// Returns true only when fetch work was queued. Command-correlated
    /// resizes skip this opportunistic path and use the exact final rebalance.
    bool enqueueDeferredFetch_(size_t bytesAvailable);

    /// Wait for a StandardGpuResources shrink barrier before entering search.
    /// Existing searches finish naturally; newly admitted searches pause here so
    /// shrink callbacks can acquire evictionMutex_ without starvation.
    void waitForPoolShrinkBarrier_() const;

    /// Override searchImpl_ to inject auto-fetch logic before search
    void searchImpl_(
            idx_t n,
            const float* x,
            int k,
            float* distances,
            idx_t* labels,
            const SearchParameters* params) const override;

    /// Override addImpl_ to enforce external-backing invariants when
    /// no-copy eviction is enabled.
    void addImpl_(idx_t n, const float* x, const idx_t* ids) override;

    /// CpuOffload search helper shared by search_preassigned and searchImpl_.
    /// Partitions coarseIndices into GPU-resident and CPU-cached lists,
    /// searches both sides, and merges results.
    void cpuOffloadSearch_(
            idx_t n,
            const float* x,
            idx_t k,
            const idx_t* coarseIndices,
            const float* coarseDistances,
            int use_nprobe,
            float* distances,
            idx_t* labels,
            const SearchParametersIVF* params,
            CpuOffloadStats* statsDelta = nullptr) const;

    /// Merge one search's CpuOffload timing into the accumulated counters.
    void mergeCpuOffloadStats_(const CpuOffloadStats& delta) const;

    void applyCpuOffloadExternalParallelMode_() const;

    struct ListAllocEstimate_ {
        idx_t listId = -1;
        idx_t numVecs = 0;
        size_t dataBytes = 0;
        size_t indexBytes = 0;
        size_t totalBytes = 0;
        size_t maxAllocBytes = 0;
        bool valid = false;
    };

    /// Estimate pool allocation bytes needed to load a list.
    ListAllocEstimate_ estimateListAlloc_(idx_t listId) const;

    /// Estimate GPU bytes needed to load a list from CPU cache.
    size_t estimateListGpuBytes_(idx_t listId) const;

   protected:
    /// Initialize appropriate index
    void setIndex_(
            GpuResources* resources,
            int dim,
            int nlist,
            faiss::MetricType metric,
            float metricArg,
            bool useResidual,
            /// Optional ScalarQuantizer
            faiss::ScalarQuantizer* scalarQ,
            bool interleavedLayout,
            IndicesOptions indicesOptions,
            MemorySpace space);

   protected:
    /// Our configuration options
    const GpuIndexIVFFlatConfig ivfFlatConfig_;

    /// Desired inverted list memory reservation
    size_t reserveMemoryVecs_;

    /// Instance that we own; contains the inverted lists
    std::shared_ptr<IVFFlat> index_;

    /// Optional CPU IndexIVFFlat that serves as an external backing store
    /// for IVF lists when using copyFrom/copyFromSelective and no-copy eviction.
    /// LIFETIME REQUIREMENT: This pointer is non-owning; the caller must ensure
    /// the CPU index outlives this GPU index. Both copyFrom() and
    /// copyFromSelective() auto-set this pointer and enable no-copy eviction.
    /// When set, evictCentroidToCpu() skips GPU->CPU data transfer and relies
    /// on this backing; loadCentroidToGpu() reads data from it.
    /// outlives this GPU index if external backing is used.
    const faiss::IndexIVFFlat* externalIndex_ = nullptr;

   /// NOTE: This struct is used to cache the CPU-encoded data and indices of a single IVF list
   private:
    enum class CpuCacheBackingType : uint8_t {
        /// Cache owns an internal copy of codes/ids bytes
        InternalCopy = 0,
        /// Cache entry describes external CPU storage (e.g., a CPU IndexIVFFlat)
        ExternalInvlists = 1
    };

    enum class CpuCacheState : uint8_t {
        /// GPU data and CPU backing are known to be identical
        Clean = 0,
        /// GPU data may be newer than CPU backing; no-copy eviction is unsafe
        Dirty = 1
    };

    struct CpuListCache {
        CpuCacheBackingType backingType = CpuCacheBackingType::InternalCopy;
        CpuCacheState state = CpuCacheState::Clean;

        // When backingType == ExternalInvlists, externalIndex + externalListId
        // describe where the CPU data lives. The external index must outlive
        // this GPU index; otherwise behavior is undefined.
        const faiss::IndexIVFFlat* externalIndex = nullptr;
        idx_t externalListId = -1;

        // When backingType == InternalCopy, codes/ids own the cached bytes.
        std::vector<uint8_t> codes;
        std::vector<idx_t> ids;
    };

    std::unordered_map<idx_t, CpuListCache> cpuListCache_;

    /// Authoritative ownership mask for this shard. External CPU backing may be
    /// stale after inter-GPU migration, so search/evict must not infer
    /// ownership from externalIndex_->invlists->list_size(listId).
    std::vector<uint8_t> ownedListMask_;

    /// True only while externalIndex_ is known to contain exactly the owned
    /// non-empty lists for this shard. Inter-GPU migration invalidates that
    /// property on both source and destination, disabling the all-CPU fast path
    /// that delegates an unfiltered assign array directly to externalIndex_.
    bool externalBackingMatchesOwnerSet_ = true;

    /// NOTE: PIN T-3 — Set of list IDs pinned via
    /// pinOversizedList(). A separate set (not a flag on CpuListCache) so
    /// the pin state is authoritative regardless of cache presence. Read
    /// by evictCentroidToCpu / isListOnGpu / isListPinned; written only
    /// by pinOversizedList under the caller-serialized init flow (startup
    /// single-thread per engine). No mutex needed for that usage; if T-5
    /// ever moves pinning into a concurrent path, revisit.
    std::unordered_set<idx_t> pinnedListIds_;

    /// NOTE: cpu_offload high-RPS optimization (C) —
    /// Count of owned lists currently resident on GPU (regular pool lists +
    /// pinned lists). Kept lock-free and eventually-consistent with
    /// loadCentroidToGpu / evictCentroidToCpu / pinOversizedList. Read by
    /// cpuOffloadSearch_ fast-path to short-circuit partition/dual-search/
    /// merge when the shard has zero GPU residency. See
    /// docs/cpu_offload_highrps_AUDIT.md INV-CO-2..6.
    ///
    /// Acquire/release ordering is sufficient: a stale zero-read only causes
    /// the fast-path to fall through to the full path (correctness-neutral);
    /// a stale non-zero-read causes the full path to run (also correct).
    mutable std::atomic<size_t> gpuResidentCount_{0};

    /// NOTE: cpu_offload high-RPS optimization (C) —
    /// Runtime switch for the all-CPU fast-path in cpuOffloadSearch_.
    /// Default ON; Python engine __init__ reads FaissEnginConfig.
    /// ``cpu_offload_fastpath_enabled`` and calls
    /// ``setCpuOffloadFastPathEnabled`` on each shard. When false, the
    /// fast-path branch never fires — preserves the pre-(C) full path
    /// for debugging / A-B testing. See AUDIT INV-CO-7.
    std::atomic<bool> cpuOffloadFastPathEnabled_{true};

    /// Experimental low-GPU-hit fallback. Disabled at 0.0.
    std::atomic<double> cpuOffloadMinGpuProbeFraction_{0.0};

    std::atomic<bool> cpuOffloadCompactMixedEnabled_{true};
    std::atomic<bool> cpuOffloadOverlapMixedEnabled_{true};
    std::atomic<bool> cpuOffloadScratchEnabled_{true};

    /// Experimental externalIndex_->parallel_mode override. -1 = untouched.
    std::atomic<int> cpuOffloadExternalParallelMode_{-1};

    /// NOTE: Auto-fetch (page-fault style) management members
    /// Current policy for handling IVF list misses during search.
    IvfListMissPolicy missPolicy_ = IvfListMissPolicy::Error;

    /// When true, lists that have valid external CPU backing and are marked
    /// clean may be evicted without issuing a GPU->CPU copy.
    bool allowNoCopyEvict_ = false;

    /// Statistics for auto-fetch operations
    mutable AutoFetchStats autoFetchStats_ = {0, 0, 0};

    /// CpuOffload timing/profiling state. Protected by its own mutex so stats
    /// reads/resets do not depend on the IVF eviction mutex.
    std::atomic<bool> cpuOffloadProfilingEnabled_{false};
    mutable std::mutex cpuOffloadStatsMutex_;
    mutable CpuOffloadStats cpuOffloadStats_;

    struct CpuOffloadScratch_ {
        std::vector<idx_t> assignGpu;
        std::vector<idx_t> assignCpu;
        std::vector<idx_t> compactAssignGpu;
        std::vector<idx_t> compactAssignCpu;
        std::vector<float> compactDistGpu;
        std::vector<float> compactDistCpu;
        std::vector<float> sideDistancesGpu;
        std::vector<idx_t> sideLabelsGpu;
        std::vector<float> sideDistancesCpu;
        std::vector<idx_t> sideLabelsCpu;
        std::vector<float> finalDistances;
        std::vector<idx_t> finalLabels;
    };
    mutable CpuOffloadScratch_ cpuOffloadScratch_;

    /// Prefetch flag for ablation study (default off)
    bool prefetchEnabled_ = false;

    /// Deferred shrink bytes: pool callbacks record the largest pending
    /// release request here. The resize worker drains it before any fetch
    /// prewarm work.
    std::atomic<size_t> pendingShrinkBytes_{0};

    /// Deferred fetch bytes: pool expand callbacks record opportunistic
    /// prewarm capacity here. The resize worker may drop or delay this under
    /// shrink pressure.
    std::atomic<size_t> pendingFetchBytes_{0};

    /// Budget-effect barrier. ``generation`` is allocated by the component
    /// socket server and armed before the corresponding SHM budget write.
    /// The resize worker invalidates completedGeneration whenever new work is
    /// queued; completeBudgetEffect is the only writer that publishes a
    /// non-zero completed generation.
    std::atomic<uint64_t> budgetEffectGeneration_{0};
    std::atomic<uint64_t> budgetEffectTargetBytes_{0};
    std::atomic<uint64_t> budgetEffectCompletedGeneration_{0};
    std::atomic<uint64_t> budgetEffectWorkerInFlight_{0};
    std::atomic<bool> budgetEffectArmed_{false};

    /// Serialize short pending/in-flight transitions. The worker never holds
    /// this mutex while doing eviction/fetch work. The sequence is odd during
    /// a transition and even while snapshots are stable, preventing a reader
    /// from combining pending=0 mid-drain with workerInFlight=0 post-requeue.
    mutable std::mutex budgetEffectStateMutex_;
    std::atomic<uint64_t> budgetEffectStateSequence_{0};

    /// Per-index background worker for resize maintenance. It keeps request
    /// threads off heavy fetch/evict work while preserving the same
    /// evictionMutex_ serialization used by search and chunk callbacks.
    std::mutex resizeWorkerMutex_;
    std::condition_variable resizeWorkerCv_;
    std::thread resizeWorkerThread_;
    bool resizeWorkerStop_ = false;
    bool resizeWorkerStarted_ = false;

    /// Internal helper to (re)initialize activation statistics storage.
    void initActivationStats_();

    /// Internal helpers to record per-list probe/load events.
    void recordListProbe_(idx_t listId);
    void recordListProbes_(
            const idx_t* listIds,
            size_t count,
            bool ownedOnly);
    void recordListLoad_(idx_t listId);

    struct ListActivationCounters {
        std::atomic<uint64_t> probeCount;
        std::atomic<uint64_t> loadCount;
        std::atomic<uint64_t> lastProbeTs;

        ListActivationCounters()
                : probeCount(0), loadCount(0), lastProbeTs(0) {}

        ListActivationCounters(const ListActivationCounters&) = delete;
        ListActivationCounters& operator=(const ListActivationCounters&) = delete;
    };

    std::unique_ptr<ListActivationCounters[]> listActivationStats_;

    struct ListResidencyScoreCacheEntry {
        std::atomic<uintptr_t> residentGpuPtr;
        std::atomic<uintptr_t> residentIndexGpuPtr;
        std::atomic<uint64_t> residentAllocBytes;
        std::atomic<uint64_t> residentDataBytes;
        std::atomic<uint64_t> residentIndexBytes;

        ListResidencyScoreCacheEntry()
                : residentGpuPtr(0),
                  residentIndexGpuPtr(0),
                  residentAllocBytes(0),
                  residentDataBytes(0),
                  residentIndexBytes(0) {}

        ListResidencyScoreCacheEntry(
                const ListResidencyScoreCacheEntry&) = delete;
        ListResidencyScoreCacheEntry& operator=(
                const ListResidencyScoreCacheEntry&) = delete;
    };

    std::unique_ptr<ListResidencyScoreCacheEntry[]> listResidencyScoreCache_;
    size_t listResidencyScoreCacheSize_ = 0;

    void initResidencyScoreCache_();
    void clearResidencyScoreCache_();
    void clearResidencyScoreCacheEntry_(idx_t listId);
    void publishResidencyScoreCache_(idx_t listId);

    /// Auto-decay: decayActivationStats() is called every N search invocations.
    /// 0 = disabled (manual only).
    uint64_t activationDecayInterval_ = 0;
    /// Counter: incremented each searchImpl_ call; triggers decay when it
    /// reaches activationDecayInterval_.
    std::atomic<uint64_t> searchCountSinceDecay_{0};

    static constexpr uint32_t kIpcMagic = 0x4956464c; // "IVFL"
    static constexpr uint32_t kIpcVersion = 1;
    static constexpr uint32_t kIpcStateIdle = 0;
    static constexpr uint32_t kIpcStatePending = 1;
    static constexpr uint32_t kIpcStateDone = 2;
    static constexpr uint32_t kIpcStateError = 3;
    static constexpr uint32_t kIpcOpEvict = 1;
    static constexpr uint32_t kIpcOpLoad = 2;

    struct IpcCommand {
        uint32_t magic;
        uint32_t version;
        std::atomic<uint32_t> state;
        std::atomic<uint32_t> opcode;
        std::atomic<int64_t> listId;
        std::atomic<int64_t> result;
    };

    // NOTE: Mutex guards concurrent eviction/fetch against search.
    // Legacy pool callbacks may defer with try_to_lock; chunk-aware shrink
    // callbacks block because no-copy eviction still mutates residency metadata
    // and must reliably clear fully-free chunks for shrink.
    mutable std::mutex evictionMutex_;

    // NOTE: Policy-based eviction/fetch for pool resize callbacks.
    // Strategy is controlled by poolEvictionStrategy_.
    size_t evictForBytes_(size_t bytesNeeded);
    size_t fetchForBytes_(size_t bytesAvailable);

    PoolEvictionStrategy poolEvictionStrategy_ = PoolEvictionStrategy::LRU;

    /// Reverse index: GPU data pointer -> IVF list ID.
    /// Enables O(log N + k) chunk-range queries in chunk callbacks.
    /// std::map gives O(log N) insert/erase/lower_bound (vs O(N) for sorted vector).
    /// Maintained by evict/load paths and rebuildGpuPtrToListId_.
    std::map<const void*, idx_t> gpuPtrToListId_;

    /// Rebuild gpuPtrToListId_ from scratch by scanning all GPU-resident lists.
    void rebuildGpuPtrToListId_();

    /// Incremental maintenance helpers for gpuPtrToListId_.
    void eraseFromGpuPtrIndex_(idx_t listId);
    void insertToGpuPtrIndex_(idx_t listId);

    /// NOTE: cpu_offload high-RPS opt (C) —
    /// Recompute gpuResidentCount_ from authoritative state (scans
    /// isListOnGpu(i) for i in [0, nlist)). Called from copyFrom,
    /// copyFromSelective, and reset, where the residency state is
    /// established outside of the load/evict increment paths.
    void recomputeGpuResidentCount_();
};

} // namespace gpu
} // namespace faiss
