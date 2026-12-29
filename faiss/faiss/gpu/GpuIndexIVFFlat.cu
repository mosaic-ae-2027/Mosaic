/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <faiss/IndexFlat.h>
#include <faiss/IndexIVFFlat.h>
#include <faiss/gpu/GpuIndexFlat.h>
#include <faiss/gpu/GpuIndexIVFFlat.h>
#include <faiss/gpu/GpuResources.h>
#include <faiss/gpu/StandardGpuResources.h>  // PIN T-3: setPinOversizedMode TLS toggle
#include <faiss/gpu/utils/DeviceUtils.h>
#include <faiss/gpu/impl/IVFFlat.cuh>
#include <faiss/gpu/utils/CopyUtils.cuh>
#include <faiss/gpu/utils/Float16.cuh>
#include <faiss/utils/Heap.h>

#if defined USE_NVIDIA_CUVS
#include <cuvs/neighbors/ivf_flat.hpp>
#include <faiss/gpu/utils/CuvsUtils.h>
#include <faiss/gpu/impl/CuvsIVFFlat.cuh>
#endif

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <future>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_set>

namespace faiss {
namespace gpu {

GpuIndexIVFFlat::GpuIndexIVFFlat(
        GpuResourcesProvider* provider,
        const faiss::IndexIVFFlat* index,
        GpuIndexIVFFlatConfig config)
        : GpuIndexIVF(
                  provider,
                  index->d,
                  index->metric_type,
                  index->metric_arg,
                  index->nlist,
                  config),
          ivfFlatConfig_(config),
          reserveMemoryVecs_(0) {
    // Initialize miss policy from config; by default, preserve historical
    // behavior (Error) unless the caller explicitly requests otherwise.
    missPolicy_ = ivfFlatConfig_.missPolicy;
    initActivationStats_();
    copyFrom(index);
    startResizeWorker_();
}

GpuIndexIVFFlat::GpuIndexIVFFlat(
        GpuResourcesProvider* provider,
        int dims,
        idx_t nlist,
        faiss::MetricType metric,
        GpuIndexIVFFlatConfig config)
        : GpuIndexIVF(provider, dims, metric, 0, nlist, config),
          ivfFlatConfig_(config),
          reserveMemoryVecs_(0) {
    missPolicy_ = ivfFlatConfig_.missPolicy;
    initActivationStats_();
    // We haven't trained ourselves, so don't construct the IVFFlat
    // index yet
    startResizeWorker_();
}

GpuIndexIVFFlat::GpuIndexIVFFlat(
        GpuResourcesProvider* provider,
        Index* coarseQuantizer,
        int dims,
        idx_t nlist,
        faiss::MetricType metric,
        GpuIndexIVFFlatConfig config)
        : GpuIndexIVF(
                  provider,
                  coarseQuantizer,
                  dims,
                  metric,
                  0,
                  nlist,
                  config),
          ivfFlatConfig_(config),
          reserveMemoryVecs_(0) {
    missPolicy_ = ivfFlatConfig_.missPolicy;
    initActivationStats_();
    // We could have been passed an already trained coarse quantizer. There is
    // no other quantizer that we need to train, so this is sufficient
    if (this->is_trained) {
        FAISS_ASSERT(this->quantizer);
        setIndex_(
                resources_.get(),
                this->d,
                this->nlist,
                this->metric_type,
                this->metric_arg,
                false,   // no residual
                nullptr, // no scalar quantizer
                ivfFlatConfig_.interleavedLayout,
                ivfFlatConfig_.indicesOptions,
                config_.memorySpace);
        baseIndex_ = std::static_pointer_cast<IVFBase, IVFFlat>(index_);
        updateQuantizer();
    }
    startResizeWorker_();
}

GpuIndexIVFFlat::~GpuIndexIVFFlat() {
    // Stop the worker before unregistering callbacks and releasing index state;
    // queued resize work captures this object.
    stopResizeWorker_();
    if (resources_) {
        resources_->unregisterPoolEvictionCallback(config_.device);
        resources_->unregisterPoolFetchCallback(config_.device);
        resources_->unregisterChunkActivationCallback(config_.device);
        resources_->unregisterChunkEvictionCallback(config_.device);
    }
}

void GpuIndexIVFFlat::reserveMemory(size_t numVecs) {
    DeviceScope scope(config_.device);

    if (should_use_cuvs(config_)) {
        FAISS_THROW_MSG(
                "Pre-allocation of IVF lists is not supported with cuVS enabled.");
    }

    reserveMemoryVecs_ = numVecs;
    if (index_) {
        index_->reserveMemory(numVecs);
    }
}

void GpuIndexIVFFlat::copyFrom(const faiss::IndexIVFFlat* index) {
    DeviceScope scope(config_.device);

    // This will copy GpuIndexIVF data such as the coarse quantizer
    GpuIndexIVF::copyFrom(index);

    // Clear out our old data
    index_.reset();
    cpuListCache_.clear();
    gpuPtrToListId_.clear();
    clearResidencyScoreCache_();
    ownedListMask_.clear();
    externalBackingMatchesOwnerSet_ = true;
    // (C) INV-CO-2: residency state has been zeroed; count resets to 0 and
    // will be recomputed at the end of this function.
    gpuResidentCount_.store(0, std::memory_order_release);

    // skip base class allocations if cuVS is enabled
    if (!should_use_cuvs(config_)) {
        baseIndex_.reset();
    }

    // The other index might not be trained
    if (!index->is_trained) {
        FAISS_ASSERT(!is_trained);
        externalIndex_ = nullptr;
        allowNoCopyEvict_ = false;
        return;
    }

    // Otherwise, we can populate ourselves from the other index
    FAISS_ASSERT(is_trained);

    // Copy our lists as well
    setIndex_(
            resources_.get(),
            d,
            nlist,
            index->metric_type,
            index->metric_arg,
            false,   // no residual
            nullptr, // no scalar quantizer
            ivfFlatConfig_.interleavedLayout,
            ivfFlatConfig_.indicesOptions,
            config_.memorySpace);
    baseIndex_ = std::static_pointer_cast<IVFBase, IVFFlat>(index_);
    updateQuantizer();

    // Copy all of the IVF data
    index_->copyInvertedListsFrom(index->invlists);
    ownedListMask_.assign(static_cast<size_t>(nlist), uint8_t{0});
    if (index->invlists) {
        for (idx_t listId = 0; listId < nlist; ++listId) {
            if (index->invlists->list_size(listId) > 0) {
                ownedListMask_[static_cast<size_t>(listId)] = uint8_t{1};
            }
        }
    }
    externalBackingMatchesOwnerSet_ = true;

    // The source CPU index is an identical backing store for all IVF lists.
    // Enable no-copy eviction so future evictions skip GPU->CPU data transfer.
    if (ivfFlatConfig_.noCopyEvict) {
        externalIndex_ = index;
        allowNoCopyEvict_ = true;
        applyCpuOffloadExternalParallelMode_();
    } else {
        externalIndex_ = nullptr;
        allowNoCopyEvict_ = false;
    }
    rebuildGpuPtrToListId_();

    initActivationStats_();
    // (C) INV-CO-2: data was loaded via copyInvertedListsFrom (bypasses
    // loadCentroidToGpu), so synchronize the counter with authoritative state.
    recomputeGpuResidentCount_();
}

void GpuIndexIVFFlat::copyFromSelective(
        const faiss::IndexIVFFlat* index,
        const std::vector<idx_t>& listIds) {
    DeviceScope scope(config_.device);

    FAISS_THROW_IF_NOT_MSG(index, "copyFromSelective: index must not be null");

    // Record external CPU backing index for later no-copy eviction and loads.
    externalIndex_ = index;
    allowNoCopyEvict_ = true;
    applyCpuOffloadExternalParallelMode_();

    // This will copy GpuIndexIVF data such as the coarse quantizer
    GpuIndexIVF::copyFrom(index);

    // Clear out our old data
    index_.reset();

    // skip base class allocations if cuVS is enabled
    if (!should_use_cuvs(config_)) {
        baseIndex_.reset();
    }
    cpuListCache_.clear();
    gpuPtrToListId_.clear();
    ownedListMask_.clear();
    clearResidencyScoreCache_();
    externalBackingMatchesOwnerSet_ = true;
    // (C) INV-CO-2: cleared residency — reset the counter here. Will be
    // recomputed at the end of this function after preload is done.
    gpuResidentCount_.store(0, std::memory_order_release);

    // The other index might not be trained
    if (!index->is_trained) {
        FAISS_ASSERT(!is_trained);
        return;
    }

    // Otherwise, we can populate ourselves from the other index
    FAISS_ASSERT(is_trained);

    // Copy our lists as well
    setIndex_(
            resources_.get(),
            d,
            nlist,
            index->metric_type,
            index->metric_arg,
            false,   // no residual
            nullptr, // no scalar quantizer
            ivfFlatConfig_.interleavedLayout,
            ivfFlatConfig_.indicesOptions,
            config_.memorySpace);
    baseIndex_ = std::static_pointer_cast<IVFBase, IVFFlat>(index_);
    updateQuantizer();

    auto* invlists = index->invlists;
    FAISS_THROW_IF_NOT_MSG(
            invlists, "copyFromSelective: source index has no invlists");
    FAISS_THROW_IF_NOT_MSG(
            invlists->nlist == nlist,
            "copyFromSelective: invlists nlist mismatch");

    std::unordered_set<idx_t> listsToLoad;
    listsToLoad.reserve(listIds.size());
    for (auto listId : listIds) {
        FAISS_THROW_IF_NOT_FMT(
                listId >= 0 && listId < nlist,
                "copyFromSelective: list %ld out of bounds (%ld lists total)",
                listId,
                nlist);
        listsToLoad.insert(listId);
    }

    ownedListMask_.assign(static_cast<size_t>(nlist), uint8_t{0});
    size_t loadedGpuLists = 0;
    for (idx_t listId = 0; listId < nlist; ++listId) {
        auto numVecs = invlists->list_size(listId);
        if (numVecs == 0) {
            // No data to load or cache
            continue;
        }

        ownedListMask_[static_cast<size_t>(listId)] = uint8_t{1};

        const auto* codes =
                reinterpret_cast<const uint8_t*>(invlists->get_codes(listId));
        const auto* ids = invlists->get_ids(listId);

        FAISS_THROW_IF_NOT_MSG(
                codes,
                "copyFromSelective: null codes for a non-empty list");
        if (ivfFlatConfig_.indicesOptions != INDICES_IVF) {
            FAISS_THROW_IF_NOT_MSG(
                    ids,
                    "copyFromSelective: null ids for a non-empty list");
        }

        if (listsToLoad.count(listId) > 0) {
            index_->addEncodedVectorsToListFromCpu(
                    listId,
                    codes,
                    ids,
                    numVecs);
            loadedGpuLists++;
        } else {
            CpuListCache cache;
            cache.backingType = CpuCacheBackingType::ExternalInvlists;
            cache.state = CpuCacheState::Clean;
            cache.externalIndex = index;
            cache.externalListId = listId;
            cpuListCache_.emplace(listId, std::move(cache));
        }
    }

    rebuildGpuPtrToListId_();
    initActivationStats_();
    // (C) INV-CO-2: addEncodedVectorsToListFromCpu bypasses loadCentroidToGpu.
    // copyFromSelective already knows exactly how many non-empty lists it loaded,
    // so avoid a second GPU-state scan in this initialization path.
    gpuResidentCount_.store(loadedGpuLists, std::memory_order_release);
}

void GpuIndexIVFFlat::copyTo(faiss::IndexIVFFlat* index) const {
    DeviceScope scope(config_.device);

    // We must have the indices in order to copy to ourselves
    FAISS_THROW_IF_NOT_MSG(
            ivfFlatConfig_.indicesOptions != INDICES_IVF,
            "Cannot copy to CPU as GPU index doesn't retain "
            "indices (INDICES_IVF)");

    GpuIndexIVF::copyTo(index);
    index->code_size = this->d * sizeof(float);

    auto ivf = new ArrayInvertedLists(nlist, index->code_size);
    index->replace_invlists(ivf, true);

    if (index_) {
        // Copy IVF lists
        index_->copyInvertedListsTo(ivf);
    }
}

size_t GpuIndexIVFFlat::reclaimMemory() {
    DeviceScope scope(config_.device);
    std::lock_guard<std::mutex> lk(evictionMutex_);

    if (index_) {
        size_t reclaimed = index_->reclaimMemory();
        rebuildGpuPtrToListId_();
        return reclaimed;
    }

    return 0;
}

void GpuIndexIVFFlat::reset() {
    DeviceScope scope(config_.device);
    std::lock_guard<std::mutex> lk(evictionMutex_);

    if (index_) {
        index_->reset();
        this->ntotal = 0;
    } else {
        FAISS_ASSERT(this->ntotal == 0);
    }

    // Clearing inverted lists also logically clears per-list activation stats.
    gpuPtrToListId_.clear();
    clearResidencyScoreCache_();
    ownedListMask_.assign(static_cast<size_t>(nlist), uint8_t{0});
    externalBackingMatchesOwnerSet_ = true;
    initActivationStats_();
    // (C) INV-CO-2: reset zeroes GPU residency.
    gpuResidentCount_.store(0, std::memory_order_release);
}

void GpuIndexIVFFlat::updateQuantizer() {
    FAISS_THROW_IF_NOT_MSG(
            quantizer, "Calling updateQuantizer without a quantizer instance");

    // Only need to do something if we are already initialized
    if (index_) {
        index_->updateQuantizer(quantizer);
    }
}

/// NOTE: This function is used to evict a single IVF list (centroid) to CPU memory and free GPU memory
size_t GpuIndexIVFFlat::evictCentroidToCpu(idx_t listId) {
    std::lock_guard<std::mutex> lk(evictionMutex_);
    return evictCentroidToCpuUnlocked_(listId);
}

size_t GpuIndexIVFFlat::evictCentroidToCpuUnlocked_(
        idx_t listId, bool defaultStreamAlreadySynced) {
    DeviceScope scope(config_.device);

    FAISS_THROW_IF_NOT_MSG(index_, "IVF index not initialized");
    FAISS_THROW_IF_NOT_FMT(
            listId < nlist,
            "IVF list %ld is out of bounds (%ld lists total)",
            listId,
            nlist);

    // NOTE: PIN T-3 — pinned lists live outside the elastic pool
    // (AllocType::PinnedIVFOversized) and must never be evicted (INV-PIN-4).
    // Returning 0 bytes mirrors the "already on CPU / nothing to do" branch
    // and is safely handled by every caller (chunkAwareEvict_, eviction
    // policies, rebalance_ivf_lists). Placed before cpuListCache_ check so
    // the decision is O(1) in the hot path.
    if (pinnedListIds_.count(listId)) {
        return 0;
    }

    auto it = cpuListCache_.find(listId);
    if (it != cpuListCache_.end()) {
        // Already known to be backed by CPU (either internal copy or external);
        // nothing to do.
        return 0;
    }

    if (!ownsListUnlocked_(listId)) {
        return 0;
    }

    if (!index_->isListOnGpu(listId)) {
        return 0;
    }

    // If no-copy eviction is enabled and we have an external CPU backing
    // index, avoid issuing a GPU->CPU copy and rely on that backing instead.
    // Fall back to internal-copy if externalIndex_ is not configured or no
    // longer matches this shard's current ownership after inter-GPU migration.
    if (allowNoCopyEvict_ && externalIndex_) {

        auto* invlists = externalIndex_->invlists;
        if (invlists && listId >= 0 && listId < invlists->nlist) {
            auto cpuLen = invlists->list_size(listId);
            auto gpuLen = index_->getListLength(listId);
            if (cpuLen == gpuLen) {
                CpuListCache cache;
                cache.backingType = CpuCacheBackingType::ExternalInvlists;
                cache.state = CpuCacheState::Clean;
                cache.externalIndex = externalIndex_;
                cache.externalListId = listId;
                cpuListCache_.emplace(listId, std::move(cache));

                // Ensure pending list users complete before reclaiming device
                // memory. Rebalance pre-synchronizes once for its whole no-copy
                // eviction batch; other callers retain the per-list barrier.
                if (!defaultStreamAlreadySynced) {
                    resources_->syncDefaultStream(config_.device);
                }
                eraseFromGpuPtrIndex_(listId);
                // (C) INV-CO-4: past both pinned + already-cached early returns,
                // the list was necessarily on GPU — decrement residency count.
                gpuResidentCount_.fetch_sub(1, std::memory_order_release);
                return index_->evictList(listId);
            }
        }
    }

    // Fallback: perform a defensive GPU->CPU copy into an internal cache
    // entry before evicting.
    CpuListCache cache;
    cache.backingType = CpuCacheBackingType::InternalCopy;
    cache.state = CpuCacheState::Clean;
    cache.codes = index_->getListVectorData(listId, false);
    cache.ids = index_->getListIndices(listId);
    cpuListCache_.emplace(listId, std::move(cache));

    // Sync before evictList: copyToHost uses cudaMemcpyAsync; we must ensure
    // the copy completes before freeing device memory (prevents use-after-free
    // and pool corruption when setDeviceMemoryReservation is used).
    resources_->syncDefaultStream(config_.device);

    eraseFromGpuPtrIndex_(listId);
    // (C) INV-CO-4: same rationale as above (external-backing branch).
    gpuResidentCount_.fetch_sub(1, std::memory_order_release);
    return index_->evictList(listId);
}

/// NOTE: This function is used to load a single IVF list (centroid) from CPU memory back to GPU
size_t GpuIndexIVFFlat::loadCentroidToGpu(idx_t listId) {
    std::lock_guard<std::mutex> lk(evictionMutex_);
    return loadCentroidToGpuUnlocked_(listId);
}

size_t GpuIndexIVFFlat::loadCentroidToGpuUnlocked_(idx_t listId) {
    DeviceScope scope(config_.device);

    FAISS_THROW_IF_NOT_MSG(index_, "IVF index not initialized");
    FAISS_THROW_IF_NOT_FMT(
            listId < nlist,
            "IVF list %ld is out of bounds (%ld lists total)",
            listId,
            nlist);

    auto it = cpuListCache_.find(listId);
    if (it == cpuListCache_.end()) {
        return 0;
    }

    auto& cache = it->second;
    size_t bytesLoaded = 0;

    if (cache.backingType == CpuCacheBackingType::InternalCopy) {
        auto numVecs = (idx_t)cache.ids.size();
        if (numVecs == 0 && !cache.codes.empty()) {
            numVecs = (idx_t)(cache.codes.size() / (this->d * sizeof(float)));
        }

        if (ivfFlatConfig_.indicesOptions != INDICES_IVF && numVecs > 0) {
            FAISS_THROW_IF_NOT_MSG(
                    !cache.ids.empty(),
                    "Cached IVF list is missing indices for GPU load");
        }

        try {
            index_->addEncodedVectorsToListFromCpu(
                    listId,
                    cache.codes.data(),
                    cache.ids.empty() ? nullptr : cache.ids.data(),
                    numVecs);
        } catch (const FaissException& e) {
            // addEncodedVectorsToListFromCpu performs data and index
            // allocations separately. If the second allocation fails, the list
            // can be partially resident; clear it while keeping the CPU cache
            // entry so a later fetch can retry from a clean state.
            resources_->syncDefaultStream(config_.device);
            eraseFromGpuPtrIndex_(listId);
            index_->evictList(listId);
            fprintf(stderr,
                "[FAISS loadCentroidToGpu] list %ld load failed: %s "
                "(pool may be exhausted)\n",
                listId, e.what());
            return 0;
        }

        bytesLoaded =
                cache.codes.size() + cache.ids.size() * sizeof(idx_t);
    } else if (cache.backingType == CpuCacheBackingType::ExternalInvlists) {
        FAISS_THROW_IF_NOT_MSG(
                cache.externalIndex,
                "loadCentroidToGpu: external-backed cache entry has no "
                "source IndexIVFFlat");

        auto* invlists = cache.externalIndex->invlists;
        FAISS_THROW_IF_NOT_MSG(
                invlists,
                "loadCentroidToGpu: external backing index has no invlists");

        FAISS_THROW_IF_NOT_FMT(
                cache.externalListId >= 0 &&
                        cache.externalListId < invlists->nlist,
                "loadCentroidToGpu: external list %ld out of bounds (%ld "
                "lists total)",
                cache.externalListId,
                invlists->nlist);

        auto numVecs = invlists->list_size(cache.externalListId);
        if (numVecs == 0) {
            cpuListCache_.erase(it);
            return 0;
        }

        const auto* codes = reinterpret_cast<const uint8_t*>(
                invlists->get_codes(cache.externalListId));
        const auto* ids = invlists->get_ids(cache.externalListId);

        FAISS_THROW_IF_NOT_MSG(
                codes,
                "loadCentroidToGpu: external-backed IVF list has null codes");
        if (ivfFlatConfig_.indicesOptions != INDICES_IVF && numVecs > 0) {
            FAISS_THROW_IF_NOT_MSG(
                    ids,
                    "loadCentroidToGpu: external-backed IVF list is missing "
                    "indices");
        }

        try {
            index_->addEncodedVectorsToListFromCpu(listId, codes, ids, numVecs);
        } catch (const FaissException& e) {
            resources_->syncDefaultStream(config_.device);
            eraseFromGpuPtrIndex_(listId);
            index_->evictList(listId);
            fprintf(stderr,
                "[FAISS loadCentroidToGpu] list %ld load failed: %s "
                "(pool may be exhausted)\n",
                listId, e.what());
            return 0;
        }

        bytesLoaded = static_cast<size_t>(numVecs) *
                static_cast<size_t>(cache.externalIndex->code_size);
        if (ids) {
            bytesLoaded += static_cast<size_t>(numVecs) * sizeof(idx_t);
        }
    } else {
        FAISS_THROW_MSG(
                "loadCentroidToGpu: unknown CpuCacheBackingType for IVF list");
    }

    cpuListCache_.erase(it);
    insertToGpuPtrIndex_(listId);

    if (bytesLoaded > 0) {
        recordListLoad_(listId);
        // (C) INV-CO-3 / INV-CO-5: successful load adds one GPU-resident list
        // (pinOversizedList also reaches here transitively via loadCentroidToGpu,
        // so pinned increments flow through this single site).
        gpuResidentCount_.fetch_add(1, std::memory_order_release);
    }

    return bytesLoaded;
}

/// NOTE: This function is used to evict multiple IVF lists (centroids) to CPU memory and free GPU memory
std::vector<uint64_t> GpuIndexIVFFlat::evictCentroidsToCpu(
        const std::vector<idx_t>& listIds) {
    std::vector<uint64_t> out;
    out.reserve(listIds.size());

    std::lock_guard<std::mutex> lk(evictionMutex_);
    if (!listIds.empty()) {
        // One completion barrier covers the entire no-copy eviction batch.
        // Per-list synchronization made metadata-only hot rebalance scale with
        // the number of lists even though no D2H payload copy is required.
        resources_->syncDefaultStream(config_.device);
    }
    for (auto listId : listIds) {
        out.push_back(static_cast<uint64_t>(
                evictCentroidToCpuUnlocked_(listId, true)));
    }

    return out;
}

/// NOTE: This function is used to load multiple IVF lists (centroids) from CPU memory back to GPU
std::vector<uint64_t> GpuIndexIVFFlat::loadCentroidsToGpu(
        const std::vector<idx_t>& listIds) {
    return loadCentroidsToGpuInDomain_(listIds, 0);
}

std::vector<uint64_t> GpuIndexIVFFlat::loadCentroidsToGpuInBackingExtent(
        const std::vector<idx_t>& listIds) {
    return loadCentroidsToGpuInDomain_(listIds, 1);
}

std::vector<uint64_t> GpuIndexIVFFlat::loadCentroidsToGpuInFreshExtent(
        const std::vector<idx_t>& listIds) {
    return loadCentroidsToGpuInDomain_(listIds, 2);
}

std::vector<uint64_t> GpuIndexIVFFlat::loadCentroidsToGpuInDomain_(
        const std::vector<idx_t>& listIds,
        int allocationDomain) {
    struct AllocationDomainGuard {
        int previous;
        explicit AllocationDomainGuard(int domain)
                : previous(StandardGpuResources::poolAllocationDomain()) {
            StandardGpuResources::setPoolAllocationDomain(domain);
        }
        ~AllocationDomainGuard() {
            StandardGpuResources::setPoolAllocationDomain(previous);
        }
    } domainGuard(allocationDomain);

    std::vector<uint64_t> out;
    out.reserve(listIds.size());

    std::lock_guard<std::mutex> lk(evictionMutex_);
    bool submitted = false;
    for (auto listId : listIds) {
        auto loaded = static_cast<uint64_t>(
                loadCentroidToGpuUnlocked_(listId));
        submitted = submitted || loaded > 0;
        out.push_back(loaded);
    }

    // Batch migration is a completion barrier: callers publish the new
    // resident layout and release the maintenance writer immediately after
    // this method returns. Synchronize once per shard (not once per list) so
    // GPU packing/H2D work is charged to the resize and cannot spill into the
    // first post-resize search.
    if (submitted) {
        resources_->syncDefaultStream(config_.device);
    }

    return out;
}

std::vector<uint64_t> GpuIndexIVFFlat::moveCentroidsToBackingExtent(
        const std::vector<idx_t>& listIds) {
    std::vector<uint64_t> out(listIds.size(), 0);
    if (listIds.empty()) {
        return out;
    }

    std::lock_guard<std::mutex> lk(evictionMutex_);
    FAISS_THROW_IF_NOT_MSG(index_, "IVF index not initialized");

    auto chunks = resources_->getChunkInfo(config_.device);
    auto pointerTouchesFresh = [&chunks](const void* ptr) {
        if (!ptr) {
            return false;
        }
        const uintptr_t address = reinterpret_cast<uintptr_t>(ptr);
        for (const auto& chunk : chunks) {
            if (!chunk.freshExtent || address < chunk.baseAddr) {
                continue;
            }
            if (address - chunk.baseAddr < chunk.totalBytes) {
                return true;
            }
        }
        return false;
    };
    auto listTouchesFresh = [this, &pointerTouchesFresh](idx_t listId) {
        return pointerTouchesFresh(index_->getListGpuDataPtr(listId)) ||
                pointerTouchesFresh(index_->getListGpuIndicesPtr(listId));
    };

    std::vector<std::pair<size_t, idx_t>> toMove;
    toMove.reserve(listIds.size());
    std::unordered_set<idx_t> seen;
    for (size_t i = 0; i < listIds.size(); ++i) {
        const idx_t listId = listIds[i];
        FAISS_THROW_IF_NOT_FMT(
                listId >= 0 && listId < nlist,
                "IVF list %ld is out of bounds (%ld lists total)",
                listId,
                nlist);
        if (seen.insert(listId).second && isListOnGpuUnlocked_(listId) &&
            listTouchesFresh(listId)) {
            toMove.emplace_back(i, listId);
        }
    }
    if (toMove.empty()) {
        return out;
    }

    // External-backed eviction is metadata-only. One stream barrier covers
    // every promoted list before their old allocations are released.
    resources_->syncDefaultStream(config_.device);
    for (const auto& item : toMove) {
        const size_t freed =
                evictCentroidToCpuUnlocked_(item.second, true);
        FAISS_THROW_IF_NOT_FMT(
                freed > 0,
                "failed to evict fresh-extent IVF list %ld for promotion",
                item.second);
    }

    struct AllocationDomainGuard {
        int previous;
        AllocationDomainGuard()
                : previous(StandardGpuResources::poolAllocationDomain()) {
            StandardGpuResources::setPoolAllocationDomain(1);
        }
        ~AllocationDomainGuard() {
            StandardGpuResources::setPoolAllocationDomain(previous);
        }
    } domainGuard;

    bool submitted = false;
    for (const auto& item : toMove) {
        const uint64_t loaded = static_cast<uint64_t>(
                loadCentroidToGpuUnlocked_(item.second));
        FAISS_THROW_IF_NOT_FMT(
                loaded > 0 && isListOnGpuUnlocked_(item.second),
                "failed to reload IVF list %ld into backing extent",
                item.second);
        out[item.first] = loaded;
        submitted = true;
    }
    if (submitted) {
        resources_->syncDefaultStream(config_.device);
    }

    // Preferred-domain allocation deliberately falls back to the whole pool
    // for availability. If backing holes cannot fit one promoted allocation,
    // compact the selected set only then: evict every requested resident list
    // and reload it size-descending into the backing extent. This is rare, but
    // makes the pre-shrink placement proof independent of prior allocation
    // history without charging every transition for a full hot-set rewrite.
    chunks = resources_->getChunkInfo(config_.device);
    const bool needsCompactFallback = std::any_of(
            toMove.begin(), toMove.end(), [&listTouchesFresh](const auto& item) {
                return listTouchesFresh(item.second);
            });
    if (needsCompactFallback) {
        struct CompactItem {
            size_t outputIndex;
            idx_t listId;
            size_t estimatedBytes;
        };
        std::vector<CompactItem> compactItems;
        compactItems.reserve(listIds.size());
        seen.clear();
        for (size_t i = 0; i < listIds.size(); ++i) {
            const idx_t listId = listIds[i];
            if (!seen.insert(listId).second ||
                !isListOnGpuUnlocked_(listId)) {
                continue;
            }
            const size_t numVecs =
                    static_cast<size_t>(index_->getListLength(listId));
            compactItems.push_back({
                    i,
                    listId,
                    numVecs * (static_cast<size_t>(d) * sizeof(float) +
                               sizeof(idx_t))});
        }
        for (const auto& item : compactItems) {
            const size_t freed =
                    evictCentroidToCpuUnlocked_(item.listId, true);
            FAISS_THROW_IF_NOT_FMT(
                    freed > 0,
                    "failed to evict IVF list %ld for backing compaction",
                    item.listId);
        }
        std::stable_sort(
                compactItems.begin(),
                compactItems.end(),
                [](const CompactItem& a, const CompactItem& b) {
                    if (a.estimatedBytes != b.estimatedBytes) {
                        return a.estimatedBytes > b.estimatedBytes;
                    }
                    return a.listId < b.listId;
                });
        for (const auto& item : compactItems) {
            const uint64_t loaded = static_cast<uint64_t>(
                    loadCentroidToGpuUnlocked_(item.listId));
            FAISS_THROW_IF_NOT_FMT(
                    loaded > 0 && isListOnGpuUnlocked_(item.listId),
                    "failed to reload IVF list %ld during backing compaction",
                    item.listId);
            out[item.outputIndex] = loaded;
        }
        if (!compactItems.empty()) {
            resources_->syncDefaultStream(config_.device);
        }
        chunks = resources_->getChunkInfo(config_.device);
    }

    // Never let physical shrink release a selected list. The compact fallback
    // above should make this independent of backing fragmentation; fail closed
    // if an untracked pool allocation still prevents exact placement.
    for (const auto& listId : listIds) {
        if (!isListOnGpuUnlocked_(listId)) {
            continue;
        }
        FAISS_THROW_IF_NOT_FMT(
                !listTouchesFresh(listId),
                "IVF list %ld still touches fresh extent after promotion",
                listId);
    }
    return out;
}

/// NOTE: DEPRECATED: This IPC mechanism is superseded by Infuma
/// budget-based control. Infuma writes total_size to MemInfo SHM, and the pool
/// polling thread auto-adjusts via expand/shrink with eviction/fetch callbacks.
/// Kept for backward compatibility with existing direct-IPC callers.
bool GpuIndexIVFFlat::processSharedMemoryCommand(const char* shmName) {
    FAISS_THROW_IF_NOT_MSG(shmName, "shmName must not be null");

    int fd = shm_open(shmName, O_RDWR, 0666);
    if (fd < 0) {
        return false;
    }

    auto* cmd = static_cast<IpcCommand*>(mmap(
            nullptr,
            sizeof(IpcCommand),
            PROT_READ | PROT_WRITE,
            MAP_SHARED,
            fd,
            0));
    close(fd);

    if (cmd == MAP_FAILED) {
        return false;
    }

    bool handled = false;

    if (cmd->magic == kIpcMagic && cmd->version == kIpcVersion &&
        cmd->state.load(std::memory_order_acquire) == kIpcStatePending) {
        handled = true;
        cmd->result.store(0, std::memory_order_release);

        try {
            auto op = cmd->opcode.load(std::memory_order_acquire);
            auto listId = static_cast<idx_t>(
                    cmd->listId.load(std::memory_order_acquire));

            size_t result = 0;
            if (op == kIpcOpEvict) {
                result = evictCentroidToCpu(listId);
                cmd->state.store(kIpcStateDone, std::memory_order_release);
            } else if (op == kIpcOpLoad) {
                result = loadCentroidToGpu(listId);
                cmd->state.store(kIpcStateDone, std::memory_order_release);
            } else {
                cmd->state.store(kIpcStateError, std::memory_order_release);
                cmd->result.store(-1, std::memory_order_release);
            }

            if (op == kIpcOpEvict || op == kIpcOpLoad) {
                cmd->result.store(
                        static_cast<int64_t>(result),
                        std::memory_order_release);
            }
        } catch (const std::exception&) {
            cmd->state.store(kIpcStateError, std::memory_order_release);
            cmd->result.store(-1, std::memory_order_release);
        }
    }

    munmap(cmd, sizeof(IpcCommand));
    return handled;
}

//
// Page-fault style auto-fetch implementation
// NOTE: Below functions implement automatic load-on-demand
//

void GpuIndexIVFFlat::setAutoFetch(bool enable) {
    // NOTE: R1: autoFetchEnabled_ removed; drive behavior via missPolicy_ only
    if (enable) {
        missPolicy_ = IvfListMissPolicy::AutoFetch;
    } else if (missPolicy_ == IvfListMissPolicy::AutoFetch) {
        missPolicy_ = IvfListMissPolicy::Error;
    }
}

bool GpuIndexIVFFlat::isAutoFetchEnabled() const {
    // Keep this in sync with the miss policy; callers that only know about
    // the legacy API still see consistent behavior.
    return missPolicy_ == IvfListMissPolicy::AutoFetch;
}

void GpuIndexIVFFlat::setMissPolicy(IvfListMissPolicy policy) {
    // NOTE: R1: autoFetchEnabled_ removed; missPolicy_ is the single source of truth
    missPolicy_ = policy;
}

// NOTE: Pool eviction strategy setter/getter.
void GpuIndexIVFFlat::setPoolEvictionStrategy(PoolEvictionStrategy s) {
    poolEvictionStrategy_ = s;
}

PoolEvictionStrategy GpuIndexIVFFlat::getPoolEvictionStrategy() const {
    return poolEvictionStrategy_;
}

IvfListMissPolicy GpuIndexIVFFlat::getMissPolicy() const {
    return missPolicy_;
}

void GpuIndexIVFFlat::setNoCopyEvictEnabled(bool enable) {
    if (enable) {
        FAISS_THROW_IF_NOT_MSG(
                externalIndex_,
                "GpuIndexIVFFlat::setNoCopyEvictEnabled: no external "
                "IndexIVFFlat backing configured; build this index with "
                "copyFromSelective or provide an external backing index "
                "before enabling no-copy eviction");
    }
    allowNoCopyEvict_ = enable;
}

bool GpuIndexIVFFlat::isNoCopyEvictEnabled() const {
    return allowNoCopyEvict_;
}

void GpuIndexIVFFlat::setExternalBacking(
        const faiss::IndexIVFFlat* backingIndex) {
    FAISS_THROW_IF_NOT_MSG(
            backingIndex,
            "GpuIndexIVFFlat::setExternalBacking: backingIndex must not be null");
    FAISS_THROW_IF_NOT_FMT(
            backingIndex->d == this->d,
            "GpuIndexIVFFlat::setExternalBacking: dimension mismatch "
            "(backing %d vs this %d)",
            backingIndex->d,
            this->d);
    FAISS_THROW_IF_NOT_FMT(
            backingIndex->nlist == this->nlist,
            "GpuIndexIVFFlat::setExternalBacking: nlist mismatch "
            "(backing %ld vs this %ld)",
            backingIndex->nlist,
            this->nlist);
    FAISS_THROW_IF_NOT_MSG(
            backingIndex->invlists,
            "GpuIndexIVFFlat::setExternalBacking: backingIndex has no invlists");

    std::lock_guard<std::mutex> lk(evictionMutex_);
    externalIndex_ = backingIndex;
    allowNoCopyEvict_ = true;
    applyCpuOffloadExternalParallelMode_();

    bool exactOwnerBacking = true;
    auto* invlists = backingIndex->invlists;
    for (idx_t listId = 0; listId < nlist; ++listId) {
        bool backingHasData = invlists->list_size(listId) > 0;
        if (ownsListUnlocked_(listId) != backingHasData) {
            exactOwnerBacking = false;
            break;
        }
    }
    externalBackingMatchesOwnerSet_ = exactOwnerBacking;
}

bool GpuIndexIVFFlat::isListOnGpu(idx_t listId) const {
    std::lock_guard<std::mutex> lk(evictionMutex_);
    return isListOnGpuUnlocked_(listId);
}

bool GpuIndexIVFFlat::isListOnGpuUnlocked_(idx_t listId) const {
    DeviceScope scope(config_.device);

    FAISS_THROW_IF_NOT_MSG(index_, "IVF index not initialized");
    FAISS_THROW_IF_NOT_FMT(
            listId < nlist,
            "IVF list %ld is out of bounds (%ld lists total)",
            listId,
            nlist);

    // NOTE: PIN T-3 — pinned lists are unconditionally on GPU
    // (INV-PIN-3), even if the underlying index_ no longer tracks them via
    // its per-list data pointer (shouldn't happen by construction, but this
    // is defence-in-depth). Checked before index_->isListOnGpu so pinned
    // state is authoritative.
    if (pinnedListIds_.count(listId)) {
        return true;
    }

    return index_->isListOnGpu(listId);
}

bool GpuIndexIVFFlat::ownsListUnlocked_(idx_t listId) const {
    if (listId < 0 || listId >= nlist) {
        return false;
    }
    if (ownedListMask_.empty()) {
        // Legacy indexes built before ownership tracking should preserve the
        // old single-owner behavior rather than dropping valid probes.
        return true;
    }
    return ownedListMask_[static_cast<size_t>(listId)] != 0;
}

void GpuIndexIVFFlat::setListOwnedUnlocked_(idx_t listId, bool owned) {
    FAISS_THROW_IF_NOT_FMT(
            listId >= 0 && listId < nlist,
            "setListOwnedUnlocked_: list %ld out of bounds (%ld lists total)",
            listId,
            nlist);
    if (ownedListMask_.empty()) {
        ownedListMask_.assign(static_cast<size_t>(nlist), uint8_t{0});
    }
    ownedListMask_[static_cast<size_t>(listId)] = owned ? uint8_t{1} : uint8_t{0};
}

// NOTE: PIN T-3 — pinned-state query. See header for contract.
bool GpuIndexIVFFlat::isListPinned(idx_t listId) const {
    std::lock_guard<std::mutex> lk(evictionMutex_);
    return pinnedListIds_.count(listId) > 0;
}

// NOTE: cpu_offload high-RPS opt (C) — see
// docs/cpu_offload_highrps_AUDIT.md INV-CO-2..6.
size_t GpuIndexIVFFlat::getGpuResidentCount() const {
    return gpuResidentCount_.load(std::memory_order_acquire);
}

void GpuIndexIVFFlat::setCpuOffloadFastPathEnabled(bool enable) {
    cpuOffloadFastPathEnabled_.store(enable, std::memory_order_release);
}

void GpuIndexIVFFlat::setCpuOffloadMinGpuProbeFraction(double fraction) {
    if (fraction < 0.0) {
        fraction = 0.0;
    } else if (fraction > 1.0) {
        fraction = 1.0;
    }
    cpuOffloadMinGpuProbeFraction_.store(fraction, std::memory_order_release);
}

double GpuIndexIVFFlat::getCpuOffloadMinGpuProbeFraction() const {
    return cpuOffloadMinGpuProbeFraction_.load(std::memory_order_acquire);
}

void GpuIndexIVFFlat::setCpuOffloadCompactMixedEnabled(bool enable) {
    cpuOffloadCompactMixedEnabled_.store(enable, std::memory_order_release);
}

bool GpuIndexIVFFlat::getCpuOffloadCompactMixedEnabled() const {
    return cpuOffloadCompactMixedEnabled_.load(std::memory_order_acquire);
}

void GpuIndexIVFFlat::setCpuOffloadOverlapMixedEnabled(bool enable) {
    cpuOffloadOverlapMixedEnabled_.store(enable, std::memory_order_release);
}

bool GpuIndexIVFFlat::getCpuOffloadOverlapMixedEnabled() const {
    return cpuOffloadOverlapMixedEnabled_.load(std::memory_order_acquire);
}

void GpuIndexIVFFlat::setCpuOffloadScratchEnabled(bool enable) {
    cpuOffloadScratchEnabled_.store(enable, std::memory_order_release);
}

bool GpuIndexIVFFlat::getCpuOffloadScratchEnabled() const {
    return cpuOffloadScratchEnabled_.load(std::memory_order_acquire);
}

void GpuIndexIVFFlat::setCpuOffloadExternalParallelMode(int mode) {
    FAISS_THROW_IF_NOT_FMT(
            mode >= -1 && mode <= 3,
            "setCpuOffloadExternalParallelMode: mode must be -1, 0, 1, 2, or 3 (got %d)",
            mode);
    cpuOffloadExternalParallelMode_.store(mode, std::memory_order_release);
    applyCpuOffloadExternalParallelMode_();
}

int GpuIndexIVFFlat::getCpuOffloadExternalParallelMode() const {
    return cpuOffloadExternalParallelMode_.load(std::memory_order_acquire);
}

void GpuIndexIVFFlat::applyCpuOffloadExternalParallelMode_() const {
    int mode = cpuOffloadExternalParallelMode_.load(std::memory_order_acquire);
    if (mode < 0 || !externalIndex_) {
        return;
    }
    const_cast<faiss::IndexIVFFlat*>(externalIndex_)->parallel_mode = mode;
}

void GpuIndexIVFFlat::recomputeGpuResidentCount_() {
    if (!index_) {
        gpuResidentCount_.store(0, std::memory_order_release);
        return;
    }
    size_t count = 0;
    for (idx_t i = 0; i < nlist; ++i) {
        // GpuIndexIVFFlat::isListOnGpu treats pinned as on-GPU (INV-CO-5).
        if (ownsListUnlocked_(i) && isListOnGpuUnlocked_(i)) {
            ++count;
        }
    }
    gpuResidentCount_.store(count, std::memory_order_release);
}

// NOTE: PIN T-3 — pin an oversized list via the bypass-pool
// cudaMalloc path. Wraps loadCentroidToGpu with a TLS guard so every
// AllocType::IVFLists request inside the load is rewritten to
// AllocType::PinnedIVFOversized by StandardGpuResourcesImpl::allocMemory
// (T-2). Uses a local RAII guard so the TLS flag is always restored even
// on exception, preventing cross-call contamination.
size_t GpuIndexIVFFlat::pinOversizedList(idx_t listId) {
    DeviceScope scope(config_.device);
    std::lock_guard<std::mutex> lk(evictionMutex_);

    FAISS_THROW_IF_NOT_MSG(index_, "IVF index not initialized");
    FAISS_THROW_IF_NOT_FMT(
            listId < nlist,
            "IVF list %ld is out of bounds (%ld lists total)",
            listId,
            nlist);

    // Idempotent no-op if already pinned.
    if (pinnedListIds_.count(listId)) {
        return 0;
    }

    FAISS_THROW_IF_NOT_MSG(
            !index_->isListOnGpu(listId),
            "pinOversizedList: list is already resident in the elastic pool; "
            "evict it before pinning");
    if (cpuListCache_.count(listId) == 0) {
        return 0;
    }

    // RAII guard: set/restore tls_pinOversizedMode_ across loadCentroidToGpu
    // so a throw from the allocator (e.g. cudaMalloc OOM) leaves the TLS
    // state clean for other callers on this thread.
    struct PinModeGuard {
        PinModeGuard() { StandardGpuResources::setPinOversizedMode(true); }
        ~PinModeGuard() { StandardGpuResources::setPinOversizedMode(false); }
    } guard;

    size_t bytes = loadCentroidToGpuUnlocked_(listId);

    // Record pinned state only after successful load. If loadCentroidToGpu
    // throws the guard's destructor still clears the TLS flag, and the
    // list is not marked pinned (caller in T-5 catches and logs a warning).
    if (bytes > 0 && index_->isListOnGpu(listId)) {
        pinnedListIds_.insert(listId);
    }
    return bytes;
}

std::vector<idx_t> GpuIndexIVFFlat::getEvictedLists() const {
    DeviceScope scope(config_.device);
    std::lock_guard<std::mutex> lk(evictionMutex_);

    std::vector<idx_t> evicted;
    evicted.reserve(cpuListCache_.size());

    for (const auto& kv : cpuListCache_) {
        evicted.push_back(kv.first);
    }

    return evicted;
}

void GpuIndexIVFFlat::prefetchLists(const std::vector<idx_t>& listIds) {
    if (!prefetchEnabled_ || !index_) {
        return;
    }
    DeviceScope scope(config_.device);
    std::lock_guard<std::mutex> lk(evictionMutex_);

    for (auto listId : listIds) {
        if (listId < 0 || listId >= nlist) {
            continue;
        }
        if (cpuListCache_.count(listId) == 0) {
            continue; // not evicted, nothing to prefetch
        }
        if (index_->isListOnGpu(listId)) {
            continue; // already on GPU
        }

        // MVP: synchronous load. A future implementation would use
        // asyncCopyStream + cudaEvent for truly non-blocking prefetch.
        // Pool-full eviction is handled inside loadCentroidToGpu via
        // the estimateListGpuBytes_ check in fetchMissingListsForSearch_.
        size_t estBytes = estimateListGpuBytes_(listId);
        if (estBytes > 0) {
            auto poolStats = resources_->getPreallocPoolStats();
            auto it = poolStats.find(config_.device);
            if (it != poolStats.end() && it->second.freeBytes < estBytes) {
                evictForBytes_(estBytes - it->second.freeBytes);
            }
        }
        loadCentroidToGpuUnlocked_(listId);
    }
}

void GpuIndexIVFFlat::setPrefetchEnabled(bool enable) {
    prefetchEnabled_ = enable;
}

bool GpuIndexIVFFlat::isPrefetchEnabled() const {
    return prefetchEnabled_;
}

void GpuIndexIVFFlat::initActivationStats_() {
    listActivationStats_.reset();
    if (nlist <= 0) {
        return;
    }
    auto* raw = new ListActivationCounters[static_cast<size_t>(nlist)];
    for (idx_t i = 0; i < nlist; ++i) {
        raw[static_cast<size_t>(i)].probeCount.store(
                0, std::memory_order_relaxed);
        raw[static_cast<size_t>(i)].loadCount.store(
                0, std::memory_order_relaxed);
        raw[static_cast<size_t>(i)].lastProbeTs.store(
                0, std::memory_order_relaxed);
    }
    listActivationStats_.reset(raw);
}

void GpuIndexIVFFlat::initResidencyScoreCache_() {
    if (nlist <= 0) {
        listResidencyScoreCache_.reset();
        listResidencyScoreCacheSize_ = 0;
        return;
    }
    size_t targetSize = static_cast<size_t>(nlist);
    if (listResidencyScoreCache_ && listResidencyScoreCacheSize_ == targetSize) {
        clearResidencyScoreCache_();
        return;
    }
    auto* raw = new ListResidencyScoreCacheEntry[targetSize];
    for (idx_t i = 0; i < nlist; ++i) {
        raw[static_cast<size_t>(i)].residentGpuPtr.store(
                0, std::memory_order_relaxed);
        raw[static_cast<size_t>(i)].residentIndexGpuPtr.store(
                0, std::memory_order_relaxed);
        raw[static_cast<size_t>(i)].residentAllocBytes.store(
                0, std::memory_order_relaxed);
        raw[static_cast<size_t>(i)].residentDataBytes.store(
                0, std::memory_order_relaxed);
        raw[static_cast<size_t>(i)].residentIndexBytes.store(
                0, std::memory_order_relaxed);
    }
    listResidencyScoreCache_.reset(raw);
    listResidencyScoreCacheSize_ = targetSize;
}

void GpuIndexIVFFlat::clearResidencyScoreCache_() {
    if (!listResidencyScoreCache_) {
        return;
    }
    for (size_t i = 0; i < listResidencyScoreCacheSize_; ++i) {
        auto& entry = listResidencyScoreCache_[i];
        entry.residentGpuPtr.store(0, std::memory_order_release);
        entry.residentIndexGpuPtr.store(0, std::memory_order_release);
        entry.residentAllocBytes.store(0, std::memory_order_release);
        entry.residentDataBytes.store(0, std::memory_order_release);
        entry.residentIndexBytes.store(0, std::memory_order_release);
    }
}

void GpuIndexIVFFlat::clearResidencyScoreCacheEntry_(idx_t listId) {
    if (!listResidencyScoreCache_ || listId < 0 || listId >= nlist ||
        static_cast<size_t>(listId) >= listResidencyScoreCacheSize_) {
        return;
    }
    auto& entry = listResidencyScoreCache_[static_cast<size_t>(listId)];
    entry.residentGpuPtr.store(0, std::memory_order_release);
    entry.residentIndexGpuPtr.store(0, std::memory_order_release);
    entry.residentAllocBytes.store(0, std::memory_order_release);
    entry.residentDataBytes.store(0, std::memory_order_release);
    entry.residentIndexBytes.store(0, std::memory_order_release);
}

void GpuIndexIVFFlat::publishResidencyScoreCache_(idx_t listId) {
    if (!listResidencyScoreCache_ || listId < 0 || listId >= nlist ||
        static_cast<size_t>(listId) >= listResidencyScoreCacheSize_ || !index_) {
        clearResidencyScoreCacheEntry_(listId);
        return;
    }
    const void* dataPtr = index_->getListGpuDataPtr(listId);
    if (!dataPtr) {
        clearResidencyScoreCacheEntry_(listId);
        return;
    }
    const void* indexPtr = index_->getListGpuIndicesPtr(listId);
    auto alloc = estimateListAlloc_(listId);
    if (!alloc.valid || alloc.totalBytes == 0) {
        clearResidencyScoreCacheEntry_(listId);
        return;
    }
    auto roundAlloc = [](size_t size) -> size_t {
        constexpr size_t kPoolAlignment = 256;
        return ((size + kPoolAlignment - 1) / kPoolAlignment) * kPoolAlignment;
    };
    size_t dataBytes = roundAlloc(alloc.dataBytes);
    size_t indexBytes = roundAlloc(alloc.indexBytes);
    auto& entry = listResidencyScoreCache_[static_cast<size_t>(listId)];
    entry.residentDataBytes.store(
            static_cast<uint64_t>(dataBytes), std::memory_order_release);
    entry.residentIndexBytes.store(
            static_cast<uint64_t>(indexBytes), std::memory_order_release);
    entry.residentAllocBytes.store(
            static_cast<uint64_t>(alloc.totalBytes), std::memory_order_release);
    entry.residentIndexGpuPtr.store(
            reinterpret_cast<uintptr_t>(indexPtr), std::memory_order_release);
    entry.residentGpuPtr.store(
            reinterpret_cast<uintptr_t>(dataPtr), std::memory_order_release);
}

void GpuIndexIVFFlat::rebuildGpuPtrToListId_() {
    gpuPtrToListId_.clear();
    initResidencyScoreCache_();
    if (!index_) {
        return;
    }
    for (idx_t i = 0; i < nlist; ++i) {
        if (!index_->isListOnGpu(i)) {
            continue;
        }
        insertToGpuPtrIndex_(i);
    }
}

void GpuIndexIVFFlat::eraseFromGpuPtrIndex_(idx_t listId) {
    clearResidencyScoreCacheEntry_(listId);
    if (!index_ || listId < 0 || listId >= nlist) {
        return;
    }
    const void* dataPtr = index_->getListGpuDataPtr(listId);
    if (dataPtr) {
        gpuPtrToListId_.erase(dataPtr);
    }
    const void* indexPtr = index_->getListGpuIndicesPtr(listId);
    if (indexPtr && indexPtr != dataPtr) {
        gpuPtrToListId_.erase(indexPtr);
    }
}

void GpuIndexIVFFlat::insertToGpuPtrIndex_(idx_t listId) {
    if (!listResidencyScoreCache_) {
        initResidencyScoreCache_();
    }
    if (!index_ || listId < 0 || listId >= nlist) {
        clearResidencyScoreCacheEntry_(listId);
        return;
    }
    const void* dataPtr = index_->getListGpuDataPtr(listId);
    if (!dataPtr) {
        clearResidencyScoreCacheEntry_(listId);
        return;
    }
    gpuPtrToListId_[dataPtr] = listId;
    const void* indexPtr = index_->getListGpuIndicesPtr(listId);
    if (indexPtr && indexPtr != dataPtr) {
        gpuPtrToListId_[indexPtr] = listId;
    }
    publishResidencyScoreCache_(listId);
}

namespace {
inline size_t roundPoolAllocBytes_(size_t size) {
    constexpr size_t kPoolAlignment = 256;
    return ((size + kPoolAlignment - 1) / kPoolAlignment) * kPoolAlignment;
}

inline void atomicMax_(std::atomic<size_t>& target, size_t value) {
    size_t cur = target.load(std::memory_order_relaxed);
    while (cur < value &&
           !target.compare_exchange_weak(
                   cur,
                   value,
                   std::memory_order_acq_rel,
                   std::memory_order_relaxed)) {
    }
}

constexpr size_t kResizeWorkerFetchBatchBytes_ = 256ull * 1024ull * 1024ull;

bool resizeWorkerFetchEnabled_() {
    static bool enabled = []() {
        const char* raw = std::getenv("FAISS_RESIZE_WORKER_FETCH_ENABLED");
        if (!raw || raw[0] == '\0') {
            return true;
        }
        return std::strcmp(raw, "0") != 0 && std::strcmp(raw, "false") != 0 &&
                std::strcmp(raw, "False") != 0 &&
                std::strcmp(raw, "FALSE") != 0;
    }();
    return enabled;
}

uint64_t resizeWorkerFetchBackoffMs_() {
    static uint64_t backoffMs = []() {
        const char* raw = std::getenv("FAISS_RESIZE_WORKER_FETCH_BACKOFF_MS");
        if (!raw || raw[0] == '\0') {
            return uint64_t{10};
        }
        char* end = nullptr;
        double parsed = std::strtod(raw, &end);
        if (end == raw || parsed < 0.0) {
            return uint64_t{10};
        }
        return static_cast<uint64_t>(parsed);
    }();
    return backoffMs;
}

bool resizeWorkerFetchCompactionEnabled_() {
    static bool enabled = []() {
        const char* raw = std::getenv("FAISS_RESIZE_WORKER_FETCH_COMPACT_ENABLED");
        if (!raw || raw[0] == '\0') {
            return false;
        }
        return std::strcmp(raw, "0") != 0 && std::strcmp(raw, "false") != 0 &&
                std::strcmp(raw, "False") != 0 &&
                std::strcmp(raw, "FALSE") != 0;
    }();
    return enabled;
}

inline uint64_t getCurrentTimeMillis() {
    using clock = std::chrono::steady_clock;
    auto now = clock::now().time_since_epoch();
    return static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::milliseconds>(now).count());
}

inline uint64_t getCurrentTimeNanos_() {
    using clock = std::chrono::steady_clock;
    auto now = clock::now().time_since_epoch();
    return static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(now).count());
}

inline uint64_t getWallTimeNanos_() {
    using clock = std::chrono::system_clock;
    auto now = clock::now().time_since_epoch();
    return static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(now).count());
}

inline void appendJsonComma_(std::ostringstream& out, bool& first) {
    if (!first) {
        out << ',';
    }
    first = false;
}

inline void appendJsonString_(
        std::ostringstream& out,
        bool& first,
        const char* name,
        const char* value) {
    appendJsonComma_(out, first);
    out << '"' << name << "\":\"" << value << '"';
}

inline void appendJsonUint_(
        std::ostringstream& out,
        bool& first,
        const char* name,
        uint64_t value) {
    appendJsonComma_(out, first);
    out << '"' << name << "\":" << value;
}

inline void appendJsonInt_(
        std::ostringstream& out,
        bool& first,
        const char* name,
        int64_t value) {
    appendJsonComma_(out, first);
    out << '"' << name << "\":" << value;
}

void writeCpuOffloadProfileLog_(
        const GpuIndexIVFFlat::CpuOffloadStats& stats,
        int device,
        idx_t nlist,
        int dim) {
    const char* path = std::getenv("FAISS_CPU_OFFLOAD_PROFILE_LOG");
    if (!path || path[0] == '\0' || stats.totalSearches == 0) {
        return;
    }

    const char* entryKind = stats.searchImplSearches > 0
            ? "search_impl"
            : "search_preassigned";

    std::ostringstream line;
    bool first = true;
    line << '{';
    appendJsonUint_(line, first, "ts_ns", getWallTimeNanos_());
    appendJsonUint_(line, first, "steady_ns", getCurrentTimeNanos_());
    appendJsonString_(line, first, "entry", entryKind);
    appendJsonInt_(line, first, "device", device);
    appendJsonInt_(line, first, "dim", dim);
    appendJsonInt_(line, first, "nlist", nlist);
    appendJsonUint_(line, first, "total_searches", stats.totalSearches);
    appendJsonUint_(line, first, "search_impl_searches", stats.searchImplSearches);
    appendJsonUint_(
            line,
            first,
            "search_preassigned_searches",
            stats.searchPreassignedSearches);
    appendJsonUint_(line, first, "fast_path_searches", stats.fastPathSearches);
    appendJsonUint_(line, first, "partitioned_searches", stats.partitionedSearches);
    appendJsonUint_(line, first, "gpu_only_searches", stats.gpuOnlySearches);
    appendJsonUint_(line, first, "cpu_only_searches", stats.cpuOnlySearches);
    appendJsonUint_(line, first, "mixed_searches", stats.mixedSearches);
    appendJsonUint_(line, first, "empty_searches", stats.emptySearches);
    appendJsonUint_(line, first, "total_queries", stats.totalQueries);
    appendJsonUint_(line, first, "total_probes", stats.totalProbes);
    appendJsonUint_(line, first, "gpu_probes", stats.gpuProbes);
    appendJsonUint_(line, first, "cpu_probes", stats.cpuProbes);
    appendJsonUint_(line, first, "ignored_probes", stats.ignoredProbes);
    appendJsonUint_(line, first, "output_values", stats.outputValues);
    appendJsonUint_(line, first, "lock_wait_ns", stats.lockWaitNs);
    appendJsonUint_(line, first, "host_query_copy_ns", stats.hostQueryCopyNs);
    appendJsonUint_(
            line,
            first,
            "coarse_quantization_ns",
            stats.coarseQuantizationNs);
    appendJsonUint_(line, first, "activation_record_ns", stats.activationRecordNs);
    appendJsonUint_(line, first, "partition_ns", stats.partitionNs);
    appendJsonUint_(line, first, "staging_alloc_ns", stats.stagingAllocNs);
    appendJsonUint_(line, first, "gpu_search_ns", stats.gpuSearchNs);
    appendJsonUint_(line, first, "cpu_search_ns", stats.cpuSearchNs);
    appendJsonUint_(line, first, "merge_ns", stats.mergeNs);
    appendJsonUint_(line, first, "output_copy_ns", stats.outputCopyNs);
    appendJsonUint_(line, first, "helper_total_ns", stats.helperTotalNs);
    appendJsonUint_(line, first, "search_impl_total_ns", stats.searchImplTotalNs);
    appendJsonUint_(
            line,
            first,
            "search_preassigned_total_ns",
            stats.searchPreassignedTotalNs);
    appendJsonUint_(
            line,
            first,
            "fast_path_cpu_search_ns",
            stats.fastPathCpuSearchNs);
    appendJsonUint_(line, first, "gpu_side_nprobe_max", stats.gpuSideNprobeMax);
    appendJsonUint_(line, first, "cpu_side_nprobe_max", stats.cpuSideNprobeMax);
    appendJsonUint_(
            line,
            first,
            "gpu_padding_probes_removed",
            stats.gpuPaddingProbesRemoved);
    appendJsonUint_(
            line,
            first,
            "cpu_padding_probes_removed",
            stats.cpuPaddingProbesRemoved);
    appendJsonUint_(line, first, "compact_build_ns", stats.compactBuildNs);
    appendJsonUint_(
            line,
            first,
            "mixed_compact_searches",
            stats.mixedCompactSearches);
    appendJsonUint_(line, first, "compact_enabled", stats.compactEnabled);
    appendJsonUint_(line, first, "gpu_side_wall_ns", stats.gpuSideWallNs);
    appendJsonUint_(line, first, "cpu_side_wall_ns", stats.cpuSideWallNs);
    appendJsonUint_(
            line,
            first,
            "side_overlap_wait_ns",
            stats.sideOverlapWaitNs);
    appendJsonUint_(
            line,
            first,
            "mixed_overlap_wall_ns",
            stats.mixedOverlapWallNs);
    appendJsonUint_(line, first, "overlap_enabled", stats.overlapEnabled);
    appendJsonUint_(
            line,
            first,
            "overlap_effective_saved_ns",
            stats.overlapEffectiveSavedNs);
    appendJsonUint_(line, first, "scratch_enabled", stats.scratchEnabled);
    appendJsonUint_(
            line,
            first,
            "scratch_reused_bytes",
            stats.scratchReusedBytes);
    appendJsonUint_(
            line,
            first,
            "scratch_capacity_bytes",
            stats.scratchCapacityBytes);
    appendJsonUint_(line, first, "scratch_grow_ns", stats.scratchGrowNs);
    line << "}\n";

    static std::mutex logMutex;
    std::lock_guard<std::mutex> lk(logMutex);
    std::ofstream out(path, std::ios::out | std::ios::app);
    if (out) {
        out << line.str();
    }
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
    line << "{\"ts_ns\":" << getWallTimeNanos_()
         << ",\"steady_ns\":" << getCurrentTimeNanos_()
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

inline double profileNsToMs_(uint64_t ns) {
    return static_cast<double>(ns) / 1000000.0;
}

uint64_t scaleCallbackLockTimeoutNs_() {
    static uint64_t timeoutNs = []() {
        const char* raw = std::getenv("FAISS_SCALE_CALLBACK_LOCK_TIMEOUT_MS");
        double ms = 30000.0;
        if (raw && raw[0] != '\0') {
            char* end = nullptr;
            double parsed = std::strtod(raw, &end);
            if (end != raw && parsed >= 0.0) {
                ms = parsed;
            }
        }
        return static_cast<uint64_t>(ms * 1000000.0);
    }();
    return timeoutNs;
}

bool lockWithScaleTimeout_(
        std::unique_lock<std::mutex>& lock,
        uint64_t startNs,
        uint64_t& lockEndNs) {
    const uint64_t timeoutNs = scaleCallbackLockTimeoutNs_();
    while (!lock.try_lock()) {
        lockEndNs = getCurrentTimeNanos_();
        if (timeoutNs == 0 || lockEndNs - startNs >= timeoutNs) {
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    lockEndNs = getCurrentTimeNanos_();
    return true;
}

struct ForceTempOverflowModeGuard_ {
    ForceTempOverflowModeGuard_() {
        StandardGpuResources::setForceTempOverflowMode(true);
    }

    ~ForceTempOverflowModeGuard_() {
        StandardGpuResources::setForceTempOverflowMode(false);
    }
};
} // namespace

void GpuIndexIVFFlat::waitForPoolShrinkBarrier_() const {
    auto* stdRes =
            dynamic_cast<StandardGpuResourcesImpl*>(resources_.get());
    if (!stdRes) {
        return;
    }

    uint64_t epoch = 0;
    int64_t targetBytes = -1;
    uint64_t waitNs = 0;
    bool waited = stdRes->waitForPoolShrinkBarrier(
            config_.device, &epoch, &targetBytes, &waitNs);
    if (!waited) {
        return;
    }

    std::ostringstream fields;
    fields << "\"op\":\"search_wait\""
           << ",\"epoch\":" << epoch
           << ",\"target_bytes\":" << targetBytes
           << ",\"wait_ms\":" << profileNsToMs_(waitNs);
    writeScaleProfileEvent_(
            "ivf_index",
            "search_resize_barrier_wait",
            config_.device,
            fields.str());
}

void GpuIndexIVFFlat::recordListProbe_(idx_t listId) {
    if (listId < 0 || listId >= nlist) {
        return;
    }
    if (!listActivationStats_) {
        return;
    }
    auto& counters = listActivationStats_[static_cast<size_t>(listId)];
    counters.probeCount.fetch_add(1, std::memory_order_relaxed);
    auto ts = getCurrentTimeMillis();
    counters.lastProbeTs.store(ts, std::memory_order_relaxed);
}

void GpuIndexIVFFlat::recordListProbes_(
        const idx_t* listIds,
        size_t count,
        bool ownedOnly) {
    if (!listIds || !listActivationStats_ || nlist <= 0 || count == 0) {
        return;
    }

    auto ts = getCurrentTimeMillis();
    auto* raw = listActivationStats_.get();
    for (size_t i = 0; i < count; ++i) {
        idx_t lid = listIds[i];
        if (lid < 0 || lid >= nlist) {
            continue;
        }
        if (ownedOnly && !ownsListUnlocked_(lid)) {
            continue;
        }
        auto& counters = raw[static_cast<size_t>(lid)];
        counters.probeCount.fetch_add(1, std::memory_order_relaxed);
        counters.lastProbeTs.store(ts, std::memory_order_relaxed);
    }
}

void GpuIndexIVFFlat::recordListLoad_(idx_t listId) {
    if (listId < 0 || listId >= nlist) {
        return;
    }
    if (!listActivationStats_) {
        return;
    }
    auto& counters = listActivationStats_[static_cast<size_t>(listId)];
    counters.loadCount.fetch_add(1, std::memory_order_relaxed);
}

std::vector<uint64_t> GpuIndexIVFFlat::getActivationStatsFlatVector() const {
    std::vector<uint64_t> out;
    if (nlist <= 0 || !listActivationStats_) {
        return out;
    }
    auto* raw = listActivationStats_.get();
    out.reserve(static_cast<size_t>(nlist) * 4);
    for (idx_t listId = 0; listId < nlist; ++listId) {
        const auto& counters = raw[static_cast<size_t>(listId)];
        out.push_back(static_cast<uint64_t>(listId));
        out.push_back(
                counters.probeCount.load(std::memory_order_relaxed));
        out.push_back(
                counters.loadCount.load(std::memory_order_relaxed));
        out.push_back(
                counters.lastProbeTs.load(std::memory_order_relaxed));
    }
    return out;
}

void GpuIndexIVFFlat::resetActivationStats() {
    initActivationStats_();
}

void GpuIndexIVFFlat::decayActivationStats() {
    if (!listActivationStats_ || nlist <= 0) {
        return;
    }
    auto* raw = listActivationStats_.get();
    for (idx_t i = 0; i < nlist; ++i) {
        // Half-life decay: right-shift probeCount by 1 (divide by 2).
        // Relaxed ordering is fine — decay is a best-effort hint, not a
        // synchronization barrier.  Concurrent probes may race with the
        // decay, which is acceptable (at most one extra/missing count).
        uint64_t cur = raw[i].probeCount.load(std::memory_order_relaxed);
        raw[i].probeCount.store(cur >> 1, std::memory_order_relaxed);
    }
}

void GpuIndexIVFFlat::maybeDecayActivationStats_() {
    const uint64_t interval = activationDecayInterval_;
    if (interval == 0) {
        return;
    }

    uint64_t count = searchCountSinceDecay_.fetch_add(
                             1, std::memory_order_relaxed) +
            1;
    if (count < interval) {
        return;
    }

    // Only a thread whose observation is still current resets the counter and
    // performs the O(nlist) decay. Under contention, the latest contender can
    // win; a single interval boundary therefore cannot decay twice.
    if (searchCountSinceDecay_.compare_exchange_strong(
                count, 0, std::memory_order_relaxed)) {
        decayActivationStats();
    }
}

void GpuIndexIVFFlat::setActivationDecayInterval(uint64_t searchCount) {
    activationDecayInterval_ = searchCount;
    searchCountSinceDecay_.store(0, std::memory_order_relaxed);
}

uint64_t GpuIndexIVFFlat::getActivationDecayInterval() const {
    return activationDecayInterval_;
}

GpuIndexIVFFlat::AutoFetchStats GpuIndexIVFFlat::getAutoFetchStats() const {
    return autoFetchStats_;
}

void GpuIndexIVFFlat::resetAutoFetchStats() {
    autoFetchStats_ = {0, 0, 0};
}

void GpuIndexIVFFlat::setCpuOffloadProfilingEnabled(bool enable) {
    cpuOffloadProfilingEnabled_.store(enable, std::memory_order_release);
}

bool GpuIndexIVFFlat::isCpuOffloadProfilingEnabled() const {
    return cpuOffloadProfilingEnabled_.load(std::memory_order_acquire);
}

GpuIndexIVFFlat::CpuOffloadStats GpuIndexIVFFlat::getCpuOffloadStats() const {
    std::lock_guard<std::mutex> lk(cpuOffloadStatsMutex_);
    return cpuOffloadStats_;
}

void GpuIndexIVFFlat::resetCpuOffloadStats() {
    std::lock_guard<std::mutex> lk(cpuOffloadStatsMutex_);
    cpuOffloadStats_ = CpuOffloadStats{};
}

void GpuIndexIVFFlat::mergeCpuOffloadStats_(
        const CpuOffloadStats& delta) const {
    {
        std::lock_guard<std::mutex> lk(cpuOffloadStatsMutex_);
        cpuOffloadStats_.totalSearches += delta.totalSearches;
        cpuOffloadStats_.searchImplSearches += delta.searchImplSearches;
        cpuOffloadStats_.searchPreassignedSearches +=
                delta.searchPreassignedSearches;
        cpuOffloadStats_.fastPathSearches += delta.fastPathSearches;
        cpuOffloadStats_.partitionedSearches += delta.partitionedSearches;
        cpuOffloadStats_.gpuOnlySearches += delta.gpuOnlySearches;
        cpuOffloadStats_.cpuOnlySearches += delta.cpuOnlySearches;
        cpuOffloadStats_.mixedSearches += delta.mixedSearches;
        cpuOffloadStats_.emptySearches += delta.emptySearches;
        cpuOffloadStats_.totalQueries += delta.totalQueries;
        cpuOffloadStats_.totalProbes += delta.totalProbes;
        cpuOffloadStats_.gpuProbes += delta.gpuProbes;
        cpuOffloadStats_.cpuProbes += delta.cpuProbes;
        cpuOffloadStats_.ignoredProbes += delta.ignoredProbes;
        cpuOffloadStats_.outputValues += delta.outputValues;
        cpuOffloadStats_.lockWaitNs += delta.lockWaitNs;
        cpuOffloadStats_.hostQueryCopyNs += delta.hostQueryCopyNs;
        cpuOffloadStats_.coarseQuantizationNs += delta.coarseQuantizationNs;
        cpuOffloadStats_.activationRecordNs += delta.activationRecordNs;
        cpuOffloadStats_.partitionNs += delta.partitionNs;
        cpuOffloadStats_.stagingAllocNs += delta.stagingAllocNs;
        cpuOffloadStats_.gpuSearchNs += delta.gpuSearchNs;
        cpuOffloadStats_.cpuSearchNs += delta.cpuSearchNs;
        cpuOffloadStats_.mergeNs += delta.mergeNs;
        cpuOffloadStats_.outputCopyNs += delta.outputCopyNs;
        cpuOffloadStats_.helperTotalNs += delta.helperTotalNs;
        cpuOffloadStats_.searchImplTotalNs += delta.searchImplTotalNs;
        cpuOffloadStats_.searchPreassignedTotalNs +=
                delta.searchPreassignedTotalNs;
        cpuOffloadStats_.fastPathCpuSearchNs += delta.fastPathCpuSearchNs;
        cpuOffloadStats_.gpuSideNprobeMax =
                std::max(cpuOffloadStats_.gpuSideNprobeMax, delta.gpuSideNprobeMax);
        cpuOffloadStats_.cpuSideNprobeMax =
                std::max(cpuOffloadStats_.cpuSideNprobeMax, delta.cpuSideNprobeMax);
        cpuOffloadStats_.gpuPaddingProbesRemoved +=
                delta.gpuPaddingProbesRemoved;
        cpuOffloadStats_.cpuPaddingProbesRemoved +=
                delta.cpuPaddingProbesRemoved;
        cpuOffloadStats_.compactBuildNs += delta.compactBuildNs;
        cpuOffloadStats_.mixedCompactSearches += delta.mixedCompactSearches;
        cpuOffloadStats_.compactEnabled += delta.compactEnabled;
        cpuOffloadStats_.gpuSideWallNs += delta.gpuSideWallNs;
        cpuOffloadStats_.cpuSideWallNs += delta.cpuSideWallNs;
        cpuOffloadStats_.sideOverlapWaitNs += delta.sideOverlapWaitNs;
        cpuOffloadStats_.mixedOverlapWallNs += delta.mixedOverlapWallNs;
        cpuOffloadStats_.overlapEnabled += delta.overlapEnabled;
        cpuOffloadStats_.overlapEffectiveSavedNs +=
                delta.overlapEffectiveSavedNs;
        cpuOffloadStats_.scratchEnabled += delta.scratchEnabled;
        cpuOffloadStats_.scratchReusedBytes += delta.scratchReusedBytes;
        cpuOffloadStats_.scratchCapacityBytes =
                std::max(cpuOffloadStats_.scratchCapacityBytes,
                         delta.scratchCapacityBytes);
        cpuOffloadStats_.scratchGrowNs += delta.scratchGrowNs;
    }
    writeCpuOffloadProfileLog_(delta, config_.device, nlist, d);
}

std::vector<size_t> GpuIndexIVFFlat::getListDataSizes() const {
    std::vector<size_t> sizes(nlist, 0);
    std::lock_guard<std::mutex> lk(evictionMutex_);
    DeviceScope scope(config_.device);

    size_t gpuCodeSize = static_cast<size_t>(d) * sizeof(float);
    for (idx_t i = 0; i < nlist; i++) {
        if (!ownsListUnlocked_(i)) {
            continue;
        }
        if (index_ && index_->isListOnGpu(i)) {
            sizes[i] = static_cast<size_t>(index_->getListLength(i)) *
                    (gpuCodeSize + sizeof(idx_t));
            continue;
        }
        auto cacheIt = cpuListCache_.find(i);
        if (cacheIt != cpuListCache_.end()) {
            const auto& cache = cacheIt->second;
            if (cache.backingType == CpuCacheBackingType::InternalCopy) {
                sizes[i] = cache.codes.size() +
                        cache.ids.size() * sizeof(idx_t);
            } else if (cache.externalIndex && cache.externalIndex->invlists) {
                auto* il = cache.externalIndex->invlists;
                sizes[i] = il->list_size(cache.externalListId) *
                        (il->code_size + sizeof(idx_t));
            }
            continue;
        }
        if (externalIndex_ && externalIndex_->invlists) {
            auto* il = externalIndex_->invlists;
            sizes[i] = il->list_size(i) * (il->code_size + sizeof(idx_t));
        }
    }
    return sizes;
}

// NOTE: T-E: expose the {listId, gpuPtr, bytes} triples for all
// GPU-resident IVF lists on this shard. The coordinated-shrink layout RPC
// (T-F) consumes this and attributes each list to its owning pool chunk.
//
// INV-6 atomic snapshot: we hold evictionMutex_ for the duration of the
// traversal, which is the same mutex that serializes
// evict/fetch/migrate/chunk-callback paths, so the snapshot is consistent.
std::vector<int64_t> GpuIndexIVFFlat::getResidentListPtrs() const {
    std::vector<int64_t> result;
    std::lock_guard<std::mutex> lk(evictionMutex_);
    if (gpuPtrToListId_.empty()) {
        return result;
    }

    result.reserve(gpuPtrToListId_.size() * 3);
    for (const auto& kv : gpuPtrToListId_) {
        idx_t lid = kv.second;
        if (lid < 0 || lid >= nlist) {
            continue; // defensive: skip any stale/corrupt entry
        }
        if (!ownsListUnlocked_(lid)) {
            continue;
        }
        int64_t bytes = 0;
        if (index_ && index_->isListOnGpu(lid)) {
            bytes = static_cast<int64_t>(
                    static_cast<size_t>(index_->getListLength(lid)) *
                    (static_cast<size_t>(d) * sizeof(float) + sizeof(idx_t)));
        }
        result.push_back(static_cast<int64_t>(lid));
        result.push_back(reinterpret_cast<int64_t>(kv.first));
        result.push_back(bytes);
    }
    return result;
}

size_t GpuIndexIVFFlat::fetchMissingListsForSearch_(
        const std::vector<idx_t>& listIds) {
    // NOTE: R1: check missPolicy_ instead of removed autoFetchEnabled_
    if (missPolicy_ != IvfListMissPolicy::AutoFetch) {
        return 0;
    }

    // Find which lists are in the CPU cache (i.e., evicted from GPU)
    std::vector<idx_t> toFetch;
    toFetch.reserve(listIds.size());

    for (auto listId : listIds) {
        if (listId < 0 || listId >= nlist) {
            continue;
        }
        // Check if this list is in CPU cache (meaning it was evicted)
        if (cpuListCache_.count(listId) > 0) {
            toFetch.push_back(listId);
        }
    }

    if (toFetch.empty()) {
        return 0;
    }

    // Load missing lists from CPU cache to GPU.
    // If the pool is too full, evict cold lists first (AutoFetch-specific).
    size_t totalBytes = 0;
    for (auto listId : toFetch) {
        size_t estBytes = estimateListGpuBytes_(listId);
        if (estBytes > 0) {
            auto poolStats = resources_->getPreallocPoolStats();
            auto it = poolStats.find(config_.device);
            if (it != poolStats.end() && it->second.freeBytes < estBytes) {
                size_t deficit = estBytes - it->second.freeBytes;
                evictForBytes_(deficit);
            }
        }
        size_t bytes = loadCentroidToGpuUnlocked_(listId);
        totalBytes += bytes;
    }

    // Update statistics
    autoFetchStats_.totalFetches++;
    autoFetchStats_.totalListsFetched += toFetch.size();
    autoFetchStats_.totalBytesFetched += totalBytes;

    return toFetch.size();
}

void GpuIndexIVFFlat::search_preassigned(
        idx_t n,
        const float* x,
        idx_t k,
        const idx_t* assign,
        const float* centroid_dis,
        float* distances,
        idx_t* labels,
        bool store_pairs,
        const SearchParametersIVF* params,
        IndexIVFStats* stats) const {
    // Keep behavior consistent with the base class for untrained/empty cases.
    // The base implementation will validate k, training, etc.
    if (n == 0 || k == 0) {
        return;
    }

    // Ours issues direct staged search_preassigned() calls. Keep their LFU
    // half-life identical to the ordinary search() path instead of silently
    // accumulating lifetime counts forever.
    struct SearchPreassignedEpilogueGuard {
        GpuIndexIVFFlat* self;
        ~SearchPreassignedEpilogueGuard() {
            self->maybeDecayActivationStats_();
        }
    };
    SearchPreassignedEpilogueGuard epilogue{
            const_cast<GpuIndexIVFFlat*>(this)};

    const bool profileCpuOffload =
            missPolicy_ == IvfListMissPolicy::CpuOffload &&
            cpuOffloadProfilingEnabled_.load(std::memory_order_acquire);
    CpuOffloadStats statsDelta;
    const uint64_t searchStartNs =
            profileCpuOffload ? getCurrentTimeNanos_() : 0;

    waitForPoolShrinkBarrier_();

    const uint64_t lockStartNs =
            profileCpuOffload ? getCurrentTimeNanos_() : 0;

    // StandardGpuResources owns one LIFO temporary-memory stack per device.
    // A pool resize callback may run on another host thread and mutate IVF list
    // residency. Hold the same mutex that callbacks try_lock so search sees a
    // stable list pointer table and callbacks defer instead of racing the scan.
    std::unique_lock<std::mutex> searchStateLock(evictionMutex_);
    if (profileCpuOffload) {
        statsDelta.lockWaitNs += getCurrentTimeNanos_() - lockStartNs;
    }

    idx_t use_nprobe = params ? params->nprobe : this->nprobe;

    if (missPolicy_ == IvfListMissPolicy::CpuOffload &&
        cpuOffloadFastPathEnabled_.load(std::memory_order_acquire) &&
        externalIndex_ &&
        externalBackingMatchesOwnerSet_ &&
        gpuResidentCount_.load(std::memory_order_acquire) == 0) {
        FAISS_THROW_IF_NOT(use_nprobe > 0);
        if (assign && listActivationStats_) {
            uint64_t activationStartNs =
                    profileCpuOffload ? getCurrentTimeNanos_() : 0;
            const size_t total = (size_t)n * (size_t)use_nprobe;
            const_cast<GpuIndexIVFFlat*>(this)->recordListProbes_(
                    assign, total, /*ownedOnly=*/true);
            if (profileCpuOffload) {
                statsDelta.activationRecordNs +=
                        getCurrentTimeNanos_() - activationStartNs;
            }
        }

        IVFSearchParameters baseParams;
        if (params) {
            baseParams = *params;
        }
        baseParams.nprobe = (size_t)use_nprobe;
        baseParams.max_codes = 0;

        // No GPU IVF pointer table is read on this path. Release the residency
        // mutex before the CPU search so high-RPS callers do not serialize on a
        // long externalIndex_ scan.
        searchStateLock.unlock();
        uint64_t cpuStartNs = profileCpuOffload ? getCurrentTimeNanos_() : 0;
        externalIndex_->search_preassigned(
                n,
                x,
                k,
                assign,
                centroid_dis,
                distances,
                labels,
                /*store_pairs=*/false,
                &baseParams,
                /*stats=*/nullptr);
        if (profileCpuOffload) {
            const size_t totalProbes = (size_t)n * (size_t)use_nprobe;
            uint64_t cpuElapsed = getCurrentTimeNanos_() - cpuStartNs;
            statsDelta.totalSearches++;
            statsDelta.searchPreassignedSearches++;
            statsDelta.fastPathSearches++;
            statsDelta.totalQueries += static_cast<uint64_t>(n);
            statsDelta.totalProbes += totalProbes;
            statsDelta.cpuProbes += totalProbes;
            statsDelta.outputValues +=
                    static_cast<uint64_t>((size_t)n * (size_t)k);
            statsDelta.cpuSearchNs += cpuElapsed;
            statsDelta.fastPathCpuSearchNs += cpuElapsed;
            statsDelta.searchPreassignedTotalNs +=
                    getCurrentTimeNanos_() - searchStartNs;
            const_cast<GpuIndexIVFFlat*>(this)->mergeCpuOffloadStats_(
                    statsDelta);
        }
        return;
    }

    // Record activations only for lists that this shard can actually serve
    // (owned by this shard). This avoids double-counting in multi-shard
    // IndexShardsIVF where all shards receive the full assign array but only
    // own a subset of IVF lists. Use one timestamp per batch; taking a clock
    // reading and checking residency on every probe is visible at high RPS.
    if (assign && nlist > 0 && listActivationStats_) {
        if (use_nprobe > 0) {
            uint64_t activationStartNs =
                    profileCpuOffload ? getCurrentTimeNanos_() : 0;
            size_t total = (size_t)n * (size_t)use_nprobe;
            const_cast<GpuIndexIVFFlat*>(this)->recordListProbes_(
                    assign, total, /*ownedOnly=*/true);
            if (profileCpuOffload) {
                statsDelta.activationRecordNs +=
                        getCurrentTimeNanos_() - activationStartNs;
            }
        }
    }

    // Fast path: no special miss policy or no CPU-side cache.
    if (missPolicy_ == IvfListMissPolicy::Error ||
        (cpuListCache_.empty() && externalBackingMatchesOwnerSet_)) {
        GpuIndexIVF::search_preassigned(
                n,
                x,
                k,
                assign,
                centroid_dis,
                distances,
                labels,
                store_pairs,
                params,
                stats);
        return;
    }

    // AutoFetch: load missing lists referenced by assign, then delegate.
    if (missPolicy_ == IvfListMissPolicy::AutoFetch) {
        if (use_nprobe <= 0) {
            GpuIndexIVF::search_preassigned(
                    n,
                    x,
                    k,
                    assign,
                    centroid_dis,
                    distances,
                    labels,
                    store_pairs,
                    params,
                    stats);
            return;
        }

        std::unordered_set<idx_t> uniqueListIds;
        uniqueListIds.reserve((size_t)use_nprobe);
        size_t total = (size_t)n * (size_t)use_nprobe;
        for (size_t i = 0; i < total; ++i) {
            idx_t lid = assign[i];
            if (lid >= 0 && lid < nlist) {
                uniqueListIds.insert(lid);
            }
        }

        if (!uniqueListIds.empty()) {
            std::vector<idx_t> listIdsToCheck(
                    uniqueListIds.begin(), uniqueListIds.end());
            const_cast<GpuIndexIVFFlat*>(this)->fetchMissingListsForSearch_(
                    listIdsToCheck);
        }

        GpuIndexIVF::search_preassigned(
                n,
                x,
                k,
                assign,
                centroid_dis,
                distances,
                labels,
                store_pairs,
                params,
                stats);
        return;
    }

    // CpuOffload: delegate to shared helper that partitions, searches both
    // sides, and merges results. Output goes directly to caller's buffers.
    if (missPolicy_ == IvfListMissPolicy::CpuOffload) {
        if (cpuListCache_.empty() && externalBackingMatchesOwnerSet_) {
            GpuIndexIVF::search_preassigned(
                    n,
                    x,
                    k,
                    assign,
                    centroid_dis,
                    distances,
                    labels,
                    store_pairs,
                    params,
                    stats);
            return;
        }

        FAISS_THROW_IF_NOT_MSG(
                externalIndex_,
                "GpuIndexIVFFlat::search_preassigned: CpuOffload policy requires "
                "an external CPU IndexIVFFlat backing index (configure via "
                "copyFromSelective or equivalent)");

        FAISS_THROW_IF_NOT(use_nprobe > 0);

        cpuOffloadSearch_(
                n,
                x,
                k,
                assign,
                centroid_dis,
                use_nprobe,
                distances,
                labels,
                params,
                profileCpuOffload ? &statsDelta : nullptr);

        if (profileCpuOffload) {
            statsDelta.totalSearches++;
            statsDelta.searchPreassignedSearches++;
            statsDelta.totalQueries += static_cast<uint64_t>(n);
            statsDelta.outputValues +=
                    static_cast<uint64_t>((size_t)n * (size_t)k);
            statsDelta.searchPreassignedTotalNs +=
                    getCurrentTimeNanos_() - searchStartNs;
            const_cast<GpuIndexIVFFlat*>(this)->mergeCpuOffloadStats_(
                    statsDelta);
        }

        return;
    }

    // Unknown policy: delegate to base for safety.
    GpuIndexIVF::search_preassigned(
            n,
            x,
            k,
            assign,
            centroid_dis,
            distances,
            labels,
            store_pairs,
            params,
            stats);
}

GpuIndexIVFFlat::ListAllocEstimate_ GpuIndexIVFFlat::estimateListAlloc_(
        idx_t listId) const {
    ListAllocEstimate_ out;
    out.listId = listId;
    if (!index_ || listId < 0 || listId >= nlist) {
        return out;
    }

    size_t numVecs = 0;
    auto it = cpuListCache_.find(listId);
    if (it != cpuListCache_.end()) {
        const auto& cache = it->second;
        if (cache.backingType == CpuCacheBackingType::InternalCopy) {
            numVecs = cache.ids.size();
            if (numVecs == 0 && !cache.codes.empty()) {
                numVecs = cache.codes.size() /
                        (static_cast<size_t>(d) * sizeof(float));
            }
        } else if (cache.externalIndex && cache.externalIndex->invlists) {
            numVecs = cache.externalIndex->invlists->list_size(
                    cache.externalListId);
        }
    } else if (index_->isListOnGpu(listId)) {
        numVecs = static_cast<size_t>(index_->getListLength(listId));
    } else if (externalIndex_ && externalIndex_->invlists) {
        numVecs = externalIndex_->invlists->list_size(listId);
    }

    if (numVecs == 0) {
        return out;
    }

    out.numVecs = static_cast<idx_t>(numVecs);
    out.dataBytes = index_->getGpuVectorsEncodingSize(out.numVecs);

    if (ivfFlatConfig_.indicesOptions == INDICES_32_BIT) {
        out.indexBytes = numVecs * sizeof(int);
    } else if (ivfFlatConfig_.indicesOptions == INDICES_64_BIT) {
        out.indexBytes = numVecs * sizeof(idx_t);
    } else {
        out.indexBytes = 0;
    }

    size_t roundedData = roundPoolAllocBytes_(out.dataBytes);
    size_t roundedIndices = roundPoolAllocBytes_(out.indexBytes);
    out.totalBytes = roundedData + roundedIndices;
    out.maxAllocBytes = std::max(roundedData, roundedIndices);
    out.valid = out.totalBytes > 0;
    return out;
}

size_t GpuIndexIVFFlat::estimateListGpuBytes_(idx_t listId) const {
    return estimateListAlloc_(listId).totalBytes;
}

void GpuIndexIVFFlat::cpuOffloadSearch_(
        idx_t n,
        const float* x,
        idx_t k,
        const idx_t* coarseIndices,
        const float* coarseDistances,
        int use_nprobe,
        float* distances,
        idx_t* labels,
        const SearchParametersIVF* params,
        CpuOffloadStats* statsDelta) const {
    const bool profile = statsDelta != nullptr;
    struct HelperTimingGuard {
        CpuOffloadStats* stats;
        uint64_t startNs;
        ~HelperTimingGuard() {
            if (stats) {
                stats->helperTotalNs += getCurrentTimeNanos_() - startNs;
            }
        }
    } helperGuard{statsDelta, profile ? getCurrentTimeNanos_() : 0};

    // Prepare IVF search parameters for both GPU and CPU paths.
    IVFSearchParameters baseParams;
    if (params) {
        baseParams = *params;
    }
    baseParams.nprobe = (size_t)use_nprobe;
    baseParams.max_codes = 0;

    const bool compactMixedEnabled =
            cpuOffloadCompactMixedEnabled_.load(std::memory_order_acquire);
    const bool overlapMixedEnabled =
            cpuOffloadOverlapMixedEnabled_.load(std::memory_order_acquire);
    const bool scratchEnabled =
            cpuOffloadScratchEnabled_.load(std::memory_order_acquire);

    auto resizeIdxBuffer = [&](std::vector<idx_t>& buffer,
                               size_t count,
                               idx_t fillValue,
                               bool fill) {
        const size_t oldCapacityBytes = buffer.capacity() * sizeof(idx_t);
        const size_t requestedBytes = count * sizeof(idx_t);
        uint64_t startNs = profile ? getCurrentTimeNanos_() : 0;
        buffer.resize(count);
        if (fill) {
            std::fill(buffer.begin(), buffer.end(), fillValue);
        }
        if (statsDelta && scratchEnabled) {
            const uint64_t elapsed = getCurrentTimeNanos_() - startNs;
            if (oldCapacityBytes >= requestedBytes) {
                statsDelta->scratchReusedBytes += requestedBytes;
            } else {
                statsDelta->scratchGrowNs += elapsed;
            }
        }
    };
    auto resizeFloatBuffer = [&](std::vector<float>& buffer,
                                 size_t count,
                                 float fillValue,
                                 bool fill) {
        const size_t oldCapacityBytes = buffer.capacity() * sizeof(float);
        const size_t requestedBytes = count * sizeof(float);
        uint64_t startNs = profile ? getCurrentTimeNanos_() : 0;
        buffer.resize(count);
        if (fill) {
            std::fill(buffer.begin(), buffer.end(), fillValue);
        }
        if (statsDelta && scratchEnabled) {
            const uint64_t elapsed = getCurrentTimeNanos_() - startNs;
            if (oldCapacityBytes >= requestedBytes) {
                statsDelta->scratchReusedBytes += requestedBytes;
            } else {
                statsDelta->scratchGrowNs += elapsed;
            }
        }
    };
    auto scratchCapacityBytes = [&]() -> uint64_t {
        if (!scratchEnabled) {
            return 0;
        }
        uint64_t bytes = 0;
        bytes += cpuOffloadScratch_.assignGpu.capacity() * sizeof(idx_t);
        bytes += cpuOffloadScratch_.assignCpu.capacity() * sizeof(idx_t);
        bytes += cpuOffloadScratch_.compactAssignGpu.capacity() * sizeof(idx_t);
        bytes += cpuOffloadScratch_.compactAssignCpu.capacity() * sizeof(idx_t);
        bytes += cpuOffloadScratch_.compactDistGpu.capacity() * sizeof(float);
        bytes += cpuOffloadScratch_.compactDistCpu.capacity() * sizeof(float);
        bytes += cpuOffloadScratch_.sideDistancesGpu.capacity() * sizeof(float);
        bytes += cpuOffloadScratch_.sideLabelsGpu.capacity() * sizeof(idx_t);
        bytes += cpuOffloadScratch_.sideDistancesCpu.capacity() * sizeof(float);
        bytes += cpuOffloadScratch_.sideLabelsCpu.capacity() * sizeof(idx_t);
        bytes += cpuOffloadScratch_.finalDistances.capacity() * sizeof(float);
        bytes += cpuOffloadScratch_.finalLabels.capacity() * sizeof(idx_t);
        return bytes;
    };

    // (C) INV-CO-1 / INV-CO-7: all-CPU fast-path. When this shard has zero
    // GPU residency (regular pool + pinned both empty), every probe must
    // resolve to either an owned CPU-cached list or a non-owned list.
    // - Owned lists are present in externalIndex_ (build_sharded_ivfflat_
    //   cpu_offload_index populates externalIndex_ with copy_lists_to of
    //   owned IDs only).
    // - Non-owned lists have list_size==0 in externalIndex_ → IVFFlat
    //   search auto-skips, exactly as the partition-based path does by
    //   masking them to (idx_t)-1.
    // Therefore passing the original ``coarseIndices`` to externalIndex_
    // yields bitwise-equivalent output without partition / dual search /
    // merge / staging vector allocations. See AUDIT §3.3 + INV-CO-1.
    if (cpuOffloadFastPathEnabled_.load(std::memory_order_acquire) &&
        externalIndex_ &&
        externalBackingMatchesOwnerSet_ &&
        gpuResidentCount_.load(std::memory_order_acquire) == 0) {
        if (statsDelta) {
            size_t totalProbes = (size_t)n * (size_t)use_nprobe;
            statsDelta->fastPathSearches++;
            statsDelta->totalProbes += totalProbes;
            statsDelta->cpuProbes += totalProbes;
        }

        uint64_t cpuStartNs = profile ? getCurrentTimeNanos_() : 0;
        externalIndex_->search_preassigned(
                n,
                x,
                k,
                coarseIndices,
                coarseDistances,
                distances,
                labels,
                /*store_pairs=*/false,
                &baseParams,
                /*stats=*/nullptr);
        if (statsDelta) {
            uint64_t elapsed = getCurrentTimeNanos_() - cpuStartNs;
            statsDelta->cpuSearchNs += elapsed;
            statsDelta->fastPathCpuSearchNs += elapsed;
        }
        return;
    }

    // Partition assignments into GPU-handled and CPU-handled lists.
    uint64_t partitionStartNs = profile ? getCurrentTimeNanos_() : 0;
    size_t totalProbes = (size_t)n * (size_t)use_nprobe;
    std::vector<idx_t> assignGpuLocal;
    std::vector<idx_t> assignCpuLocal;
    std::vector<idx_t>& assignGpu =
            scratchEnabled ? cpuOffloadScratch_.assignGpu : assignGpuLocal;
    std::vector<idx_t>& assignCpu =
            scratchEnabled ? cpuOffloadScratch_.assignCpu : assignCpuLocal;
    resizeIdxBuffer(assignGpu, totalProbes, (idx_t)-1, /*fill=*/true);
    resizeIdxBuffer(assignCpu, totalProbes, (idx_t)-1, /*fill=*/true);

    bool hasGpuLists = false;
    bool hasCpuLists = false;
    size_t gpuProbes = 0;
    size_t cpuProbes = 0;
    size_t ignoredProbes = 0;

    for (size_t pos = 0; pos < totalProbes; ++pos) {
        idx_t key = coarseIndices[pos];
        if (key < 0) {
            ++ignoredProbes;
            continue;
        }
        FAISS_THROW_IF_NOT_FMT(
                key < nlist,
                "cpuOffloadSearch_: invalid IVF list id %ld (nlist %ld)",
                key,
                nlist);

        bool onGpu = index_ && index_->isListOnGpu(key);
        bool inCpuCache = cpuListCache_.count(key) > 0;
        bool owned = ownsListUnlocked_(key);

        if (!owned) {
            ++ignoredProbes;
            continue;
        }

        if (onGpu) {
            assignGpu[pos] = key;
            hasGpuLists = true;
            ++gpuProbes;
        } else if (inCpuCache) {
            assignCpu[pos] = key;
            hasCpuLists = true;
            ++cpuProbes;
        } else {
            bool hasBackingData = false;
            if (externalIndex_ && externalIndex_->invlists) {
                hasBackingData =
                        externalIndex_->invlists->list_size(key) > 0;
            }
            if (hasBackingData) {
                assignCpu[pos] = key;
                hasCpuLists = true;
                ++cpuProbes;
                continue;
            }
            FAISS_THROW_IF_NOT_MSG(
                    false,
                    "cpuOffloadSearch_: probed lists must be either "
                    "GPU-resident or in CPU cache / external backing");
        }
    }
    if (statsDelta) {
        statsDelta->partitionedSearches++;
        statsDelta->totalProbes += totalProbes;
        statsDelta->gpuProbes += gpuProbes;
        statsDelta->cpuProbes += cpuProbes;
        statsDelta->ignoredProbes += ignoredProbes;
        statsDelta->partitionNs += getCurrentTimeNanos_() - partitionStartNs;
    }

    const double minGpuProbeFraction =
            cpuOffloadMinGpuProbeFraction_.load(std::memory_order_acquire);
    const bool lowGpuProbeFallback =
            minGpuProbeFraction > 0.0 && externalIndex_ &&
            externalBackingMatchesOwnerSet_ && hasGpuLists && hasCpuLists &&
            totalProbes > 0 &&
            (static_cast<double>(gpuProbes) /
             static_cast<double>(totalProbes)) < minGpuProbeFraction;
    if (lowGpuProbeFallback) {
        if (statsDelta) {
            statsDelta->cpuOnlySearches++;
        }
        uint64_t cpuStartNs = profile ? getCurrentTimeNanos_() : 0;
        externalIndex_->search_preassigned(
                n,
                x,
                k,
                coarseIndices,
                coarseDistances,
                distances,
                labels,
                /*store_pairs=*/false,
                &baseParams,
                /*stats=*/nullptr);
        if (statsDelta) {
            statsDelta->cpuSearchNs += getCurrentTimeNanos_() - cpuStartNs;
        }
        return;
    }

    auto stream = resources_->getDefaultStream(config_.device);
    auto syncForTiming = [&]() {
        if (profile) {
            CUDA_VERIFY(cudaStreamSynchronize(stream));
        }
    };

    // (DEL-P1) Single-side fast paths: when only one side has probes after
    // partition, write directly into caller buffers — no D_gpu/I_gpu or
    // D_cpu/I_cpu staging vectors, no per-side merge step.
    if (hasGpuLists && !hasCpuLists) {
        if (statsDelta) {
            statsDelta->gpuOnlySearches++;
        }
        syncForTiming();
        uint64_t gpuStartNs = profile ? getCurrentTimeNanos_() : 0;
        GpuIndexIVF::search_preassigned(
                n,
                x,
                k,
                assignGpu.data(),
                coarseDistances,
                distances,
                labels,
                /*store_pairs=*/false,
                &baseParams,
                /*stats=*/nullptr);
        syncForTiming();
        if (statsDelta) {
            statsDelta->gpuSearchNs += getCurrentTimeNanos_() - gpuStartNs;
        }
        return;
    }
    if (hasCpuLists && !hasGpuLists) {
        if (statsDelta) {
            statsDelta->cpuOnlySearches++;
        }
        uint64_t cpuStartNs = profile ? getCurrentTimeNanos_() : 0;
        externalIndex_->search_preassigned(
                n,
                x,
                k,
                assignCpu.data(),
                coarseDistances,
                distances,
                labels,
                /*store_pairs=*/false,
                &baseParams,
                /*stats=*/nullptr);
        if (statsDelta) {
            statsDelta->cpuSearchNs += getCurrentTimeNanos_() - cpuStartNs;
        }
        return;
    }
    if (!hasGpuLists && !hasCpuLists) {
        if (statsDelta) {
            statsDelta->emptySearches++;
        }
        float neutral = (metric_type == METRIC_L2)
                ? std::numeric_limits<float>::infinity()
                : -std::numeric_limits<float>::infinity();
        std::fill(distances, distances + (size_t)n * (size_t)k, neutral);
        std::fill(labels, labels + (size_t)n * (size_t)k, idx_t(-1));
        return;
    }

    // Mixed case: both sides have probes — must stage and merge.
    if (statsDelta) {
        statsDelta->mixedSearches++;
    }
    uint64_t allocStartNs = profile ? getCurrentTimeNanos_() : 0;
    std::vector<float> D_gpu_local;
    std::vector<idx_t> I_gpu_local;
    std::vector<float> D_cpu_local;
    std::vector<idx_t> I_cpu_local;
    std::vector<float>& D_gpu =
            scratchEnabled ? cpuOffloadScratch_.sideDistancesGpu : D_gpu_local;
    std::vector<idx_t>& I_gpu =
            scratchEnabled ? cpuOffloadScratch_.sideLabelsGpu : I_gpu_local;
    std::vector<float>& D_cpu =
            scratchEnabled ? cpuOffloadScratch_.sideDistancesCpu : D_cpu_local;
    std::vector<idx_t>& I_cpu =
            scratchEnabled ? cpuOffloadScratch_.sideLabelsCpu : I_cpu_local;
    const size_t resultValues = (size_t)n * (size_t)k;
    resizeFloatBuffer(D_gpu, resultValues, 0.0f, /*fill=*/false);
    resizeIdxBuffer(I_gpu, resultValues, idx_t(-1), /*fill=*/false);
    resizeFloatBuffer(D_cpu, resultValues, 0.0f, /*fill=*/false);
    resizeIdxBuffer(I_cpu, resultValues, idx_t(-1), /*fill=*/false);
    if (statsDelta) {
        statsDelta->stagingAllocNs += getCurrentTimeNanos_() - allocStartNs;
        if (scratchEnabled) {
            statsDelta->scratchEnabled++;
        }
    }

    IVFSearchParameters gpuParams = baseParams;
    IVFSearchParameters cpuParams = baseParams;
    const idx_t* gpuAssignData = assignGpu.data();
    const idx_t* cpuAssignData = assignCpu.data();
    const float* gpuDistData = coarseDistances;
    const float* cpuDistData = coarseDistances;
    size_t gpuSideNprobe = static_cast<size_t>(use_nprobe);
    size_t cpuSideNprobe = static_cast<size_t>(use_nprobe);
    std::vector<idx_t> compactAssignGpuLocal;
    std::vector<idx_t> compactAssignCpuLocal;
    std::vector<float> compactDistGpuLocal;
    std::vector<float> compactDistCpuLocal;

    if (compactMixedEnabled) {
        uint64_t compactStartNs = profile ? getCurrentTimeNanos_() : 0;
        size_t maxGpuPerQuery = 0;
        size_t maxCpuPerQuery = 0;
        for (idx_t qi = 0; qi < n; ++qi) {
            size_t gpuCount = 0;
            size_t cpuCount = 0;
            const size_t rowBase =
                    static_cast<size_t>(qi) * static_cast<size_t>(use_nprobe);
            for (int pi = 0; pi < use_nprobe; ++pi) {
                const size_t src = rowBase + static_cast<size_t>(pi);
                if (assignGpu[src] >= 0) {
                    ++gpuCount;
                }
                if (assignCpu[src] >= 0) {
                    ++cpuCount;
                }
            }
            maxGpuPerQuery = std::max(maxGpuPerQuery, gpuCount);
            maxCpuPerQuery = std::max(maxCpuPerQuery, cpuCount);
        }
        FAISS_THROW_IF_NOT(maxGpuPerQuery > 0 && maxCpuPerQuery > 0);

        std::vector<idx_t>& compactAssignGpu = scratchEnabled
                ? cpuOffloadScratch_.compactAssignGpu
                : compactAssignGpuLocal;
        std::vector<idx_t>& compactAssignCpu = scratchEnabled
                ? cpuOffloadScratch_.compactAssignCpu
                : compactAssignCpuLocal;
        std::vector<float>& compactDistGpu = scratchEnabled
                ? cpuOffloadScratch_.compactDistGpu
                : compactDistGpuLocal;
        std::vector<float>& compactDistCpu = scratchEnabled
                ? cpuOffloadScratch_.compactDistCpu
                : compactDistCpuLocal;

        resizeIdxBuffer(
                compactAssignGpu,
                static_cast<size_t>(n) * maxGpuPerQuery,
                idx_t(-1),
                /*fill=*/true);
        resizeFloatBuffer(
                compactDistGpu,
                static_cast<size_t>(n) * maxGpuPerQuery,
                0.0f,
                /*fill=*/true);
        resizeIdxBuffer(
                compactAssignCpu,
                static_cast<size_t>(n) * maxCpuPerQuery,
                idx_t(-1),
                /*fill=*/true);
        resizeFloatBuffer(
                compactDistCpu,
                static_cast<size_t>(n) * maxCpuPerQuery,
                0.0f,
                /*fill=*/true);

        for (idx_t qi = 0; qi < n; ++qi) {
            const size_t oldRow =
                    static_cast<size_t>(qi) * static_cast<size_t>(use_nprobe);
            const size_t gpuRow = static_cast<size_t>(qi) * maxGpuPerQuery;
            const size_t cpuRow = static_cast<size_t>(qi) * maxCpuPerQuery;
            size_t gpuOut = 0;
            size_t cpuOut = 0;
            for (int pi = 0; pi < use_nprobe; ++pi) {
                const size_t src = oldRow + static_cast<size_t>(pi);
                const float dist = coarseDistances ? coarseDistances[src] : 0.0f;
                if (assignGpu[src] >= 0) {
                    compactAssignGpu[gpuRow + gpuOut] = assignGpu[src];
                    compactDistGpu[gpuRow + gpuOut] = dist;
                    ++gpuOut;
                }
                if (assignCpu[src] >= 0) {
                    compactAssignCpu[cpuRow + cpuOut] = assignCpu[src];
                    compactDistCpu[cpuRow + cpuOut] = dist;
                    ++cpuOut;
                }
            }
        }

        gpuSideNprobe = maxGpuPerQuery;
        cpuSideNprobe = maxCpuPerQuery;
        gpuParams.nprobe = gpuSideNprobe;
        cpuParams.nprobe = cpuSideNprobe;
        gpuAssignData = compactAssignGpu.data();
        cpuAssignData = compactAssignCpu.data();
        gpuDistData = compactDistGpu.data();
        cpuDistData = compactDistCpu.data();

        if (statsDelta) {
            statsDelta->compactBuildNs += getCurrentTimeNanos_() - compactStartNs;
            statsDelta->mixedCompactSearches++;
            statsDelta->compactEnabled++;
            statsDelta->gpuSideNprobeMax =
                    std::max<uint64_t>(statsDelta->gpuSideNprobeMax,
                                       static_cast<uint64_t>(gpuSideNprobe));
            statsDelta->cpuSideNprobeMax =
                    std::max<uint64_t>(statsDelta->cpuSideNprobeMax,
                                       static_cast<uint64_t>(cpuSideNprobe));
            statsDelta->gpuPaddingProbesRemoved +=
                    static_cast<uint64_t>(
                            static_cast<size_t>(n) *
                            (static_cast<size_t>(use_nprobe) - gpuSideNprobe));
            statsDelta->cpuPaddingProbesRemoved +=
                    static_cast<uint64_t>(
                            static_cast<size_t>(n) *
                            (static_cast<size_t>(use_nprobe) - cpuSideNprobe));
        }
    } else if (statsDelta) {
        statsDelta->gpuSideNprobeMax =
                std::max<uint64_t>(statsDelta->gpuSideNprobeMax,
                                   static_cast<uint64_t>(gpuSideNprobe));
        statsDelta->cpuSideNprobeMax =
                std::max<uint64_t>(statsDelta->cpuSideNprobeMax,
                                   static_cast<uint64_t>(cpuSideNprobe));
    }

    auto runGpuSearch = [&]() -> uint64_t {
        DeviceScope scope(config_.device);
        syncForTiming();
        uint64_t gpuStartNs = profile ? getCurrentTimeNanos_() : 0;
        GpuIndexIVF::search_preassigned(
                n,
                x,
                k,
                gpuAssignData,
                gpuDistData,
                D_gpu.data(),
                I_gpu.data(),
                /*store_pairs=*/false,
                &gpuParams,
                /*stats=*/nullptr);
        syncForTiming();
        return profile ? (getCurrentTimeNanos_() - gpuStartNs) : 0;
    };
    auto runCpuSearch = [&]() -> uint64_t {
        uint64_t cpuStartNs = profile ? getCurrentTimeNanos_() : 0;
        externalIndex_->search_preassigned(
                n,
                x,
                k,
                cpuAssignData,
                cpuDistData,
                D_cpu.data(),
                I_cpu.data(),
                /*store_pairs=*/false,
                &cpuParams,
                /*stats=*/nullptr);
        return profile ? (getCurrentTimeNanos_() - cpuStartNs) : 0;
    };

    const bool effectiveOverlap = overlapMixedEnabled && hasGpuLists && hasCpuLists;
    if (effectiveOverlap) {
        uint64_t overlapStartNs = profile ? getCurrentTimeNanos_() : 0;
        auto gpuFuture = std::async(std::launch::async, runGpuSearch);
        std::exception_ptr capturedError;
        uint64_t cpuElapsedNs = 0;
        uint64_t gpuElapsedNs = 0;
        try {
            cpuElapsedNs = runCpuSearch();
        } catch (...) {
            capturedError = std::current_exception();
        }
        uint64_t waitStartNs = profile ? getCurrentTimeNanos_() : 0;
        try {
            gpuElapsedNs = gpuFuture.get();
        } catch (...) {
            if (!capturedError) {
                capturedError = std::current_exception();
            }
        }
        uint64_t waitNs = profile ? (getCurrentTimeNanos_() - waitStartNs) : 0;
        if (capturedError) {
            std::rethrow_exception(capturedError);
        }
        if (statsDelta) {
            uint64_t wallNs = getCurrentTimeNanos_() - overlapStartNs;
            statsDelta->gpuSearchNs += gpuElapsedNs;
            statsDelta->cpuSearchNs += cpuElapsedNs;
            statsDelta->gpuSideWallNs += gpuElapsedNs;
            statsDelta->cpuSideWallNs += cpuElapsedNs;
            statsDelta->sideOverlapWaitNs += waitNs;
            statsDelta->mixedOverlapWallNs += wallNs;
            statsDelta->overlapEnabled++;
            uint64_t serialNs = gpuElapsedNs + cpuElapsedNs;
            if (serialNs > wallNs) {
                statsDelta->overlapEffectiveSavedNs += serialNs - wallNs;
            }
        }
    } else {
        uint64_t gpuElapsedNs = runGpuSearch();
        uint64_t cpuElapsedNs = runCpuSearch();
        if (statsDelta) {
            statsDelta->gpuSearchNs += gpuElapsedNs;
            statsDelta->cpuSearchNs += cpuElapsedNs;
            statsDelta->gpuSideWallNs += gpuElapsedNs;
            statsDelta->cpuSideWallNs += cpuElapsedNs;
        }
    }
    if (statsDelta) {
        statsDelta->scratchCapacityBytes =
                std::max(statsDelta->scratchCapacityBytes, scratchCapacityBytes());
    }

    // Merge GPU and CPU partial results directly. Avoid the extra 2*n*k
    // allDistances/allLabels staging vectors and copies used by merge_knn_results.
    uint64_t mergeStartNs = profile ? getCurrentTimeNanos_() : 0;
    const size_t kk = static_cast<size_t>(k);
    for (idx_t qi = 0; qi < n; ++qi) {
        const size_t base = static_cast<size_t>(qi) * kk;
        size_t gi = 0;
        size_t ci = 0;
        for (size_t out = 0; out < kk; ++out) {
            bool takeGpu = false;
            if (gi < kk && ci < kk) {
                float dg = D_gpu[base + gi];
                float dc = D_cpu[base + ci];
                takeGpu = (metric_type == METRIC_L2) ? (dg <= dc) : (dg >= dc);
            } else {
                takeGpu = gi < kk;
            }

            if (takeGpu) {
                distances[base + out] = D_gpu[base + gi];
                labels[base + out] = I_gpu[base + gi];
                ++gi;
            } else {
                distances[base + out] = D_cpu[base + ci];
                labels[base + out] = I_cpu[base + ci];
                ++ci;
            }
        }
    }
    if (statsDelta) {
        statsDelta->mergeNs += getCurrentTimeNanos_() - mergeStartNs;
    }
}

void GpuIndexIVFFlat::searchImpl_(
        idx_t n,
        const float* x,
        int k,
        float* distances,
        idx_t* labels,
        const SearchParameters* params) const {
    // Device should already be set by GpuIndex::search
    DeviceScope scope(config_.device);

    // RAII guard: runs after search completes on ALL exit paths.
    // Heavy resize work is drained by the per-index worker; request threads
    // only keep the lightweight activation decay responsibility.
    struct SearchEpilogueGuard {
        GpuIndexIVFFlat* self;
        ~SearchEpilogueGuard() {
            self->maybeDecayActivationStats_();
        }
    };
    SearchEpilogueGuard epilogue{const_cast<GpuIndexIVFFlat*>(this)};

    const bool profileCpuOffload =
            missPolicy_ == IvfListMissPolicy::CpuOffload &&
            cpuOffloadProfilingEnabled_.load(std::memory_order_acquire);
    CpuOffloadStats statsDelta;
    const uint64_t searchStartNs =
            profileCpuOffload ? getCurrentTimeNanos_() : 0;

    waitForPoolShrinkBarrier_();

    const uint64_t lockStartNs =
            profileCpuOffload ? getCurrentTimeNanos_() : 0;

    // Keep IVF residency stable for the whole search. Declare this after the
    // epilogue guard so it is released before pending shrink is drained.
    std::unique_lock<std::mutex> searchStateLock(
            const_cast<GpuIndexIVFFlat*>(this)->evictionMutex_);
    if (profileCpuOffload) {
        statsDelta.lockWaitNs += getCurrentTimeNanos_() - lockStartNs;
    }

    // NOTE: R2: Clean up fast-path dispatch.
    // Delegate to base when: (a) Error policy, or (b) no CPU-cached lists to handle.
    if (missPolicy_ == IvfListMissPolicy::Error ||
        (cpuListCache_.empty() && externalBackingMatchesOwnerSet_)) {
        GpuIndexIVF::searchImpl_(n, x, k, distances, labels, params);
        return;
    }

    auto stream = resources_->getDefaultStream(config_.device);

    // NOTE: R3: Unified coarse quantization — shared by stats
    // recording, AutoFetch, and CpuOffload.
    int use_nprobe = getCurrentNProbe_(params);

    // CpuOffload materializes host queries for both quantizer and CPU search.
    // Declared here so it outlives the CpuOffload block below.
    std::vector<float> hostQueries;

    const bool needsCoarseIndices =
            (missPolicy_ == IvfListMissPolicy::AutoFetch ||
             missPolicy_ == IvfListMissPolicy::CpuOffload ||
             (n > 0 && nlist > 0 && quantizer && listActivationStats_));

    std::vector<idx_t> coarseIndices;
    std::vector<float> coarseDistances;

    if (needsCoarseIndices && quantizer && n > 0 && nlist > 0) {
        if (use_nprobe > 0) {
            coarseIndices.resize(
                    static_cast<size_t>(n) * static_cast<size_t>(use_nprobe));
            coarseDistances.resize(
                    static_cast<size_t>(n) * static_cast<size_t>(use_nprobe));

            // CpuOffload needs host queries for both quantizer and CPU search.
            if (missPolicy_ == IvfListMissPolicy::CpuOffload) {
                uint64_t hostCopyStartNs =
                        profileCpuOffload ? getCurrentTimeNanos_() : 0;
                auto hq = toHost<float, 2>(
                        const_cast<float*>(x), stream, {n, this->d});
                hostQueries.assign(
                        hq.data(),
                        hq.data() + static_cast<size_t>(n) * this->d);
                if (profileCpuOffload) {
                    statsDelta.hostQueryCopyNs +=
                            getCurrentTimeNanos_() - hostCopyStartNs;
                }

                uint64_t quantizerStartNs =
                        profileCpuOffload ? getCurrentTimeNanos_() : 0;
                quantizer->search(
                        n,
                        hostQueries.data(),
                        use_nprobe,
                        coarseDistances.data(),
                        coarseIndices.data());
                if (profileCpuOffload) {
                    statsDelta.coarseQuantizationNs +=
                            getCurrentTimeNanos_() - quantizerStartNs;
                }
            } else {
                quantizer->search(
                        n,
                        x,
                        use_nprobe,
                        coarseDistances.data(),
                        coarseIndices.data());
            }

            // Record per-list probe statistics if enabled
            if (listActivationStats_) {
                uint64_t activationStartNs =
                        profileCpuOffload ? getCurrentTimeNanos_() : 0;
                const_cast<GpuIndexIVFFlat*>(this)->recordListProbes_(
                        coarseIndices.data(),
                        coarseIndices.size(),
                        /*ownedOnly=*/true);
                if (profileCpuOffload) {
                    statsDelta.activationRecordNs +=
                            getCurrentTimeNanos_() - activationStartNs;
                }
            }
        }
    }

    // AutoFetch: use already-computed coarseIndices (R3: no second quantizer->search())
    if (missPolicy_ == IvfListMissPolicy::AutoFetch) {
        if (cpuListCache_.empty()) {
            GpuIndexIVF::searchImpl_(n, x, k, distances, labels, params);
            return;
        }

        if (!coarseIndices.empty()) {
            // Deduplicate the list IDs from the shared coarse quantization result
            std::unordered_set<idx_t> uniqueListIds(
                    coarseIndices.begin(), coarseIndices.end());
            std::vector<idx_t> listIdsToCheck(
                    uniqueListIds.begin(), uniqueListIds.end());

            // Fetch any missing lists from CPU cache
            const_cast<GpuIndexIVFFlat*>(this)->fetchMissingListsForSearch_(
                    listIdsToCheck);
        }

        // Now perform the actual search
        GpuIndexIVF::searchImpl_(n, x, k, distances, labels, params);
        return;
    }

    // CpuOffload: joint GPU + CPU search with result merge.
    if (missPolicy_ == IvfListMissPolicy::CpuOffload) {
        if (cpuListCache_.empty() && externalBackingMatchesOwnerSet_) {
            GpuIndexIVF::searchImpl_(n, x, k, distances, labels, params);
            return;
        }

        FAISS_THROW_IF_NOT_MSG(
                externalIndex_,
                "GpuIndexIVFFlat::searchImpl_: CpuOffload policy requires an "
                "external CPU IndexIVFFlat backing index (configure via "
                "copyFromSelective or equivalent)");

        FAISS_THROW_IF_NOT(use_nprobe > 0);

        // hostQueries and coarseIndices/coarseDistances already computed above.
        // cpuOffloadSearch_ writes results to host buffers, then we copy to device.
        uint64_t finalAllocStartNs =
                profileCpuOffload ? getCurrentTimeNanos_() : 0;
        const bool scratchEnabled =
                cpuOffloadScratchEnabled_.load(std::memory_order_acquire);
        std::vector<float> finalDistancesLocal;
        std::vector<idx_t> finalLabelsLocal;
        std::vector<float>& finalDistances = scratchEnabled
                ? cpuOffloadScratch_.finalDistances
                : finalDistancesLocal;
        std::vector<idx_t>& finalLabels =
                scratchEnabled ? cpuOffloadScratch_.finalLabels : finalLabelsLocal;
        const size_t finalValueCount = (size_t)n * (size_t)k;
        const size_t oldFinalDistanceCapacity =
                finalDistances.capacity() * sizeof(float);
        const size_t oldFinalLabelCapacity =
                finalLabels.capacity() * sizeof(idx_t);
        finalDistances.resize(finalValueCount);
        finalLabels.resize(finalValueCount);
        if (profileCpuOffload) {
            const size_t finalDistanceBytes = finalValueCount * sizeof(float);
            const size_t finalLabelBytes = finalValueCount * sizeof(idx_t);
            if (scratchEnabled) {
                if (oldFinalDistanceCapacity >= finalDistanceBytes) {
                    statsDelta.scratchReusedBytes += finalDistanceBytes;
                }
                if (oldFinalLabelCapacity >= finalLabelBytes) {
                    statsDelta.scratchReusedBytes += finalLabelBytes;
                }
                if (oldFinalDistanceCapacity < finalDistanceBytes ||
                    oldFinalLabelCapacity < finalLabelBytes) {
                    statsDelta.scratchGrowNs +=
                            getCurrentTimeNanos_() - finalAllocStartNs;
                }
            }
            statsDelta.stagingAllocNs +=
                    getCurrentTimeNanos_() - finalAllocStartNs;
        }

        const IVFSearchParameters* ivfParams =
                dynamic_cast<const IVFSearchParameters*>(params);
        cpuOffloadSearch_(
                n,
                hostQueries.data(),
                k,
                coarseIndices.data(),
                coarseDistances.data(),
                use_nprobe,
                finalDistances.data(),
                finalLabels.data(),
                ivfParams,
                profileCpuOffload ? &statsDelta : nullptr);

        size_t numVals = (size_t)n * (size_t)k;
        if (profileCpuOffload) {
            CUDA_VERIFY(cudaStreamSynchronize(stream));
        }
        uint64_t outputCopyStartNs =
                profileCpuOffload ? getCurrentTimeNanos_() : 0;
        CUDA_VERIFY(cudaMemcpyAsync(
                distances,
                finalDistances.data(),
                numVals * sizeof(float),
                cudaMemcpyHostToDevice,
                stream));
        CUDA_VERIFY(cudaMemcpyAsync(
                labels,
                finalLabels.data(),
                numVals * sizeof(idx_t),
                cudaMemcpyHostToDevice,
                stream));
        if (profileCpuOffload) {
            CUDA_VERIFY(cudaStreamSynchronize(stream));
            statsDelta.outputCopyNs +=
                    getCurrentTimeNanos_() - outputCopyStartNs;
            statsDelta.totalSearches++;
            statsDelta.searchImplSearches++;
            statsDelta.totalQueries += static_cast<uint64_t>(n);
            statsDelta.outputValues +=
                    static_cast<uint64_t>((size_t)n * (size_t)k);
            statsDelta.searchImplTotalNs +=
                    getCurrentTimeNanos_() - searchStartNs;
            const_cast<GpuIndexIVFFlat*>(this)->mergeCpuOffloadStats_(
                    statsDelta);
        }

        return;
    }

    // Fallback safety: if we reach here with an unknown policy value, just
    // delegate to the base IVF implementation.
    GpuIndexIVF::searchImpl_(n, x, k, distances, labels, params);
}

void GpuIndexIVFFlat::addImpl_(idx_t n, const float* x, const idx_t* ids) {
    // When no-copy eviction with external CPU backing is enabled, we require
    // the IVF lists to remain consistent with the external source. For now,
    // enforce a read-only policy in this mode to avoid silent divergence.
    if (allowNoCopyEvict_ && externalIndex_) {
        FAISS_THROW_MSG(
                "GpuIndexIVFFlat::addImpl_: adding vectors is not allowed "
                "while no-copy eviction with external CPU backing is "
                "enabled; build a new GPU index or disable no-copy eviction");
    }

    GpuIndexIVF::addImpl_(n, x, ids);
}

void GpuIndexIVFFlat::train(idx_t n, const float* x) {
    DeviceScope scope(config_.device);

    // just in case someone changed our quantizer
    verifyIVFSettings_();

    if (this->is_trained) {
        FAISS_ASSERT(index_);
        if (should_use_cuvs(config_)) {
            // copy the IVF centroids to the cuVS index
            // in case it has been reset. This is because `reset` clears the
            // cuVS index and its centroids.
            // TODO: change this once the coarse quantizer is separated from
            // cuVS index
            updateQuantizer();
        };
        return;
    }

    FAISS_ASSERT(!index_);

    if (should_use_cuvs(config_)) {
#if defined USE_NVIDIA_CUVS
        setIndex_(
                resources_.get(),
                this->d,
                this->nlist,
                this->metric_type,
                this->metric_arg,
                false,   // no residual
                nullptr, // no scalar quantizer
                ivfFlatConfig_.interleavedLayout,
                ivfFlatConfig_.indicesOptions,
                config_.memorySpace);
        const raft::device_resources& raft_handle =
                resources_->getRaftHandleCurrentDevice();

        cuvs::neighbors::ivf_flat::index_params cuvs_index_params;
        cuvs_index_params.n_lists = nlist;
        cuvs_index_params.metric = metricFaissToCuvs(metric_type, false);
        cuvs_index_params.add_data_on_build = false;
        cuvs_index_params.kmeans_trainset_fraction =
                static_cast<double>(cp.max_points_per_centroid * nlist) /
                static_cast<double>(n);
        cuvs_index_params.kmeans_n_iters = cp.niter;

        auto cuvsIndex_ =
                std::static_pointer_cast<CuvsIVFFlat, IVFFlat>(index_);

        std::optional<cuvs::neighbors::ivf_flat::index<float, idx_t>>
                cuvs_ivfflat_index;

        if (getDeviceForAddress(x) >= 0) {
            auto dataset_d =
                    raft::make_device_matrix_view<const float, idx_t>(x, n, d);
            cuvs_ivfflat_index = cuvs::neighbors::ivf_flat::build(
                    raft_handle, cuvs_index_params, dataset_d);
        } else {
            auto dataset_h =
                    raft::make_host_matrix_view<const float, idx_t>(x, n, d);
            cuvs_ivfflat_index = cuvs::neighbors::ivf_flat::build(
                    raft_handle, cuvs_index_params, dataset_h);
        }

        if (isGpuIndex(quantizer)) {
            quantizer->train(
                    nlist, cuvs_ivfflat_index.value().centers().data_handle());
            quantizer->add(
                    nlist, cuvs_ivfflat_index.value().centers().data_handle());
        } else {
            // transfer centroids to host
            auto host_centroids = toHost<float, 2>(
                    cuvs_ivfflat_index.value().centers().data_handle(),
                    raft_handle.get_stream(),
                    {idx_t(nlist), this->d});
            quantizer->train(nlist, host_centroids.data());
            quantizer->add(nlist, host_centroids.data());
        }

        cuvsIndex_->setCuvsIndex(std::move(*cuvs_ivfflat_index));
#else
        FAISS_THROW_MSG(
                "cuVS has not been compiled into the current version so it cannot be used.");
#endif
    } else {
        // FIXME: GPUize more of this
        // First, make sure that the data is resident on the CPU, if it is not
        // on the CPU, as we depend upon parts of the CPU code
        auto hostData = toHost<float, 2>(
                (float*)x,
                resources_->getDefaultStream(config_.device),
                {n, this->d});
        trainQuantizer_(n, hostData.data());

        setIndex_(
                resources_.get(),
                this->d,
                this->nlist,
                this->metric_type,
                this->metric_arg,
                false,   // no residual
                nullptr, // no scalar quantizer
                ivfFlatConfig_.interleavedLayout,
                ivfFlatConfig_.indicesOptions,
                config_.memorySpace);
        updateQuantizer();
    }

    // The quantizer is now trained; construct the IVF index
    baseIndex_ = std::static_pointer_cast<IVFBase, IVFFlat>(index_);

    if (reserveMemoryVecs_) {
        if (should_use_cuvs(config_)) {
            FAISS_THROW_MSG(
                    "Pre-allocation of IVF lists is not supported with cuVS enabled.");
        } else
            index_->reserveMemory(reserveMemoryVecs_);
    }

    this->is_trained = true;
}

void GpuIndexIVFFlat::setIndex_(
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
        MemorySpace space) {
    if (should_use_cuvs(config_)) {
#if defined USE_NVIDIA_CUVS
        FAISS_THROW_IF_NOT_MSG(
                ivfFlatConfig_.indicesOptions == INDICES_64_BIT,
                "cuVS only supports INDICES_64_BIT");
        if (!ivfFlatConfig_.interleavedLayout) {
            fprintf(stderr,
                    "WARN: interleavedLayout is set to False with cuVS enabled. This will be ignored.\n");
        }
        index_.reset(new CuvsIVFFlat(
                resources,
                dim,
                nlist,
                metric,
                metricArg,
                useResidual,
                scalarQ,
                interleavedLayout,
                indicesOptions,
                space));
#else
        FAISS_THROW_MSG(
                "cuVS has not been compiled into the current version so it cannot be used.");
#endif
    } else {
        index_.reset(new IVFFlat(
                resources,
                dim,
                nlist,
                metric,
                metricArg,
                useResidual,
                scalarQ,
                interleavedLayout,
                indicesOptions,
                space));
    }

    // NOTE: Register pool eviction/fetch callbacks after index is created.
    // These enable pool shrink/expand to trigger IVF eviction/fetch using the
    // configured PoolEvictionStrategy (default LRU, based on listActivationStats_).
    // If the preallocated pool for this device doesn't exist yet, the callbacks are stored
    // as pending in StandardGpuResourcesImpl and applied when the pool is created.
    resources->registerPoolEvictionCallback(
            config_.device,
            [this](size_t bytesNeeded) -> size_t {
                uint64_t t0 = getCurrentTimeNanos_();
                enqueueDeferredShrink_(bytesNeeded);
                uint64_t done = getCurrentTimeNanos_();
                std::ostringstream fields;
                fields << "\"requested_bytes\":" << bytesNeeded
                       << ",\"freed_bytes\":0"
                       << ",\"deferred\":true"
                       << ",\"queued\":true"
                       << ",\"lock_wait_ms\":0"
                       << ",\"evict_ms\":0"
                       << ",\"total_ms\":"
                       << profileNsToMs_(done - t0);
                writeScaleProfileEvent_(
                        "ivf_index",
                        "ivf_pool_evict_callback",
                        config_.device,
                        fields.str());
                return 0;
            });
    resources->registerPoolFetchCallback(
            config_.device,
            [this](size_t bytesAvailable) -> size_t {
                uint64_t t0 = getCurrentTimeNanos_();
                bool droppedByConfig = !resizeWorkerFetchEnabled_();
                bool queued = !droppedByConfig &&
                        enqueueDeferredFetch_(bytesAvailable);
                bool droppedForShrink = !queued &&
                        pendingShrinkBytes_.load(std::memory_order_acquire) > 0;
                bool droppedForBudgetEffect = !queued &&
                        budgetEffectArmed_.load(std::memory_order_acquire) &&
                        budgetEffectCompletedGeneration_.load(
                                std::memory_order_acquire) == 0;
                uint64_t done = getCurrentTimeNanos_();
                std::ostringstream fields;
                fields << "\"available_bytes\":" << bytesAvailable
                       << ",\"loaded_bytes\":0"
                       << ",\"deferred\":true"
                       << ",\"queued\":"
                       << (queued ? "true" : "false")
                       << ",\"dropped_for_shrink\":"
                       << (droppedForShrink ? "true" : "false")
                       << ",\"dropped_for_budget_effect\":"
                       << (droppedForBudgetEffect ? "true" : "false")
                       << ",\"dropped_by_config\":"
                       << (droppedByConfig ? "true" : "false")
                       << ",\"lock_wait_ms\":0"
                       << ",\"fetch_ms\":0"
                       << ",\"total_ms\":"
                       << profileNsToMs_(done - t0);
                writeScaleProfileEvent_(
                        "ivf_index",
                        "ivf_pool_fetch_callback",
                        config_.device,
                        fields.str());
                return 0;
            });

    // NOTE: Register chunk-level callbacks for chunk-aware shrink.
    // Batch activation scoring is stale-safe and lock-free: it reads the
    // per-list atomic residency cache and only influences cold-chunk ordering.
    // The eviction callback below remains the authoritative locked check before
    // any IVF residency metadata is mutated.
    resources->registerChunkActivationBatchCallback(
            config_.device,
            [this](const std::vector<ChunkInfo>& chunks) -> std::vector<float> {
                uint64_t t0 = getCurrentTimeNanos_();
                std::vector<float> scores(chunks.size(), 0.0f);
                if (chunks.empty() || !index_) {
                    return scores;
                }

                size_t residentBytes = 0;
                size_t residentEntries = 0;
                size_t scoredLists = 0;
                double residentHeat = 0.0;
                uint64_t snapshotStart = t0;
                uint64_t snapshotEnd = t0;
                uint64_t sweepStart = t0;
                uint64_t sweepEnd = t0;

                struct BatchChunk {
                    size_t original = 0;
                    uintptr_t base = 0;
                    uintptr_t hi = 0;
                };
                struct ResidentEntry {
                    uintptr_t ptr = 0;
                    idx_t listId = -1;
                    size_t bytes = 0;
                    double heat = 0.0;
                };
                auto heatForList = [this](idx_t listId) -> double {
                    if (!listActivationStats_ || listId < 0 ||
                        listId >= this->nlist) {
                        return 0.0;
                    }
                    const auto& counters =
                            listActivationStats_[static_cast<size_t>(listId)];
                    uint64_t probes = counters.probeCount.load(
                            std::memory_order_relaxed);
                    return std::log1p(static_cast<double>(probes));
                };
                std::vector<BatchChunk> ordered;
                ordered.reserve(chunks.size());
                for (size_t i = 0; i < chunks.size(); ++i) {
                    ordered.push_back(
                            {i,
                             chunks[i].baseAddr,
                             chunks[i].baseAddr + chunks[i].totalBytes});
                }
                std::sort(
                        ordered.begin(),
                        ordered.end(),
                        [](const BatchChunk& a, const BatchChunk& b) {
                            return a.base < b.base;
                        });

                std::vector<ResidentEntry> resident;
                snapshotStart = getCurrentTimeNanos_();
                if (listResidencyScoreCache_ && this->nlist > 0) {
                    size_t scanLists = std::min<size_t>(
                            static_cast<size_t>(this->nlist),
                            listResidencyScoreCacheSize_);
                    resident.reserve(scanLists);
                    for (size_t listId = 0; listId < scanLists; ++listId) {
                        auto& entry = listResidencyScoreCache_[listId];
                        uintptr_t ptr = entry.residentGpuPtr.load(
                                std::memory_order_acquire);
                        uintptr_t indexPtr = entry.residentIndexGpuPtr.load(
                                std::memory_order_acquire);
                        double heat = heatForList(static_cast<idx_t>(listId));
                        if (ptr != 0) {
                            uint64_t bytes = entry.residentDataBytes.load(
                                    std::memory_order_acquire);
                            resident.push_back(
                                    {ptr,
                                     static_cast<idx_t>(listId),
                                     static_cast<size_t>(bytes),
                                     heat});
                        }
                        if (indexPtr != 0 && indexPtr != ptr) {
                            uint64_t bytes = entry.residentIndexBytes.load(
                                    std::memory_order_acquire);
                            resident.push_back(
                                    {indexPtr,
                                     static_cast<idx_t>(listId),
                                     static_cast<size_t>(bytes),
                                     heat});
                        }
                    }
                }
                std::sort(
                        resident.begin(),
                        resident.end(),
                        [](const ResidentEntry& a, const ResidentEntry& b) {
                            return a.ptr < b.ptr;
                        });
                snapshotEnd = getCurrentTimeNanos_();

                sweepStart = getCurrentTimeNanos_();
                size_t pos = 0;
                for (const auto& chunk : ordered) {
                    while (pos < resident.size() &&
                           resident[pos].ptr < chunk.base) {
                        ++pos;
                    }
                    size_t scan = pos;
                    size_t chunkBytes = 0;
                    size_t chunkEntries = 0;
                    double chunkHeat = 0.0;
                    std::unordered_set<idx_t> chunkLists;
                    while (scan < resident.size() &&
                           resident[scan].ptr < chunk.hi) {
                        chunkBytes += resident[scan].bytes;
                        ++chunkEntries;
                        if (chunkLists.insert(resident[scan].listId).second) {
                            chunkHeat += resident[scan].heat;
                        }
                        ++scan;
                    }
                    residentBytes += chunkBytes;
                    residentEntries += chunkEntries;
                    scoredLists += chunkLists.size();
                    residentHeat += chunkHeat;
                    scores[chunk.original] = static_cast<float>(chunkHeat);
                    pos = scan;
                }
                sweepEnd = getCurrentTimeNanos_();

                uint64_t done = getCurrentTimeNanos_();
                std::ostringstream fields;
                fields << "\"chunks\":" << chunks.size()
                       << ",\"scored_chunks\":" << chunks.size()
                       << ",\"resident_lists\":" << scoredLists
                       << ",\"scored_lists\":" << scoredLists
                       << ",\"resident_entries\":" << resident.size()
                       << ",\"resident_bytes\":" << residentBytes
                       << ",\"resident_heat\":" << residentHeat
                       << ",\"score_mode\":\"probe_count_heat\""
                       << ",\"cache_mode\":true"
                       << ",\"stale_safe\":true"
                       << ",\"lock_wait_ms\":0"
                       << ",\"snapshot_ms\":"
                       << profileNsToMs_(snapshotEnd - snapshotStart)
                       << ",\"sweep_ms\":"
                       << profileNsToMs_(sweepEnd - sweepStart)
                       << ",\"collect_ms\":"
                       << profileNsToMs_(snapshotEnd - snapshotStart)
                       << ",\"estimate_ms\":"
                       << profileNsToMs_(sweepEnd - sweepStart)
                       << ",\"total_ms\":"
                       << profileNsToMs_(done - t0);
                writeScaleProfileEvent_(
                        "ivf_index",
                        "ivf_chunk_activation_batch_callback",
                        config_.device,
                        fields.str());
                return scores;
            });
    resources->registerChunkActivationCallback(
            config_.device,
            [this](const void* chunkBase, size_t chunkSize) -> float {
                uint64_t t0 = getCurrentTimeNanos_();
                if (!index_ || !listActivationStats_) {
                    return 0.0f;
                }
                size_t residentBytes = 0;
                size_t residentLists = 0;
                size_t scoredLists = 0;
                double residentHeat = 0.0;
                uint64_t lockEnd = t0;
                uint64_t collectStart = t0;
                uint64_t collectEnd = t0;
                uint64_t estimateStart = t0;
                uint64_t estimateEnd = t0;
                {
                    std::unique_lock<std::mutex> lk(
                            evictionMutex_, std::defer_lock);
                    if (!lockWithScaleTimeout_(lk, t0, lockEnd)) {
                        uint64_t done = getCurrentTimeNanos_();
                        std::ostringstream fields;
                        fields << "\"chunk_base\":"
                               << reinterpret_cast<uintptr_t>(chunkBase)
                               << ",\"chunk_size_bytes\":" << chunkSize
                               << ",\"resident_lists\":0"
                               << ",\"scored_lists\":0"
                               << ",\"resident_bytes\":0"
                               << ",\"lock_timeout\":true"
                               << ",\"lock_wait_ms\":"
                               << profileNsToMs_(lockEnd - t0)
                               << ",\"collect_ms\":0"
                               << ",\"estimate_ms\":0"
                               << ",\"total_ms\":"
                               << profileNsToMs_(done - t0);
                        writeScaleProfileEvent_(
                                "ivf_index",
                                "ivf_chunk_activation_callback",
                                config_.device,
                                fields.str());
                        return std::numeric_limits<float>::quiet_NaN();
                    }
                    const void* hi =
                            static_cast<const char*>(chunkBase) + chunkSize;
                    // std::map::lower_bound gives O(log N) range start
                    collectStart = getCurrentTimeNanos_();
                    auto begin = gpuPtrToListId_.lower_bound(chunkBase);
                    auto end = gpuPtrToListId_.lower_bound(hi);
                    std::unordered_set<idx_t> resident;
                    for (auto it = begin; it != end; ++it) {
                        resident.insert(it->second);
                    }
                    collectEnd = getCurrentTimeNanos_();
                    residentLists = resident.size();
                    estimateStart = getCurrentTimeNanos_();
                    for (auto listId : resident) {
                        if (listId < 0 || listId >= this->nlist ||
                            pinnedListIds_.count(listId)) {
                            continue;
                        }
                        residentBytes += estimateListAlloc_(listId).totalBytes;
                        if (listActivationStats_) {
                            const auto& counters =
                                    listActivationStats_[static_cast<size_t>(listId)];
                            uint64_t probes = counters.probeCount.load(
                                    std::memory_order_relaxed);
                            residentHeat += std::log1p(
                                    static_cast<double>(probes));
                        }
                        scoredLists++;
                    }
                    estimateEnd = getCurrentTimeNanos_();
                }
                uint64_t done = getCurrentTimeNanos_();
                std::ostringstream fields;
                fields << "\"chunk_base\":"
                       << reinterpret_cast<uintptr_t>(chunkBase)
                       << ",\"chunk_size_bytes\":" << chunkSize
                       << ",\"resident_lists\":" << residentLists
                       << ",\"scored_lists\":" << scoredLists
                       << ",\"resident_bytes\":" << residentBytes
                       << ",\"resident_heat\":" << residentHeat
                       << ",\"score_mode\":\"probe_count_heat\""
                       << ",\"lock_wait_ms\":"
                       << profileNsToMs_(lockEnd - t0)
                       << ",\"collect_ms\":"
                       << profileNsToMs_(collectEnd - collectStart)
                       << ",\"estimate_ms\":"
                       << profileNsToMs_(estimateEnd - estimateStart)
                       << ",\"total_ms\":"
                       << profileNsToMs_(done - t0);
                writeScaleProfileEvent_(
                        "ivf_index",
                        "ivf_chunk_activation_callback",
                        config_.device,
                        fields.str());
                return static_cast<float>(residentHeat);
            });

    // NOTE: chunk eviction evicts all GPU-resident IVF lists
    // with any tracked allocation pointer in the selected chunk range(s).
    // Batch mode is the primary shrink path: one lock acquisition covers all
    // planned chunks, while the single-chunk callback remains a compatibility
    // fallback and reuses the same implementation.
    auto evictChunkBatch =
            [this](
                    const std::vector<ChunkInfo>& chunks,
                    const char* eventName) -> size_t {
                uint64_t t0 = getCurrentTimeNanos_();
                if (!index_ || chunks.empty()) {
                    return 0;
                }
                uint64_t lockEnd = t0;
                uint64_t collectStart = t0;
                uint64_t collectEnd = t0;
                uint64_t evictStart = t0;
                uint64_t done = t0;
                size_t freed = 0;
                size_t nLists = 0;
                size_t ptrEntries = 0;
                size_t duplicatePtrEntries = 0;
                size_t chunkBytes = 0;
                {
                    std::unique_lock<std::mutex> lk(
                            evictionMutex_, std::defer_lock);
                    if (!lockWithScaleTimeout_(lk, t0, lockEnd)) {
                        uint64_t doneTimeout = getCurrentTimeNanos_();
                        std::ostringstream fields;
                        fields << "\"chunks\":" << chunks.size()
                               << ",\"n_lists\":0"
                               << ",\"unique_lists\":0"
                               << ",\"ptr_entries\":0"
                               << ",\"duplicate_ptr_entries\":0"
                               << ",\"freed_bytes\":0"
                               << ",\"lock_timeout\":true"
                               << ",\"lock_wait_ms\":"
                               << profileNsToMs_(lockEnd - t0)
                               << ",\"collect_ms\":0"
                               << ",\"evict_ms\":0"
                               << ",\"total_ms\":"
                               << profileNsToMs_(doneTimeout - t0);
                        writeScaleProfileEvent_(
                                "ivf_index",
                                eventName,
                                config_.device,
                                fields.str());
                        return 0;
                    }
                    DeviceScope scope(config_.device);
                    struct ChunkRange {
                        uintptr_t base = 0;
                        uintptr_t hi = 0;
                    };
                    std::vector<ChunkRange> ranges;
                    ranges.reserve(chunks.size());
                    for (const auto& chunk : chunks) {
                        if (chunk.totalBytes == 0) {
                            continue;
                        }
                        ranges.push_back(
                                {chunk.baseAddr,
                                 chunk.baseAddr + chunk.totalBytes});
                        chunkBytes += chunk.totalBytes;
                    }
                    std::sort(
                            ranges.begin(),
                            ranges.end(),
                            [](const ChunkRange& a, const ChunkRange& b) {
                                return a.base < b.base;
                            });
                    // Collect unique list IDs first; data and indices pointers
                    // may both fall in selected chunks, but list eviction is
                    // whole-list. Ranges are sorted so one ordered sweep over
                    // gpuPtrToListId_ is enough for the whole batch.
                    std::vector<idx_t> toEvict;
                    std::unordered_set<idx_t> unique;
                    collectStart = getCurrentTimeNanos_();
                    if (!ranges.empty()) {
                        size_t rangeIdx = 0;
                        auto it = gpuPtrToListId_.lower_bound(
                                reinterpret_cast<const void*>(
                                        ranges.front().base));
                        while (it != gpuPtrToListId_.end() &&
                               rangeIdx < ranges.size()) {
                            uintptr_t ptr =
                                    reinterpret_cast<uintptr_t>(it->first);
                            while (rangeIdx < ranges.size() &&
                                   ptr >= ranges[rangeIdx].hi) {
                                ++rangeIdx;
                            }
                            if (rangeIdx >= ranges.size()) {
                                break;
                            }
                            if (ptr < ranges[rangeIdx].base) {
                                it = gpuPtrToListId_.lower_bound(
                                        reinterpret_cast<const void*>(
                                                ranges[rangeIdx].base));
                                continue;
                            }
                            ++ptrEntries;
                            if (unique.insert(it->second).second) {
                                toEvict.push_back(it->second);
                            } else {
                                ++duplicatePtrEntries;
                            }
                            ++it;
                        }
                    }
                    collectEnd = getCurrentTimeNanos_();
                    nLists = toEvict.size();
                    evictStart = getCurrentTimeNanos_();
                    for (auto lid : toEvict) {
                        freed += evictCentroidToCpuUnlocked_(lid);
                    }
                    done = getCurrentTimeNanos_();
                }
                std::ostringstream fields;
                fields << "\"chunks\":" << chunks.size()
                       << ",\"chunk_bytes\":" << chunkBytes
                       << ",\"n_lists\":" << nLists
                       << ",\"unique_lists\":" << nLists
                       << ",\"ptr_entries\":" << ptrEntries
                       << ",\"duplicate_ptr_entries\":" << duplicatePtrEntries
                       << ",\"freed_bytes\":" << freed
                       << ",\"lock_wait_ms\":"
                       << profileNsToMs_(lockEnd - t0)
                       << ",\"collect_ms\":"
                       << profileNsToMs_(collectEnd - collectStart)
                       << ",\"evict_ms\":"
                       << profileNsToMs_(done - evictStart)
                       << ",\"total_ms\":"
                       << profileNsToMs_(done - t0);
                if (chunks.size() == 1) {
                    fields << ",\"chunk_base\":" << chunks.front().baseAddr
                           << ",\"chunk_size_bytes\":"
                           << chunks.front().totalBytes;
                }
                writeScaleProfileEvent_(
                        "ivf_index",
                        eventName,
                        config_.device,
                        fields.str());
                return freed;
            };
    resources->registerChunkEvictionBatchCallback(
            config_.device,
            [evictChunkBatch](
                    const std::vector<ChunkInfo>& chunks) -> size_t {
                return evictChunkBatch(
                        chunks, "ivf_chunk_evict_batch_callback");
            });
    resources->registerChunkEvictionCallback(
            config_.device,
            [evictChunkBatch](
                    const void* chunkBase, size_t chunkSize) -> size_t {
                ChunkInfo info;
                info.chunkId = -1;
                info.baseAddr = reinterpret_cast<uintptr_t>(chunkBase);
                info.totalBytes = chunkSize;
                std::vector<ChunkInfo> chunks;
                chunks.push_back(info);
                return evictChunkBatch(chunks, "ivf_chunk_evict_callback");
            });
}

void GpuIndexIVFFlat::reconstruct_n(idx_t i0, idx_t ni, float* out) const {
    FAISS_ASSERT(index_);

    if (ni == 0) {
        // nothing to do
        return;
    }

    FAISS_THROW_IF_NOT_FMT(
            i0 < this->ntotal,
            "start index (%zu) out of bounds (ntotal %zu)",
            i0,
            this->ntotal);
    FAISS_THROW_IF_NOT_FMT(
            i0 + ni - 1 < this->ntotal,
            "max index requested (%zu) out of bounds (ntotal %zu)",
            i0 + ni - 1,
            this->ntotal);

    index_->reconstruct_n(i0, ni, out);
}

void GpuIndexIVFFlat::startResizeWorker_() {
    std::lock_guard<std::mutex> lk(resizeWorkerMutex_);
    if (resizeWorkerStarted_) {
        return;
    }
    resizeWorkerStop_ = false;
    resizeWorkerStarted_ = true;
    resizeWorkerThread_ =
            std::thread(&GpuIndexIVFFlat::resizeWorkerLoop_, this);
}

void GpuIndexIVFFlat::stopResizeWorker_() {
    {
        std::lock_guard<std::mutex> lk(resizeWorkerMutex_);
        if (!resizeWorkerStarted_) {
            return;
        }
        resizeWorkerStop_ = true;
    }
    resizeWorkerCv_.notify_all();
    if (resizeWorkerThread_.joinable()) {
        resizeWorkerThread_.join();
    }
    std::lock_guard<std::mutex> lk(resizeWorkerMutex_);
    resizeWorkerStarted_ = false;
    resizeWorkerStop_ = false;
}

void GpuIndexIVFFlat::notifyResizeWorker_() {
    resizeWorkerCv_.notify_one();
}

bool GpuIndexIVFFlat::beginBudgetEffect(
        uint64_t generation,
        size_t targetBytes) {
    std::lock_guard<std::mutex> stateLock(budgetEffectStateMutex_);
    if (generation == 0 ||
        pendingShrinkBytes_.load(std::memory_order_acquire) != 0 ||
        pendingFetchBytes_.load(std::memory_order_acquire) != 0 ||
        budgetEffectWorkerInFlight_.load(std::memory_order_acquire) != 0) {
        return false;
    }

    budgetEffectStateSequence_.fetch_add(1, std::memory_order_acq_rel);
    budgetEffectCompletedGeneration_.store(0, std::memory_order_release);
    budgetEffectTargetBytes_.store(
            static_cast<uint64_t>(targetBytes), std::memory_order_release);
    budgetEffectGeneration_.store(generation, std::memory_order_release);
    budgetEffectArmed_.store(true, std::memory_order_release);
    budgetEffectStateSequence_.fetch_add(1, std::memory_order_release);
    return true;
}

bool GpuIndexIVFFlat::completeBudgetEffect(uint64_t generation) {
    std::lock_guard<std::mutex> stateLock(budgetEffectStateMutex_);
    if (generation == 0 ||
        !budgetEffectArmed_.load(std::memory_order_acquire) ||
        budgetEffectGeneration_.load(std::memory_order_acquire) != generation ||
        pendingShrinkBytes_.load(std::memory_order_acquire) != 0 ||
        pendingFetchBytes_.load(std::memory_order_acquire) != 0 ||
        budgetEffectWorkerInFlight_.load(std::memory_order_acquire) != 0) {
        return false;
    }

    budgetEffectStateSequence_.fetch_add(1, std::memory_order_acq_rel);
    budgetEffectCompletedGeneration_.store(
            generation, std::memory_order_release);
    budgetEffectStateSequence_.fetch_add(1, std::memory_order_release);
    return true;
}

void GpuIndexIVFFlat::cancelBudgetEffect(uint64_t generation) {
    std::lock_guard<std::mutex> stateLock(budgetEffectStateMutex_);
    if (generation == 0 ||
        budgetEffectGeneration_.load(std::memory_order_acquire) != generation) {
        return;
    }
    budgetEffectStateSequence_.fetch_add(1, std::memory_order_acq_rel);
    budgetEffectCompletedGeneration_.store(0, std::memory_order_release);
    budgetEffectArmed_.store(false, std::memory_order_release);
    budgetEffectStateSequence_.fetch_add(1, std::memory_order_release);
}

GpuIndexIVFFlat::BudgetEffectState
GpuIndexIVFFlat::getBudgetEffectState() const {
    BudgetEffectState state;
    while (true) {
        uint64_t before =
                budgetEffectStateSequence_.load(std::memory_order_acquire);
        if ((before & 1U) != 0) {
            std::this_thread::yield();
            continue;
        }
        state.generation =
                budgetEffectGeneration_.load(std::memory_order_acquire);
        state.targetBytes =
                budgetEffectTargetBytes_.load(std::memory_order_acquire);
        state.pendingShrinkBytes =
                pendingShrinkBytes_.load(std::memory_order_acquire);
        state.pendingFetchBytes =
                pendingFetchBytes_.load(std::memory_order_acquire);
        state.workerInFlight =
                budgetEffectWorkerInFlight_.load(std::memory_order_acquire);
        state.completedGeneration =
                budgetEffectCompletedGeneration_.load(std::memory_order_acquire);
        state.armed = budgetEffectArmed_.load(std::memory_order_acquire);
        uint64_t after =
                budgetEffectStateSequence_.load(std::memory_order_acquire);
        if (before == after && (after & 1U) == 0) {
            return state;
        }
    }
}

void GpuIndexIVFFlat::enqueueDeferredShrink_(size_t bytesNeeded) {
    if (bytesNeeded == 0) {
        return;
    }
    std::lock_guard<std::mutex> stateLock(budgetEffectStateMutex_);
    budgetEffectStateSequence_.fetch_add(1, std::memory_order_acq_rel);
    if (budgetEffectArmed_.load(std::memory_order_acquire)) {
        budgetEffectCompletedGeneration_.store(0, std::memory_order_release);
    }
    pendingFetchBytes_.store(0, std::memory_order_release);
    atomicMax_(pendingShrinkBytes_, bytesNeeded);
    budgetEffectStateSequence_.fetch_add(1, std::memory_order_release);
    notifyResizeWorker_();
}

bool GpuIndexIVFFlat::enqueueDeferredFetch_(size_t bytesAvailable) {
    if (bytesAvailable == 0 || !resizeWorkerFetchEnabled_() ||
        pendingShrinkBytes_.load(std::memory_order_acquire) > 0) {
        return false;
    }
    std::lock_guard<std::mutex> stateLock(budgetEffectStateMutex_);
    const bool commandEffectInProgress =
            budgetEffectArmed_.load(std::memory_order_acquire) &&
            budgetEffectCompletedGeneration_.load(
                    std::memory_order_acquire) == 0;
    if (pendingShrinkBytes_.load(std::memory_order_acquire) > 0 ||
        commandEffectInProgress) {
        // A socket budget command seals its effect with one exact LFU
        // rebalance. Opportunistic density fetch here would transfer the same
        // expansion bytes once, only to evict/refetch part of them immediately.
        // A completed generation remains armed for proof snapshots, so only
        // the completedGeneration==0 interval suppresses background fetch.
        return false;
    }
    budgetEffectStateSequence_.fetch_add(1, std::memory_order_acq_rel);
    pendingFetchBytes_.fetch_add(bytesAvailable, std::memory_order_acq_rel);
    budgetEffectStateSequence_.fetch_add(1, std::memory_order_release);
    notifyResizeWorker_();
    return true;
}

void GpuIndexIVFFlat::resizeWorkerLoop_() {
    while (true) {
        {
            std::unique_lock<std::mutex> lk(resizeWorkerMutex_);
            resizeWorkerCv_.wait(lk, [this] {
                return resizeWorkerStop_ ||
                        pendingShrinkBytes_.load(
                                std::memory_order_acquire) > 0 ||
                        pendingFetchBytes_.load(
                                std::memory_order_acquire) > 0;
            });
            if (resizeWorkerStop_) {
                return;
            }
        }

        size_t shrink = pendingShrinkBytes_.load(std::memory_order_acquire);
        size_t fetch = pendingFetchBytes_.load(std::memory_order_acquire);
        std::ostringstream wakeFields;
        wakeFields << "\"pending_shrink_bytes\":" << shrink
                   << ",\"pending_fetch_bytes\":" << fetch;
        writeScaleProfileEvent_(
                "ivf_index",
                "ivf_resize_worker_wakeup",
                config_.device,
                wakeFields.str());

        {
            std::lock_guard<std::mutex> stateLock(budgetEffectStateMutex_);
            budgetEffectStateSequence_.fetch_add(
                    1, std::memory_order_acq_rel);
            budgetEffectWorkerInFlight_.store(1, std::memory_order_release);
            if (budgetEffectArmed_.load(std::memory_order_acquire)) {
                budgetEffectCompletedGeneration_.store(
                        0, std::memory_order_release);
            }
            budgetEffectStateSequence_.fetch_add(
                    1, std::memory_order_release);
        }
        drainDeferredResizeWork_();
        {
            std::lock_guard<std::mutex> stateLock(budgetEffectStateMutex_);
            budgetEffectStateSequence_.fetch_add(
                    1, std::memory_order_acq_rel);
            budgetEffectWorkerInFlight_.store(0, std::memory_order_release);
            budgetEffectStateSequence_.fetch_add(
                    1, std::memory_order_release);
        }

        if (pendingShrinkBytes_.load(std::memory_order_acquire) > 0 ||
            pendingFetchBytes_.load(std::memory_order_acquire) > 0) {
            notifyResizeWorker_();
        }
    }
}

void GpuIndexIVFFlat::drainDeferredResizeWork_() {
    size_t pendingShrink =
            pendingShrinkBytes_.exchange(0, std::memory_order_acq_rel);
    size_t pendingFetch = 0;
    const uint64_t totalStart = getCurrentTimeNanos_();
    try {
        if (pendingShrink > 0) {
            pendingFetchBytes_.store(0, std::memory_order_release);
            const uint64_t lockStart = getCurrentTimeNanos_();
            std::unique_lock<std::mutex> lk(evictionMutex_);
            const uint64_t lockEnd = getCurrentTimeNanos_();
            DeviceScope scope(config_.device);
            ForceTempOverflowModeGuard_ tempOverflowGuard;
            const uint64_t workStart = getCurrentTimeNanos_();
            size_t freed = evictForBytes_(pendingShrink);
            const uint64_t done = getCurrentTimeNanos_();
            std::ostringstream fields;
            fields << "\"op\":\"shrink\""
                   << ",\"requested_bytes\":" << pendingShrink
                   << ",\"freed_bytes\":" << freed
                   << ",\"lock_wait_ms\":"
                   << profileNsToMs_(lockEnd - lockStart)
                   << ",\"work_ms\":"
                   << profileNsToMs_(done - workStart)
                   << ",\"total_ms\":"
                   << profileNsToMs_(done - totalStart)
                   << ",\"requeued\":false";
            writeScaleProfileEvent_(
                    "ivf_index",
                    "ivf_resize_worker_drain",
                    config_.device,
                    fields.str());
            return;
        }

        pendingFetch =
                pendingFetchBytes_.exchange(0, std::memory_order_acq_rel);
        if (pendingFetch == 0) {
            return;
        }
        if (pendingShrinkBytes_.load(std::memory_order_acquire) > 0) {
            const uint64_t done = getCurrentTimeNanos_();
            std::ostringstream fields;
            fields << "\"op\":\"fetch\""
                   << ",\"available_bytes\":" << pendingFetch
                   << ",\"loaded_bytes\":0"
                   << ",\"dropped_for_shrink\":true"
                   << ",\"lock_wait_ms\":0"
                   << ",\"work_ms\":0"
                   << ",\"total_ms\":"
                   << profileNsToMs_(done - totalStart)
                   << ",\"requeued\":false";
            writeScaleProfileEvent_(
                    "ivf_index",
                    "ivf_resize_worker_drain",
                    config_.device,
                    fields.str());
            return;
        }

        const size_t fetchNow =
                std::min(pendingFetch, kResizeWorkerFetchBatchBytes_);
        const size_t remainingFetch = pendingFetch - fetchNow;
        const uint64_t lockStart = getCurrentTimeNanos_();
        std::unique_lock<std::mutex> lk(evictionMutex_, std::try_to_lock);
        const uint64_t lockEnd = getCurrentTimeNanos_();
        if (!lk.owns_lock()) {
            if (pendingShrinkBytes_.load(std::memory_order_acquire) == 0) {
                pendingFetchBytes_.fetch_add(
                        pendingFetch, std::memory_order_acq_rel);
                notifyResizeWorker_();
            }
            const uint64_t done = getCurrentTimeNanos_();
            std::ostringstream fields;
            fields << "\"op\":\"fetch\""
                   << ",\"available_bytes\":" << pendingFetch
                   << ",\"loaded_bytes\":0"
                   << ",\"lock_wait_ms\":"
                   << profileNsToMs_(lockEnd - lockStart)
                   << ",\"work_ms\":0"
                   << ",\"total_ms\":"
                   << profileNsToMs_(done - totalStart)
                   << ",\"requeued\":true";
            writeScaleProfileEvent_(
                    "ivf_index",
                    "ivf_resize_worker_drain",
                    config_.device,
                    fields.str());
            auto backoffMs = resizeWorkerFetchBackoffMs_();
            if (backoffMs > 0) {
                std::this_thread::sleep_for(
                        std::chrono::milliseconds(backoffMs));
            }
            return;
        }

        DeviceScope scope(config_.device);
        ForceTempOverflowModeGuard_ tempOverflowGuard;
        struct FreshAllocationGuard {
            int previous = StandardGpuResources::poolAllocationDomain();
            FreshAllocationGuard() {
                StandardGpuResources::setPoolAllocationDomain(2);
            }
            ~FreshAllocationGuard() {
                StandardGpuResources::setPoolAllocationDomain(previous);
            }
        } freshAllocationGuard;
        const uint64_t workStart = getCurrentTimeNanos_();
        size_t loaded = fetchForBytes_(fetchNow);
        const uint64_t done = getCurrentTimeNanos_();
        bool requeued = false;
        if (remainingFetch > 0 &&
            pendingShrinkBytes_.load(std::memory_order_acquire) == 0) {
            pendingFetchBytes_.fetch_add(
                    remainingFetch, std::memory_order_acq_rel);
            requeued = true;
            notifyResizeWorker_();
        }
        std::ostringstream fields;
        fields << "\"op\":\"fetch\""
               << ",\"available_bytes\":" << pendingFetch
               << ",\"requested_bytes\":" << fetchNow
               << ",\"loaded_bytes\":" << loaded
               << ",\"remaining_bytes\":" << remainingFetch
               << ",\"lock_wait_ms\":"
               << profileNsToMs_(lockEnd - lockStart)
               << ",\"work_ms\":"
               << profileNsToMs_(done - workStart)
               << ",\"total_ms\":"
               << profileNsToMs_(done - totalStart)
               << ",\"requeued\":" << (requeued ? "true" : "false");
        writeScaleProfileEvent_(
                "ivf_index",
                "ivf_resize_worker_drain",
                config_.device,
                fields.str());
    } catch (const std::exception& e) {
        bool requeued = false;
        const char* op = pendingShrink > 0 ? "shrink" : "fetch";
        if (pendingShrink > 0) {
            atomicMax_(pendingShrinkBytes_, pendingShrink);
            requeued = true;
        } else if (pendingFetch > 0 &&
                   pendingShrinkBytes_.load(std::memory_order_acquire) == 0) {
            pendingFetchBytes_.fetch_add(
                    pendingFetch, std::memory_order_acq_rel);
            requeued = true;
        }
        const uint64_t done = getCurrentTimeNanos_();
        std::ostringstream fields;
        fields << "\"op\":\"" << op << "\""
               << ",\"requested_bytes\":"
               << (pendingShrink > 0 ? pendingShrink : pendingFetch)
               << ",\"error\":\"std_exception\""
               << ",\"total_ms\":" << profileNsToMs_(done - totalStart)
               << ",\"requeued\":" << (requeued ? "true" : "false");
        writeScaleProfileEvent_(
                "ivf_index",
                "ivf_resize_worker_error",
                config_.device,
                fields.str());
        if (requeued) {
            notifyResizeWorker_();
        }
        fprintf(stderr,
                "[FAISS resizeWorker] deferred resize failed: %s\n",
                e.what());
    } catch (...) {
        bool requeued = false;
        const char* op = pendingShrink > 0 ? "shrink" : "fetch";
        if (pendingShrink > 0) {
            atomicMax_(pendingShrinkBytes_, pendingShrink);
            requeued = true;
        } else if (pendingFetch > 0 &&
                   pendingShrinkBytes_.load(std::memory_order_acquire) == 0) {
            pendingFetchBytes_.fetch_add(
                    pendingFetch, std::memory_order_acq_rel);
            requeued = true;
        }
        const uint64_t done = getCurrentTimeNanos_();
        std::ostringstream fields;
        fields << "\"op\":\"" << op << "\""
               << ",\"requested_bytes\":"
               << (pendingShrink > 0 ? pendingShrink : pendingFetch)
               << ",\"error\":\"unknown_exception\""
               << ",\"total_ms\":" << profileNsToMs_(done - totalStart)
               << ",\"requeued\":" << (requeued ? "true" : "false");
        writeScaleProfileEvent_(
                "ivf_index",
                "ivf_resize_worker_error",
                config_.device,
                fields.str());
        if (requeued) {
            notifyResizeWorker_();
        }
        fprintf(stderr,
                "[FAISS resizeWorker] deferred resize failed: "
                "unknown exception\n");
    }
}

// NOTE: Policy-based eviction for pool shrink callbacks.
// Strategy selects which GPU-resident IVF lists to evict first:
//   Random: shuffle (original MVP behavior)
//   LRU: least-recently-probed first (by lastProbeTs ascending)
//   LFU: least-frequently-probed first (by probeCount ascending)
size_t GpuIndexIVFFlat::evictForBytes_(size_t bytesNeeded) {
    uint64_t totalStart = getCurrentTimeNanos_();
    if (!index_ || bytesNeeded == 0) {
        return 0;
    }

    // Collect GPU-resident lists (exclude those already in CPU cache)
    uint64_t collectStart = getCurrentTimeNanos_();
    std::vector<idx_t> gpuLists;
    gpuLists.reserve(static_cast<size_t>(nlist));
    for (idx_t i = 0; i < nlist; ++i) {
        if (cpuListCache_.find(i) == cpuListCache_.end() &&
            index_->isListOnGpu(i)) {
            gpuLists.push_back(i);
        }
    }
    uint64_t collectEnd = getCurrentTimeNanos_();

    if (gpuLists.empty()) {
        std::ostringstream fields;
        fields << "\"requested_bytes\":" << bytesNeeded
               << ",\"freed_bytes\":0"
               << ",\"candidate_lists\":0"
               << ",\"evicted_lists\":0"
               << ",\"collect_ms\":"
               << profileNsToMs_(collectEnd - collectStart)
               << ",\"total_ms\":"
               << profileNsToMs_(getCurrentTimeNanos_() - totalStart);
        writeScaleProfileEvent_(
                "ivf_index", "ivf_evict_for_bytes", config_.device, fields.str());
        return 0;
    }

    auto* rawStats = listActivationStats_ ? listActivationStats_.get() : nullptr;

    uint64_t sortStart = getCurrentTimeNanos_();
    if (poolEvictionStrategy_ == PoolEvictionStrategy::Random || !rawStats) {
        std::mt19937 rng(std::random_device{}());
        std::shuffle(gpuLists.begin(), gpuLists.end(), rng);
    } else if (poolEvictionStrategy_ == PoolEvictionStrategy::LRU) {
        // Coldest first: ascending by lastProbeTs
        std::sort(gpuLists.begin(), gpuLists.end(),
            [rawStats](idx_t a, idx_t b) {
                return rawStats[static_cast<size_t>(a)].lastProbeTs.load(
                               std::memory_order_relaxed) <
                       rawStats[static_cast<size_t>(b)].lastProbeTs.load(
                               std::memory_order_relaxed);
            });
    } else { // LFU
        // Least-frequently-used first: ascending by probeCount
        std::sort(gpuLists.begin(), gpuLists.end(),
            [rawStats](idx_t a, idx_t b) {
                return rawStats[static_cast<size_t>(a)].probeCount.load(
                               std::memory_order_relaxed) <
                       rawStats[static_cast<size_t>(b)].probeCount.load(
                               std::memory_order_relaxed);
            });
    }
    uint64_t sortEnd = getCurrentTimeNanos_();

    size_t freed = 0;
    size_t evictedLists = 0;
    uint64_t evictStart = getCurrentTimeNanos_();
    for (auto listId : gpuLists) {
        if (freed >= bytesNeeded) {
            break;
        }
        size_t before = freed;
        freed += evictCentroidToCpuUnlocked_(listId);
        if (freed > before) {
            evictedLists++;
        }
    }
    uint64_t done = getCurrentTimeNanos_();
    std::ostringstream fields;
    fields << "\"requested_bytes\":" << bytesNeeded
           << ",\"freed_bytes\":" << freed
           << ",\"candidate_lists\":" << gpuLists.size()
           << ",\"evicted_lists\":" << evictedLists
           << ",\"collect_ms\":" << profileNsToMs_(collectEnd - collectStart)
           << ",\"sort_ms\":" << profileNsToMs_(sortEnd - sortStart)
           << ",\"evict_ms\":" << profileNsToMs_(done - evictStart)
           << ",\"total_ms\":" << profileNsToMs_(done - totalStart);
    writeScaleProfileEvent_(
            "ivf_index", "ivf_evict_for_bytes", config_.device, fields.str());
    return freed;
}

// NOTE: Policy-based fetch for pool expand callbacks.
// Loads evicted lists back to GPU, prioritizing hottest lists first:
//   Random: shuffle (original MVP behavior)
//   LRU: most-recently-probed first (by lastProbeTs descending)
//   LFU: most-frequently-probed first (by probeCount descending)
size_t GpuIndexIVFFlat::fetchForBytes_(size_t bytesAvailable) {
    uint64_t totalStart = getCurrentTimeNanos_();
    if (!index_ || cpuListCache_.empty() || bytesAvailable == 0) {
        return 0;
    }

    struct FetchCandidate {
        idx_t listId;
        ListAllocEstimate_ alloc;
        uint64_t probeCount = 0;
        uint64_t lastProbeTs = 0;
        double heat = 0.0;
        double density = 0.0;
    };

    auto* rawStats = listActivationStats_ ? listActivationStats_.get() : nullptr;
    auto fillStats = [this, rawStats](FetchCandidate& cand) {
        if (rawStats && cand.listId >= 0 && cand.listId < this->nlist) {
            const auto& c = rawStats[static_cast<size_t>(cand.listId)];
            cand.probeCount = c.probeCount.load(std::memory_order_relaxed);
            cand.lastProbeTs = c.lastProbeTs.load(std::memory_order_relaxed);
        }
        cand.heat = std::log1p(static_cast<double>(cand.probeCount));
        constexpr double kDensityByteFloor = 1024.0 * 1024.0;
        double denom = std::max(
                static_cast<double>(cand.alloc.totalBytes),
                kDensityByteFloor);
        cand.density = cand.heat / denom;
    };

    uint64_t candidateStart = getCurrentTimeNanos_();
    std::vector<FetchCandidate> candidates;
    candidates.reserve(cpuListCache_.size());
    for (const auto& kv : cpuListCache_) {
        auto alloc = estimateListAlloc_(kv.first);
        if (alloc.valid) {
            FetchCandidate cand;
            cand.listId = kv.first;
            cand.alloc = alloc;
            fillStats(cand);
            candidates.push_back(cand);
        }
    }
    uint64_t candidateEnd = getCurrentTimeNanos_();
    if (candidates.empty()) {
        std::ostringstream fields;
        fields << "\"available_bytes\":" << bytesAvailable
               << ",\"loaded_bytes\":0"
               << ",\"candidate_lists\":0"
               << ",\"candidate_ms\":"
               << profileNsToMs_(candidateEnd - candidateStart)
               << ",\"total_ms\":"
               << profileNsToMs_(getCurrentTimeNanos_() - totalStart);
        writeScaleProfileEvent_(
                "ivf_index", "ivf_fetch_for_bytes", config_.device, fields.str());
        return 0;
    }

    uint64_t sortStart = getCurrentTimeNanos_();
    // Warm reload first chooses high-value lists, then applies BFD placement to
    // that selected set. This keeps BFD's fragmentation behavior without letting
    // very large cold lists consume the expand slack.
    std::stable_sort(
            candidates.begin(),
            candidates.end(),
            [](const FetchCandidate& a, const FetchCandidate& b) {
                if (a.density != b.density) {
                    return a.density > b.density;
                }
                if (a.lastProbeTs != b.lastProbeTs) {
                    return a.lastProbeTs > b.lastProbeTs;
                }
                if (a.heat != b.heat) {
                    return a.heat > b.heat;
                }
                if (a.alloc.totalBytes != b.alloc.totalBytes) {
                    return a.alloc.totalBytes > b.alloc.totalBytes;
                }
                return a.listId < b.listId;
            });
    uint64_t sortEnd = getCurrentTimeNanos_();

    uint64_t planStart = getCurrentTimeNanos_();
    struct ChunkModel {
        ChunkInfo info;
        size_t directFreeBytes = 0;
        std::vector<idx_t> residentLists;
        size_t residentBytes = 0;
        bool reservedForDirect = false;
        bool selectedForCompact = false;
    };

    auto chunkInfos = resources_->getChunkInfo(config_.device);
    const bool hasFreshExtent = std::any_of(
            chunkInfos.begin(), chunkInfos.end(), [](const ChunkInfo& chunk) {
                return chunk.freshExtent;
            });
    if (hasFreshExtent) {
        chunkInfos.erase(
                std::remove_if(
                        chunkInfos.begin(),
                        chunkInfos.end(),
                        [](const ChunkInfo& chunk) {
                            return !chunk.freshExtent;
                        }),
                chunkInfos.end());
    }
    if (chunkInfos.empty()) {
        // No pool layout is exposed. Preserve the old opportunistic behavior.
        size_t loaded = 0;
        size_t loadedLists = 0;
        bool interruptedForShrink = false;
        uint64_t loadStart = getCurrentTimeNanos_();
        for (const auto& cand : candidates) {
            if (loaded >= bytesAvailable) {
                break;
            }
            if (pendingShrinkBytes_.load(std::memory_order_acquire) > 0) {
                interruptedForShrink = true;
                break;
            }
            size_t before = loaded;
            loaded += loadCentroidToGpuUnlocked_(cand.listId);
            if (loaded > before) {
                loadedLists++;
            }
            if (pendingShrinkBytes_.load(std::memory_order_acquire) > 0) {
                interruptedForShrink = true;
                break;
            }
        }
        uint64_t done = getCurrentTimeNanos_();
        std::ostringstream fields;
        fields << "\"available_bytes\":" << bytesAvailable
               << ",\"loaded_bytes\":" << loaded
               << ",\"candidate_lists\":" << candidates.size()
               << ",\"selection_policy\":\"hot_density_then_bfd\""
               << ",\"direct_load_lists\":" << loadedLists
               << ",\"chunk_layout\":false"
               << ",\"interrupted_for_shrink\":"
               << (interruptedForShrink ? "true" : "false")
               << ",\"candidate_ms\":"
               << profileNsToMs_(candidateEnd - candidateStart)
               << ",\"sort_ms\":" << profileNsToMs_(sortEnd - sortStart)
               << ",\"load_ms\":" << profileNsToMs_(done - loadStart)
               << ",\"total_ms\":" << profileNsToMs_(done - totalStart);
        writeScaleProfileEvent_(
                "ivf_index", "ivf_fetch_for_bytes", config_.device, fields.str());
        return loaded;
    }

    std::vector<ChunkModel> chunks;
    chunks.reserve(chunkInfos.size());
    for (const auto& ci : chunkInfos) {
        ChunkModel model;
        model.info = ci;
        model.directFreeBytes = ci.maxContiguousFreeBytes;
        chunks.push_back(std::move(model));
    }

    std::vector<size_t> sortedChunkIdx(chunks.size());
    for (size_t i = 0; i < chunks.size(); ++i) {
        sortedChunkIdx[i] = i;
    }
    std::sort(sortedChunkIdx.begin(), sortedChunkIdx.end(),
            [&chunks](size_t a, size_t b) {
                return chunks[a].info.baseAddr < chunks[b].info.baseAddr;
            });

    auto findChunkForPtr = [&chunks, &sortedChunkIdx](const void* ptr) -> int {
        if (!ptr || sortedChunkIdx.empty()) {
            return -1;
        }
        uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
        auto it = std::upper_bound(
                sortedChunkIdx.begin(),
                sortedChunkIdx.end(),
                addr,
                [&chunks](uintptr_t value, size_t idx) {
                    return value < chunks[idx].info.baseAddr;
                });
        if (it == sortedChunkIdx.begin()) {
            return -1;
        }
        --it;
        size_t idx = *it;
        const auto& ci = chunks[idx].info;
        if (addr >= ci.baseAddr && addr < ci.baseAddr + ci.totalBytes) {
            return static_cast<int>(idx);
        }
        return -1;
    };

    auto addResidentToChunk =
            [&chunks, this](int chunkIdx, idx_t listId) {
        if (chunkIdx < 0) {
            return;
        }
        auto& model = chunks[static_cast<size_t>(chunkIdx)];
        if (std::find(
                    model.residentLists.begin(),
                    model.residentLists.end(),
                    listId) != model.residentLists.end()) {
            return;
        }
        model.residentLists.push_back(listId);
        model.residentBytes += estimateListAlloc_(listId).totalBytes;
    };

    for (const auto& kv : gpuPtrToListId_) {
        idx_t listId = kv.second;
        if (listId < 0 || listId >= nlist || pinnedListIds_.count(listId)) {
            continue;
        }
        addResidentToChunk(findChunkForPtr(kv.first), listId);
        addResidentToChunk(
                findChunkForPtr(index_->getListGpuIndicesPtr(listId)),
                listId);
    }

    auto canFitInAnyCurrentChunk =
            [this, hasFreshExtent](const ListAllocEstimate_& alloc) -> bool {
        if (!alloc.valid) {
            return false;
        }
        auto currentChunks = resources_->getChunkInfo(config_.device);
        for (const auto& ci : currentChunks) {
            if (hasFreshExtent && !ci.freshExtent) {
                continue;
            }
            if (ci.maxContiguousFreeBytes >= alloc.totalBytes) {
                return true;
            }
        }
        return false;
    };

    std::vector<FetchCandidate> selectedCandidates;
    std::vector<FetchCandidate> unselectedCandidates;
    size_t selectedBytes = 0;
    double selectedMinDensity = std::numeric_limits<double>::infinity();
    double selectedMaxDensity = 0.0;
    double selectedMinHeat = std::numeric_limits<double>::infinity();
    double selectedMaxHeat = 0.0;
    size_t maxModeledFreeBytes = 0;
    for (const auto& chunk : chunks) {
        maxModeledFreeBytes = std::max(maxModeledFreeBytes, chunk.directFreeBytes);
    }
    for (const auto& cand : candidates) {
        if (cand.alloc.totalBytes > maxModeledFreeBytes ||
            selectedBytes >= bytesAvailable) {
            unselectedCandidates.push_back(cand);
            continue;
        }
        selectedCandidates.push_back(cand);
        selectedBytes += cand.alloc.totalBytes;
        selectedMinDensity = std::min(selectedMinDensity, cand.density);
        selectedMaxDensity = std::max(selectedMaxDensity, cand.density);
        selectedMinHeat = std::min(selectedMinHeat, cand.heat);
        selectedMaxHeat = std::max(selectedMaxHeat, cand.heat);
    }

    std::stable_sort(
            selectedCandidates.begin(),
            selectedCandidates.end(),
            [](const FetchCandidate& a, const FetchCandidate& b) {
                if (a.alloc.totalBytes != b.alloc.totalBytes) {
                    return a.alloc.totalBytes > b.alloc.totalBytes;
                }
                if (a.density != b.density) {
                    return a.density > b.density;
                }
                return a.listId < b.listId;
            });

    std::vector<idx_t> directLoads;
    std::vector<FetchCandidate> remaining;
    size_t plannedLoadBytes = 0;

    auto reserveBestFit = [&](const FetchCandidate& cand) -> bool {
        if (plannedLoadBytes >= bytesAvailable) {
            return false;
        }
        int bestChunk = -1;
        size_t bestFree = std::numeric_limits<size_t>::max();
        for (size_t i = 0; i < chunks.size(); ++i) {
            auto& chunk = chunks[i];
            if (chunk.directFreeBytes >= cand.alloc.totalBytes &&
                chunk.directFreeBytes < bestFree) {
                bestChunk = static_cast<int>(i);
                bestFree = chunk.directFreeBytes;
            }
        }
        if (bestChunk >= 0) {
            auto& chunk = chunks[static_cast<size_t>(bestChunk)];
            directLoads.push_back(cand.listId);
            chunk.directFreeBytes -= cand.alloc.totalBytes;
            chunk.info.freeBytes = chunk.info.freeBytes > cand.alloc.totalBytes
                    ? chunk.info.freeBytes - cand.alloc.totalBytes
                    : 0;
            chunk.reservedForDirect = true;
            plannedLoadBytes += cand.alloc.totalBytes;
            return true;
        }
        return false;
    };

    for (const auto& cand : selectedCandidates) {
        if (!reserveBestFit(cand)) {
            remaining.push_back(cand);
        }
    }
    for (const auto& cand : unselectedCandidates) {
        if (plannedLoadBytes >= bytesAvailable) {
            remaining.push_back(cand);
            continue;
        }
        if (!reserveBestFit(cand)) {
            remaining.push_back(cand);
        }
    }

    if (!resizeWorkerFetchCompactionEnabled_()) {
        uint64_t planEnd = getCurrentTimeNanos_();
        size_t loaded = 0;
        size_t directLoadedLists = 0;
        bool interruptedForShrink = false;
        uint64_t directLoadStart = getCurrentTimeNanos_();
        for (auto listId : directLoads) {
            if (pendingShrinkBytes_.load(std::memory_order_acquire) > 0) {
                interruptedForShrink = true;
                break;
            }
            if (cpuListCache_.count(listId) == 0) {
                continue;
            }
            auto alloc = estimateListAlloc_(listId);
            if (!canFitInAnyCurrentChunk(alloc)) {
                continue;
            }
            size_t before = loaded;
            loaded += loadCentroidToGpuUnlocked_(listId);
            if (loaded > before) {
                directLoadedLists++;
            }
            if (pendingShrinkBytes_.load(std::memory_order_acquire) > 0) {
                interruptedForShrink = true;
                break;
            }
        }
        uint64_t done = getCurrentTimeNanos_();
        if (!std::isfinite(selectedMinDensity)) {
            selectedMinDensity = 0.0;
        }
        if (!std::isfinite(selectedMinHeat)) {
            selectedMinHeat = 0.0;
        }

        std::ostringstream fields;
        fields << "\"available_bytes\":" << bytesAvailable
               << ",\"loaded_bytes\":" << loaded
               << ",\"candidate_lists\":" << candidates.size()
               << ",\"selected_candidate_lists\":" << selectedCandidates.size()
               << ",\"selected_candidate_bytes\":" << selectedBytes
               << ",\"planned_bytes\":" << plannedLoadBytes
               << ",\"direct_planned_lists\":" << directLoads.size()
               << ",\"direct_load_lists\":" << directLoadedLists
               << ",\"remaining_candidate_lists\":" << remaining.size()
               << ",\"chunk_layout\":true"
               << ",\"safe_warm_reload\":true"
               << ",\"compact_enabled\":false"
               << ",\"largest_bfd_planner\":true"
               << ",\"selection_policy\":\"hot_density_then_bfd\""
               << ",\"hot_tie_break\":false"
               << ",\"interrupted_for_shrink\":"
               << (interruptedForShrink ? "true" : "false")
               << ",\"density_min\":" << selectedMinDensity
               << ",\"density_max\":" << selectedMaxDensity
               << ",\"heat_min\":" << selectedMinHeat
               << ",\"heat_max\":" << selectedMaxHeat
               << ",\"candidate_ms\":"
               << profileNsToMs_(candidateEnd - candidateStart)
               << ",\"sort_ms\":" << profileNsToMs_(sortEnd - sortStart)
               << ",\"plan_ms\":" << profileNsToMs_(planEnd - planStart)
               << ",\"direct_load_ms\":"
               << profileNsToMs_(done - directLoadStart)
               << ",\"total_ms\":" << profileNsToMs_(done - totalStart);
        writeScaleProfileEvent_(
                "ivf_index", "ivf_fetch_for_bytes", config_.device, fields.str());

        return loaded;
    }

    struct CompactGroup {
        size_t chunkIdx = 0;
        std::vector<idx_t> evictLists;
        std::vector<idx_t> loadLists;
        size_t loadBytes = 0;
        size_t evictBytes = 0;
    };

    std::vector<CompactGroup> compactGroups;
    while (!remaining.empty() && plannedLoadBytes < bytesAvailable) {
        CompactGroup bestGroup;
        bool haveGroup = false;

        for (size_t ci = 0; ci < chunks.size(); ++ci) {
            auto& chunk = chunks[ci];
            if (chunk.selectedForCompact ||
                chunk.reservedForDirect ||
                chunk.residentLists.empty()) {
                continue;
            }

            size_t capacity = chunk.info.totalBytes;
            CompactGroup group;
            group.chunkIdx = ci;
            group.evictLists = chunk.residentLists;
            group.evictBytes = chunk.residentBytes;

            auto packOrder = remaining;
            std::stable_sort(
                    packOrder.begin(),
                    packOrder.end(),
                    [](const FetchCandidate& a, const FetchCandidate& b) {
                        return a.alloc.totalBytes > b.alloc.totalBytes;
                    });

            for (const auto& cand : packOrder) {
                if (cand.alloc.totalBytes <= capacity) {
                    group.loadLists.push_back(cand.listId);
                    group.loadBytes += cand.alloc.totalBytes;
                    capacity -= cand.alloc.totalBytes;
                }
            }

            if (group.loadLists.empty()) {
                continue;
            }

            if (!haveGroup ||
                group.loadBytes > bestGroup.loadBytes ||
                (group.loadBytes == bestGroup.loadBytes &&
                 group.evictBytes < bestGroup.evictBytes)) {
                bestGroup = std::move(group);
                haveGroup = true;
            }
        }

        if (!haveGroup) {
            break;
        }

        chunks[bestGroup.chunkIdx].selectedForCompact = true;
        plannedLoadBytes += bestGroup.loadBytes;
        std::unordered_set<idx_t> packed(
                bestGroup.loadLists.begin(), bestGroup.loadLists.end());
        remaining.erase(
                std::remove_if(
                        remaining.begin(),
                        remaining.end(),
                        [&packed](const FetchCandidate& cand) {
                            return packed.count(cand.listId) > 0;
                        }),
                remaining.end());
        compactGroups.push_back(std::move(bestGroup));
    }

    uint64_t planEnd = getCurrentTimeNanos_();
    size_t loaded = 0;
    size_t compactEvictedLists = 0;
    size_t compactLoadedLists = 0;
    size_t restoredLists = 0;
    bool interruptedForShrink = false;
    uint64_t compactApplyStart = getCurrentTimeNanos_();

    for (const auto& group : compactGroups) {
        if (pendingShrinkBytes_.load(std::memory_order_acquire) > 0) {
            interruptedForShrink = true;
            break;
        }
        std::unordered_set<idx_t> targetSet(
                group.loadLists.begin(), group.loadLists.end());
        std::vector<idx_t> evictedNow;
        evictedNow.reserve(group.evictLists.size());

        for (auto listId : group.evictLists) {
            if (pendingShrinkBytes_.load(std::memory_order_acquire) > 0) {
                interruptedForShrink = true;
                break;
            }
            if (pinnedListIds_.count(listId) ||
                cpuListCache_.count(listId) > 0 ||
                !index_->isListOnGpu(listId)) {
                continue;
            }
            size_t freed = evictCentroidToCpuUnlocked_(listId);
            if (freed > 0) {
                evictedNow.push_back(listId);
                compactEvictedLists++;
            }
        }
        if (interruptedForShrink) {
            break;
        }

        for (auto listId : group.loadLists) {
            if (pendingShrinkBytes_.load(std::memory_order_acquire) > 0) {
                interruptedForShrink = true;
                break;
            }
            if (cpuListCache_.count(listId) == 0) {
                continue;
            }
            auto alloc = estimateListAlloc_(listId);
            if (!canFitInAnyCurrentChunk(alloc)) {
                continue;
            }
            size_t before = loaded;
            loaded += loadCentroidToGpuUnlocked_(listId);
            if (loaded > before) {
                compactLoadedLists++;
            }
        }
        if (interruptedForShrink) {
            break;
        }

        // Best effort: restore displaced lists after the higher-priority
        // fetches. If space no longer fits cleanly, keeping them in CPU cache is
        // correct; normal miss handling can fetch or CPU-offload them later.
        for (auto listId : evictedNow) {
            if (pendingShrinkBytes_.load(std::memory_order_acquire) > 0) {
                interruptedForShrink = true;
                break;
            }
            if (targetSet.count(listId) > 0 ||
                cpuListCache_.count(listId) == 0) {
                continue;
            }
            auto alloc = estimateListAlloc_(listId);
            if (!canFitInAnyCurrentChunk(alloc)) {
                continue;
            }
            if (loadCentroidToGpuUnlocked_(listId) > 0) {
                restoredLists++;
            }
        }
        if (interruptedForShrink) {
            break;
        }
    }
    uint64_t compactApplyEnd = getCurrentTimeNanos_();

    size_t directLoadedLists = 0;
    uint64_t directLoadStart = getCurrentTimeNanos_();
    for (auto listId : directLoads) {
        if (pendingShrinkBytes_.load(std::memory_order_acquire) > 0) {
            interruptedForShrink = true;
            break;
        }
        if (cpuListCache_.count(listId) == 0) {
            continue;
        }
        auto alloc = estimateListAlloc_(listId);
        if (!canFitInAnyCurrentChunk(alloc)) {
            continue;
        }
        size_t before = loaded;
        loaded += loadCentroidToGpuUnlocked_(listId);
        if (loaded > before) {
            directLoadedLists++;
        }
        if (pendingShrinkBytes_.load(std::memory_order_acquire) > 0) {
            interruptedForShrink = true;
            break;
        }
    }
    uint64_t done = getCurrentTimeNanos_();
    if (!std::isfinite(selectedMinDensity)) {
        selectedMinDensity = 0.0;
    }
    if (!std::isfinite(selectedMinHeat)) {
        selectedMinHeat = 0.0;
    }

    std::ostringstream fields;
    fields << "\"available_bytes\":" << bytesAvailable
           << ",\"loaded_bytes\":" << loaded
           << ",\"candidate_lists\":" << candidates.size()
           << ",\"selected_candidate_lists\":" << selectedCandidates.size()
           << ",\"selected_candidate_bytes\":" << selectedBytes
           << ",\"planned_bytes\":" << plannedLoadBytes
           << ",\"direct_planned_lists\":" << directLoads.size()
           << ",\"direct_load_lists\":" << directLoadedLists
           << ",\"compact_groups\":" << compactGroups.size()
           << ",\"compact_evicted_lists\":" << compactEvictedLists
           << ",\"compact_loaded_lists\":" << compactLoadedLists
           << ",\"restored_lists\":" << restoredLists
           << ",\"chunk_layout\":true"
           << ",\"safe_warm_reload\":true"
           << ",\"compact_enabled\":true"
           << ",\"largest_bfd_planner\":true"
           << ",\"selection_policy\":\"hot_density_then_bfd\""
           << ",\"interrupted_for_shrink\":"
           << (interruptedForShrink ? "true" : "false")
           << ",\"density_min\":" << selectedMinDensity
           << ",\"density_max\":" << selectedMaxDensity
           << ",\"heat_min\":" << selectedMinHeat
           << ",\"heat_max\":" << selectedMaxHeat
           << ",\"candidate_ms\":"
           << profileNsToMs_(candidateEnd - candidateStart)
           << ",\"sort_ms\":" << profileNsToMs_(sortEnd - sortStart)
           << ",\"plan_ms\":" << profileNsToMs_(planEnd - planStart)
           << ",\"compact_apply_ms\":"
           << profileNsToMs_(compactApplyEnd - compactApplyStart)
           << ",\"direct_load_ms\":"
           << profileNsToMs_(done - directLoadStart)
           << ",\"total_ms\":" << profileNsToMs_(done - totalStart);
    writeScaleProfileEvent_(
            "ivf_index", "ivf_fetch_for_bytes", config_.device, fields.str());

    return loaded;
}

// NOTE: Rebalance IVF lists between GPU and CPU based on access statistics
// and current memory pool constraints.
GpuIndexIVFFlat::RebalanceStats GpuIndexIVFFlat::rebalance() {
    return rebalance(RebalanceOptions{});
}

GpuIndexIVFFlat::RebalanceStats GpuIndexIVFFlat::rebalance(
        const RebalanceOptions& opts) {
    DeviceScope scope(config_.device);
    std::lock_guard<std::mutex> lk(evictionMutex_);
    FAISS_THROW_IF_NOT_MSG(index_, "rebalance: IVF index not initialized");
    FAISS_THROW_IF_NOT_MSG(
            opts.targetGpuFillFraction > 0.0f &&
                    opts.targetGpuFillFraction <= 1.0f,
            "rebalance: targetGpuFillFraction must be in (0.0, 1.0]");
    FAISS_THROW_IF_NOT_MSG(
            opts.allocationDomain >= 0 && opts.allocationDomain <= 2,
            "rebalance: allocationDomain must be 0, 1, or 2");

    RebalanceStats result;

    // A coordinated shrink first declares the exact physical prefix that must
    // survive. This metadata-only step lets promotion move only selected hot
    // lists whose allocations touch the suffix that cudaFree will release.
    if (opts.prepareBackingExtentBytes > 0) {
        FAISS_THROW_IF_NOT_FMT(
                resources_->preparePoolBackingExtent(
                        config_.device, opts.prepareBackingExtentBytes),
                "rebalance: pool chunks cannot represent an exact %zu-byte "
                "backing extent",
                opts.prepareBackingExtentBytes);
    }

    // Step 1: Determine GPU budget from pool stats or override.
    size_t poolTotal = opts.overridePoolTotalBytes;
    if (poolTotal == 0) {
        auto poolStats = resources_->getPreallocPoolStats();
        auto it = poolStats.find(config_.device);
        if (it != poolStats.end()) {
            poolTotal = it->second.totalBytes;
        }
    }
    result.budgetEstimated = (poolTotal == 0);
    if (poolTotal == 0) {
        // Fallback: estimate from what's currently on GPU.
        for (idx_t i = 0; i < nlist; ++i) {
            if (index_->isListOnGpu(i)) {
                auto numVecs = index_->getListLength(i);
                poolTotal += static_cast<size_t>(numVecs) *
                        (static_cast<size_t>(d) * sizeof(float) +
                         sizeof(idx_t));
            }
        }
    }

    size_t effectivePool = (poolTotal > opts.reserveBytes)
            ? poolTotal - opts.reserveBytes
            : 0;
    size_t budget = static_cast<size_t>(
            static_cast<double>(effectivePool) *
            static_cast<double>(opts.targetGpuFillFraction));

    // Step 2: Gather all non-empty lists with estimated sizes and access stats.
    struct ListInfo {
        idx_t listId;
        ListAllocEstimate_ alloc;
        uint64_t sortKey;
        bool isOnGpu;
        bool isInCpuCache;
    };
    std::vector<ListInfo> lists;
    lists.reserve(static_cast<size_t>(nlist));

    auto* rawStats = listActivationStats_ ? listActivationStats_.get() : nullptr;
    for (idx_t i = 0; i < nlist; ++i) {
        bool inCpuCache = cpuListCache_.count(i) > 0;
        bool onGpu = index_->isListOnGpu(i);
        if (!onGpu && !inCpuCache) {
            continue;
        }

        idx_t numVecs = 0;
        if (onGpu) {
            numVecs = index_->getListLength(i);
        } else {
            const auto& cache = cpuListCache_.at(i);
            if (cache.backingType == CpuCacheBackingType::InternalCopy) {
                numVecs = static_cast<idx_t>(cache.ids.size());
                if (numVecs == 0 && !cache.codes.empty()) {
                    numVecs = static_cast<idx_t>(
                            cache.codes.size() /
                            (static_cast<size_t>(d) * sizeof(float)));
                }
            } else if (cache.externalIndex && cache.externalIndex->invlists) {
                numVecs = static_cast<idx_t>(
                        cache.externalIndex->invlists->list_size(
                                cache.externalListId));
            }
        }
        if (numVecs == 0) {
            continue;
        }

        uint64_t sortKey = 0;
        if (rawStats) {
            const auto& counters = rawStats[static_cast<size_t>(i)];
            sortKey = opts.sortByFrequency
                    ? counters.probeCount.load(std::memory_order_relaxed)
                    : counters.lastProbeTs.load(std::memory_order_relaxed);
        }
        auto alloc = estimateListAlloc_(i);
        if (!alloc.valid) {
            continue;
        }
        lists.push_back({i, alloc, sortKey, onGpu, inCpuCache});
        result.totalListsWithData++;
    }

    // Step 3: Rank by LFU/LRU score. Stable input order gives list-id tie-break.
    std::stable_sort(
            lists.begin(),
            lists.end(),
            [](const ListInfo& a, const ListInfo& b) {
                return a.sortKey > b.sortKey;
            });

    // Step 4: Greedily select the exact logical resident set.
    std::unordered_set<idx_t> targetGpuSet;
    size_t accumulated = 0;
    for (const auto& li : lists) {
        if (li.alloc.totalBytes <= budget - std::min(budget, accumulated)) {
            targetGpuSet.insert(li.listId);
            accumulated += li.alloc.totalBytes;
        }
    }

    // Identify selected resident lists that straddle the releasable suffix.
    // Cold evictions and promotion evictions share one pre-release barrier.
    std::vector<idx_t> promotionListIds;
    std::vector<ChunkInfo> placementChunks;
    auto pointerTouchesFresh = [&placementChunks](const void* ptr) {
        if (!ptr) {
            return false;
        }
        const uintptr_t address = reinterpret_cast<uintptr_t>(ptr);
        for (const auto& chunk : placementChunks) {
            if (!chunk.freshExtent || address < chunk.baseAddr) {
                continue;
            }
            if (address - chunk.baseAddr < chunk.totalBytes) {
                return true;
            }
        }
        return false;
    };
    auto listTouchesFresh = [this, &pointerTouchesFresh](idx_t listId) {
        return pointerTouchesFresh(index_->getListGpuDataPtr(listId)) ||
                pointerTouchesFresh(index_->getListGpuIndicesPtr(listId));
    };
    if (opts.promoteTargetToBacking) {
        placementChunks = resources_->getChunkInfo(config_.device);
        for (const auto& li : lists) {
            if (li.isOnGpu && targetGpuSet.count(li.listId) > 0 &&
                listTouchesFresh(li.listId)) {
                promotionListIds.push_back(li.listId);
            }
        }
    }

    bool hasColdEvictions = false;
    for (const auto& li : lists) {
        if (li.isOnGpu && targetGpuSet.count(li.listId) == 0) {
            hasColdEvictions = true;
            break;
        }
    }
    if (hasColdEvictions || !promotionListIds.empty()) {
        resources_->syncDefaultStream(config_.device);
    }

    // Step 5: Evict cold lists, then temporarily evict only target lists that
    // need physical promotion. External-backed paths are metadata-only.
    for (const auto& li : lists) {
        if (li.isOnGpu && targetGpuSet.count(li.listId) == 0) {
            size_t freed = evictCentroidToCpuUnlocked_(
                    li.listId, /* defaultStreamAlreadySynced=*/true);
            result.bytesFreed += freed;
            result.listsEvicted += freed > 0 ? 1 : 0;
        }
    }
    for (idx_t listId : promotionListIds) {
        size_t freed = evictCentroidToCpuUnlocked_(
                listId, /* defaultStreamAlreadySynced=*/true);
        FAISS_THROW_IF_NOT_FMT(
                freed > 0,
                "rebalance: failed to evict target IVF list %ld for "
                "backing promotion",
                listId);
        result.bytesFreed += freed;
        result.listsEvicted++;
    }

    struct AllocationDomainGuard {
        int previous;
        explicit AllocationDomainGuard(int domain)
                : previous(StandardGpuResources::poolAllocationDomain()) {
            StandardGpuResources::setPoolAllocationDomain(domain);
        }
        ~AllocationDomainGuard() {
            StandardGpuResources::setPoolAllocationDomain(previous);
        }
    };

    bool submittedLoads = false;
    {
        AllocationDomainGuard backingGuard(1);
        for (idx_t listId : promotionListIds) {
            size_t loaded = loadCentroidToGpuUnlocked_(listId);
            FAISS_THROW_IF_NOT_FMT(
                    loaded > 0 && isListOnGpuUnlocked_(listId),
                    "rebalance: failed to reload target IVF list %ld into "
                    "backing extent",
                    listId);
            result.bytesLoaded += loaded;
            result.listsFetched++;
            submittedLoads = true;
        }
    }

    // Step 6: Load only missing selected lists into the direction-specific
    // domain. One completion barrier covers all promotion and fetch traffic.
    {
        // Selection remains frequency/recency based. Place the selected missing
        // lists by decreasing size so restoring the known BFD full footprint
        // does not fail only because hot-order loading fragmented fresh chunks.
        std::vector<const ListInfo*> loadOrder;
        for (const auto& li : lists) {
            if (li.isInCpuCache && targetGpuSet.count(li.listId) > 0 &&
                !isListOnGpuUnlocked_(li.listId)) {
                loadOrder.push_back(&li);
            }
        }
        std::stable_sort(loadOrder.begin(), loadOrder.end(),
                [](const ListInfo* a, const ListInfo* b) {
                    if (a->alloc.maxAllocBytes != b->alloc.maxAllocBytes) {
                        return a->alloc.maxAllocBytes > b->alloc.maxAllocBytes;
                    }
                    return a->alloc.totalBytes > b->alloc.totalBytes;
                });
        AllocationDomainGuard targetGuard(opts.allocationDomain);
        for (const ListInfo* li : loadOrder) {
            size_t loaded = loadCentroidToGpuUnlocked_(li->listId);
            if (loaded > 0) {
                result.bytesLoaded += loaded;
                result.listsFetched++;
                submittedLoads = true;
            }
        }
    }
    if (submittedLoads) {
        resources_->syncDefaultStream(config_.device);
    }

    // Preferred-domain allocation normally has a correctness-preserving global
    // fallback. For shrink, a fallback into the releasable suffix is unsafe.
    // Compact the selected target set only if targeted promotion could not fit
    // through existing backing holes, then prove every target allocation is in
    // the retained prefix before capacity is changed.
    if (opts.promoteTargetToBacking) {
        placementChunks = resources_->getChunkInfo(config_.device);
        const bool needsCompactFallback = std::any_of(
                targetGpuSet.begin(),
                targetGpuSet.end(),
                [&listTouchesFresh](idx_t listId) {
                    return listTouchesFresh(listId);
                });
        if (needsCompactFallback) {
            if (!targetGpuSet.empty()) {
                resources_->syncDefaultStream(config_.device);
            }
            for (idx_t listId : targetGpuSet) {
                if (!isListOnGpuUnlocked_(listId)) {
                    continue;
                }
                const size_t freed = evictCentroidToCpuUnlocked_(
                        listId, /* defaultStreamAlreadySynced=*/true);
                FAISS_THROW_IF_NOT_FMT(
                        freed > 0,
                        "rebalance: failed to evict target IVF list %ld for "
                        "backing compaction",
                        listId);
                result.bytesFreed += freed;
                result.listsEvicted++;
            }

            std::vector<const ListInfo*> compactOrder;
            compactOrder.reserve(targetGpuSet.size());
            for (const auto& li : lists) {
                if (targetGpuSet.count(li.listId) > 0) {
                    compactOrder.push_back(&li);
                }
            }
            std::stable_sort(
                    compactOrder.begin(),
                    compactOrder.end(),
                    [](const ListInfo* a, const ListInfo* b) {
                        if (a->alloc.maxAllocBytes != b->alloc.maxAllocBytes) {
                            return a->alloc.maxAllocBytes > b->alloc.maxAllocBytes;
                        }
                        if (a->alloc.totalBytes != b->alloc.totalBytes) {
                            return a->alloc.totalBytes > b->alloc.totalBytes;
                        }
                        return a->listId < b->listId;
                    });
            {
                AllocationDomainGuard backingGuard(1);
                for (const ListInfo* li : compactOrder) {
                    const size_t loaded =
                            loadCentroidToGpuUnlocked_(li->listId);
                    FAISS_THROW_IF_NOT_FMT(
                            loaded > 0 && isListOnGpuUnlocked_(li->listId),
                            "rebalance: failed to reload target IVF list %ld "
                            "during backing compaction",
                            li->listId);
                    result.bytesLoaded += loaded;
                    result.listsFetched++;
                }
            }
            if (!compactOrder.empty()) {
                resources_->syncDefaultStream(config_.device);
            }
            placementChunks = resources_->getChunkInfo(config_.device);
        }
        for (idx_t listId : targetGpuSet) {
            FAISS_THROW_IF_NOT_FMT(
                    isListOnGpuUnlocked_(listId) &&
                            !listTouchesFresh(listId),
                    "rebalance: target IVF list %ld still touches fresh "
                    "extent after promotion",
                    listId);
        }
    }

    // Capacity convergence alone is insufficient: expansion must restore the
    // selected logical resident set too, including allocation-failure paths.
    for (idx_t listId : targetGpuSet) {
        FAISS_THROW_IF_NOT_FMT(
                isListOnGpuUnlocked_(listId),
                "rebalance: target IVF list %ld is not resident after load",
                listId);
    }

    // Step 7: Count final GPU-resident lists.
    for (idx_t i = 0; i < nlist; ++i) {
        if (index_->isListOnGpu(i)) {
            result.listsOnGpu++;
        }
    }
    if (poolTotal > 0 && result.totalListsWithData > 0) {
        result.actualGpuFillFraction =
                static_cast<float>(accumulated) /
                static_cast<float>(poolTotal);
    }
    return result;
}

size_t GpuIndexIVFFlat::migrateListTo(
        idx_t listId,
        GpuIndexIVFFlat* target) {
    FAISS_THROW_IF_NOT_MSG(target, "migrateListTo: target must not be null");
    FAISS_THROW_IF_NOT_MSG(
            target != this,
            "migrateListTo: source and target shards must differ");
    std::unique_lock<std::mutex> srcLock(evictionMutex_, std::defer_lock);
    std::unique_lock<std::mutex> dstLock(target->evictionMutex_, std::defer_lock);
    std::lock(srcLock, dstLock);

    FAISS_THROW_IF_NOT_MSG(index_, "migrateListTo: source IVF index not initialized");
    FAISS_THROW_IF_NOT_MSG(
            target->index_,
            "migrateListTo: target IVF index not initialized");
    FAISS_THROW_IF_NOT_FMT(
            listId >= 0 && listId < nlist,
            "migrateListTo: list %ld out of bounds (%ld lists total)",
            listId,
            nlist);

    FAISS_THROW_IF_NOT_FMT(
            ownsListUnlocked_(listId),
            "migrateListTo: source shard does not own list %ld",
            listId);
    FAISS_THROW_IF_NOT_FMT(
            isListOnGpuUnlocked_(listId),
            "migrateListTo: source list %ld is not GPU-resident",
            listId);
    FAISS_THROW_IF_NOT_FMT(
            !target->ownsListUnlocked_(listId),
            "migrateListTo: target shard already owns list %ld",
            listId);
    FAISS_THROW_IF_NOT_FMT(
            !target->isListOnGpuUnlocked_(listId),
            "migrateListTo: target shard already has GPU-resident list %ld",
            listId);

    int srcDev = config_.device;
    int dstDev = target->config_.device;

    // Check NVLink / peer access availability
    int canAccess = 0;
    if (srcDev != dstDev) {
        cudaDeviceCanAccessPeer(&canAccess, dstDev, srcDev);
    }

    if (canAccess) {
        // === NVLink direct path ===
        DeviceScope srcScope(srcDev);

        idx_t numVecs = index_->getListLength(listId);
        if (numVecs == 0) {
            return 0;
        }

        const void* srcCodesPtr = index_->getListGpuDataPtr(listId);
        size_t codesSizeBytes = index_->getGpuVectorsEncodingSize(numVecs);
        const void* srcIndicesPtr = index_->getListGpuIndicesPtr(listId);

        // Sync source to ensure all pending writes are visible before peer copy
        resources_->syncDefaultStream(srcDev);

        // Target GPU: receive data via GPU-format append (NVLink auto-route)
        {
            DeviceScope dstScope(dstDev);

            // Ensure peer access is enabled (idempotent)
            cudaDeviceEnablePeerAccess(srcDev, 0);
            cudaGetLastError(); // clear "already enabled" non-error

            target->cpuListCache_.erase(listId);

            try {
                target->index_->addGpuFormattedVectorsToList_(
                        listId,
                        srcCodesPtr,
                        srcIndicesPtr,
                        numVecs,
                        codesSizeBytes);

                // addGpuFormattedVectorsToList_ enqueues peer D2D copies on the
                // destination default stream. The source list must not be freed
                // until those copies have completed, otherwise a later search can
                // surface CUDA illegal-address from the earlier use-after-free.
                target->resources_->syncDefaultStream(dstDev);
            } catch (...) {
                // Keep migration transactional: source still owns the list at
                // this point, so remove any partially-created destination state.
                try {
                    target->eraseFromGpuPtrIndex_(listId);
                    target->index_->evictList(listId);
                    target->cpuListCache_.erase(listId);
                    target->setListOwnedUnlocked_(listId, false);
                    target->externalBackingMatchesOwnerSet_ = false;
                    target->resources_->syncDefaultStream(dstDev);
                } catch (...) {
                }
                throw;
            }

            target->insertToGpuPtrIndex_(listId);
            target->ntotal += numVecs;
            target->setListOwnedUnlocked_(listId, true);
            target->externalBackingMatchesOwnerSet_ = false;
            target->recordListLoad_(listId);
            target->gpuResidentCount_.fetch_add(1, std::memory_order_release);
        }

        // Source GPU: free the list and update metadata
        {
            DeviceScope srcScope2(srcDev);
            eraseFromGpuPtrIndex_(listId);
            index_->evictList(listId);
            cpuListCache_.erase(listId);
            setListOwnedUnlocked_(listId, false);
            externalBackingMatchesOwnerSet_ = false;
            this->ntotal -= numVecs;
            gpuResidentCount_.fetch_sub(1, std::memory_order_release);
        }

        size_t indicesSizeBytes = 0;
        if (ivfFlatConfig_.indicesOptions == INDICES_32_BIT) {
            indicesSizeBytes = static_cast<size_t>(numVecs) * sizeof(int);
        } else if (ivfFlatConfig_.indicesOptions == INDICES_64_BIT) {
            indicesSizeBytes = static_cast<size_t>(numVecs) * sizeof(idx_t);
        }

        return codesSizeBytes + indicesSizeBytes;
    }

    // === CPU fallback ===
    // Stage through host memory. Do not rely on the destination's external
    // backing: after migration it may be a per-shard backing that does not
    // contain this list.
    idx_t numVecs = index_->getListLength(listId);
    if (numVecs == 0) {
        return 0;
    }
    size_t loaded = 0;

    CpuListCache staged;
    staged.backingType = CpuCacheBackingType::InternalCopy;
    staged.state = CpuCacheState::Clean;
    staged.codes = index_->getListVectorData(listId, false);
    staged.ids = index_->getListIndices(listId);
    resources_->syncDefaultStream(srcDev);

    {
        DeviceScope dstScope(dstDev);
        target->cpuListCache_.erase(listId);
        target->cpuListCache_.emplace(listId, std::move(staged));

        loaded = target->loadCentroidToGpuUnlocked_(listId);
        if (loaded == 0) {
            target->cpuListCache_.erase(listId);
            FAISS_THROW_MSG("migrateListTo CPU fallback: target load failed");
        }
        target->setListOwnedUnlocked_(listId, true);
        target->externalBackingMatchesOwnerSet_ = false;
        target->ntotal += numVecs;

        DeviceScope srcScope2(srcDev);
        eraseFromGpuPtrIndex_(listId);
        index_->evictList(listId);
        cpuListCache_.erase(listId);
        setListOwnedUnlocked_(listId, false);
        externalBackingMatchesOwnerSet_ = false;
        this->ntotal -= numVecs;
        gpuResidentCount_.fetch_sub(1, std::memory_order_release);
    }

    return loaded;
}

} // namespace gpu
} // namespace faiss
