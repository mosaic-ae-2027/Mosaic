/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// -*- c++ -*-

#include <faiss/IndexShardsIVF.h>

#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <algorithm>
#include <numeric>

#include <faiss/impl/FaissAssert.h>
#include <faiss/utils/Heap.h>
#include <faiss/utils/WorkerThread.h>
#include <faiss/utils/utils.h>
#include <faiss/gpu/GpuIndexIVFFlat.h>

namespace faiss {

// subroutines
namespace {

// add translation to all valid labels
void translate_labels(int64_t n, idx_t* labels, int64_t translation) {
    if (translation == 0) {
        return;
    }
    for (int64_t i = 0; i < n; i++) {
        if (labels[i] < 0) {
            continue;
        }
        labels[i] += translation;
    }
}

} // anonymous namespace

/************************************************************
 * IndexShardsIVF
 ************************************************************/

IndexShardsIVF::IndexShardsIVF(
        Index* quantizer,
        size_t nlist,
        bool threaded,
        bool successive_ids)
        : IndexShardsTemplate<Index>(quantizer->d, threaded, successive_ids),
          Level1Quantizer(quantizer, nlist) {
    is_trained = quantizer->is_trained && quantizer->ntotal == nlist;
}

void IndexShardsIVF::addIndex(Index* index) {
    auto index_ivf = dynamic_cast<IndexIVFInterface*>(index);
    FAISS_THROW_IF_NOT_MSG(index_ivf, "can only add IndexIVFs");
    FAISS_THROW_IF_NOT(index_ivf->nlist == nlist);
    IndexShardsTemplate<Index>::addIndex(index);
}

void IndexShardsIVF::train(idx_t n, const component_t* x) {
    if (verbose) {
        printf("Training level-1 quantizer\n");
    }
    train_q1(n, x, verbose, metric_type);

    // set the sub-quantizer codebooks
    std::vector<float> centroids(nlist * d);
    quantizer->reconstruct_n(0, nlist, centroids.data());

    // probably not worth running in parallel
    for (size_t i = 0; i < indices_.size(); i++) {
        Index* index = indices_[i].first;
        auto index_ivf = dynamic_cast<IndexIVFInterface*>(index);
        Index* quantizer = index_ivf->quantizer;
        if (!quantizer->is_trained) {
            quantizer->train(nlist, centroids.data());
        }
        quantizer->add(nlist, centroids.data());
        // finish training
        index->train(n, x);
    }

    is_trained = true;
}

void IndexShardsIVF::add_with_ids(
        idx_t n,
        const component_t* x,
        const idx_t* xids) {
    // IndexIVF exposes add_core that we can use to factorize the
    bool all_index_ivf = true;
    for (size_t i = 0; i < indices_.size(); i++) {
        Index* index = indices_[i].first;
        all_index_ivf = all_index_ivf && dynamic_cast<IndexIVF*>(index);
    }
    if (!all_index_ivf) {
        IndexShardsTemplate<Index>::add_with_ids(n, x, xids);
        return;
    }
    FAISS_THROW_IF_NOT_MSG(
            !(successive_ids && xids),
            "It makes no sense to pass in ids and "
            "request them to be shifted");

    if (successive_ids) {
        FAISS_THROW_IF_NOT_MSG(
                !xids,
                "It makes no sense to pass in ids and "
                "request them to be shifted");
        FAISS_THROW_IF_NOT_MSG(
                this->ntotal == 0,
                "when adding to IndexShards with successive_ids, "
                "only add() in a single pass is supported");
    }

    // perform coarse quantization
    std::vector<idx_t> Iq(n);
    std::vector<float> Dq(n);
    quantizer->search(n, x, 1, Dq.data(), Iq.data());

    // possibly shift ids
    idx_t nshard = this->count();
    const idx_t* ids = xids;
    std::vector<idx_t> aids;
    if (!ids && !successive_ids) {
        aids.resize(n);

        for (idx_t i = 0; i < n; i++) {
            aids[i] = this->ntotal + i;
        }
        ids = aids.data();
    }
    idx_t d = this->d;

    auto fn = [n, ids, x, nshard, d, Iq](int no, Index* index) {
        idx_t i0 = (idx_t)no * n / nshard;
        idx_t i1 = ((idx_t)no + 1) * n / nshard;
        auto index_ivf = dynamic_cast<IndexIVF*>(index);

        if (index->verbose) {
            printf("begin add shard %d on %" PRId64 " points\n", no, n);
        }

        index_ivf->add_core(
                i1 - i0, x + i0 * d, ids ? ids + i0 : nullptr, Iq.data() + i0);

        if (index->verbose) {
            printf("end add shard %d on %" PRId64 " points\n", no, i1 - i0);
        }
    };

    this->runOnIndex(fn);
    syncWithSubIndexes();
}

void IndexShardsIVF::search(
        idx_t n,
        const component_t* x,
        idx_t k,
        distance_t* distances,
        idx_t* labels,
        const SearchParameters* params_in) const {
    FAISS_THROW_IF_NOT(k > 0);
    FAISS_THROW_IF_NOT(count() > 0);
    const IVFSearchParameters* params = nullptr;
    if (params_in) {
        params = dynamic_cast<const IVFSearchParameters*>(params_in);
        FAISS_THROW_IF_NOT_MSG(params, "IndexIVF params have incorrect type");
    }

    auto index0 = dynamic_cast<const IndexIVFInterface*>(at(0));
    idx_t nprobe = params ? params->nprobe : index0->nprobe;

    // coarse quantization (TODO: support tiling with search_precomputed)
    std::vector<distance_t> Dq(n * nprobe);
    std::vector<idx_t> Iq(n * nprobe);

    quantizer->search(n, x, nprobe, Dq.data(), Iq.data());

    int64_t nshard = this->count();

    std::vector<distance_t> all_distances(nshard * k * n);
    std::vector<idx_t> all_labels(nshard * k * n);
    std::vector<int64_t> translations(nshard, 0);

    if (successive_ids) {
        translations[0] = 0;
        for (int s = 0; s + 1 < nshard; s++) {
            translations[s + 1] = translations[s] + this->at(s)->ntotal;
        }
    }

    auto fn = [&](int no, const Index* indexIn) {
        if (indexIn->verbose) {
            printf("begin query shard %d on %" PRId64 " points\n", no, n);
        }

        auto index = dynamic_cast<const IndexIVFInterface*>(indexIn);

        FAISS_THROW_IF_NOT_MSG(index->nprobe == nprobe, "inconsistent nprobe");

        index->search_preassigned(
                n,
                x,
                k,
                Iq.data(),
                Dq.data(),
                all_distances.data() + no * k * n,
                all_labels.data() + no * k * n,
                false);

        translate_labels(
                n * k, all_labels.data() + no * k * n, translations[no]);

        if (indexIn->verbose) {
            printf("end query shard %d\n", no);
        }
    };

    this->runOnIndex(fn);

    if (this->metric_type == METRIC_L2) {
        merge_knn_results<idx_t, CMin<distance_t, int>>(
                n,
                k,
                nshard,
                all_distances.data(),
                all_labels.data(),
                distances,
                labels);
    } else {
        merge_knn_results<idx_t, CMax<distance_t, int>>(
                n,
                k,
                nshard,
                all_distances.data(),
                all_labels.data(),
                distances,
                labels);
    }
}

void IndexShardsIVF::setListToShardMapping(
        const std::vector<int>& list_to_shard) {
    list_to_shard_ = list_to_shard;
}

// NOTE: T-H/I support: single-list owner update issued by the
// coordinated-shrink executor after a successful migrateListTo. No-op when
// the mapping has not been initialized so callers can call unconditionally.
void IndexShardsIVF::setListShard(idx_t listId, int shardIdx) {
    if (list_to_shard_.empty()) {
        return;
    }
    FAISS_THROW_IF_NOT_FMT(
            listId >= 0 && static_cast<size_t>(listId) < list_to_shard_.size(),
            "setListShard: listId %ld out of range (size=%zu)",
            (long)listId, list_to_shard_.size());
    FAISS_THROW_IF_NOT_FMT(
            shardIdx >= 0 && shardIdx < this->count(),
            "setListShard: shardIdx %d out of range (n_shards=%d)",
            shardIdx, this->count());
    list_to_shard_[listId] = shardIdx;
}

size_t IndexShardsIVF::evictCentroidToCpu(idx_t listId) {
    FAISS_THROW_IF_NOT(listId < nlist);
    FAISS_THROW_IF_NOT_MSG(
            !list_to_shard_.empty(),
            "evict requires setListToShardMapping to have been called");
    int s = list_to_shard_[listId];
    auto* iface = dynamic_cast<IVFEvictLoadInterface*>(this->at(s));
    FAISS_THROW_IF_NOT_MSG(
            iface, "evict requires IVFEvictLoadInterface shards (e.g. GpuIndexIVFFlat)");
    return iface->evictCentroidToCpu(listId);
}

size_t IndexShardsIVF::loadCentroidToGpu(idx_t listId) {
    FAISS_THROW_IF_NOT(listId < nlist);
    FAISS_THROW_IF_NOT_MSG(
            !list_to_shard_.empty(),
            "load requires setListToShardMapping to have been called");
    int s = list_to_shard_[listId];
    auto* iface = dynamic_cast<IVFEvictLoadInterface*>(this->at(s));
    FAISS_THROW_IF_NOT_MSG(
            iface, "load requires IVFEvictLoadInterface shards (e.g. GpuIndexIVFFlat)");
    return iface->loadCentroidToGpu(listId);
}

std::vector<uint64_t> IndexShardsIVF::evictCentroidsToCpu(
        const std::vector<idx_t>& listIds) {
    FAISS_THROW_IF_NOT_MSG(
            !list_to_shard_.empty(),
            "evict requires setListToShardMapping to have been called");
    std::vector<uint64_t> out(listIds.size());
    for (size_t i = 0; i < listIds.size(); i++) {
        out[i] = static_cast<uint64_t>(evictCentroidToCpu(listIds[i]));
    }
    return out;
}

std::vector<uint64_t> IndexShardsIVF::loadCentroidsToGpu(
        const std::vector<idx_t>& listIds) {
    FAISS_THROW_IF_NOT_MSG(
            !list_to_shard_.empty(),
            "load requires setListToShardMapping to have been called");
    std::vector<uint64_t> out(listIds.size());
    for (size_t i = 0; i < listIds.size(); i++) {
        out[i] = static_cast<uint64_t>(loadCentroidToGpu(listIds[i]));
    }
    return out;
}

bool IndexShardsIVF::isListOnGpu(idx_t listId) const {
    FAISS_THROW_IF_NOT(listId < nlist);
    FAISS_THROW_IF_NOT_MSG(
            !list_to_shard_.empty(),
            "isListOnGpu requires setListToShardMapping to have been called");
    int s = list_to_shard_[listId];
    auto* iface = dynamic_cast<const IVFEvictLoadInterface*>(this->at(s));
    FAISS_THROW_IF_NOT_MSG(
            iface, "isListOnGpu requires IVFEvictLoadInterface shards");
    return iface->isListOnGpu(listId);
}

std::vector<idx_t> IndexShardsIVF::getEvictedLists() const {
    FAISS_THROW_IF_NOT_MSG(
            !list_to_shard_.empty(),
            "getEvictedLists requires setListToShardMapping to have been called");
    std::vector<idx_t> result;
    for (int s = 0; s < this->count(); s++) {
        auto* iface = dynamic_cast<const IVFEvictLoadInterface*>(this->at(s));
        if (!iface) {
            continue;
        }
        std::vector<idx_t> evicted = iface->getEvictedLists();
        result.insert(result.end(), evicted.begin(), evicted.end());
    }
    return result;
}

std::vector<size_t> IndexShardsIVF::getListDataSizes() const {
    FAISS_THROW_IF_NOT_MSG(
            !list_to_shard_.empty(),
            "getListDataSizes requires setListToShardMapping to have been called");
    std::vector<size_t> sizes(nlist, 0);
    // Each shard returns a full nlist-length vector with non-zero values
    // only for lists it owns. Merge by taking the non-zero entry per list.
    for (int s = 0; s < this->count(); s++) {
        auto* gpu = dynamic_cast<const gpu::GpuIndexIVFFlat*>(this->at(s));
        if (!gpu) {
            continue;
        }
        auto shard_sizes = gpu->getListDataSizes();
        for (size_t i = 0; i < shard_sizes.size() && i < (size_t)nlist; i++) {
            if (shard_sizes[i] > 0) {
                sizes[i] = shard_sizes[i];
            }
        }
    }
    return sizes;
}

void IndexShardsIVF::enablePeerAccess() {
    if (peerAccessEnabled_) {
        return;
    }
    for (int i = 0; i < this->count(); i++) {
        auto* gi = dynamic_cast<gpu::GpuIndexIVFFlat*>(this->at(i));
        if (!gi) continue;
        int devI = gi->getDevice();
        for (int j = 0; j < this->count(); j++) {
            if (i == j) continue;
            auto* gj = dynamic_cast<gpu::GpuIndexIVFFlat*>(this->at(j));
            if (!gj) continue;
            int devJ = gj->getDevice();
            int canAccess = 0;
            cudaDeviceCanAccessPeer(&canAccess, devI, devJ);
            if (canAccess) {
                cudaSetDevice(devI);
                cudaDeviceEnablePeerAccess(devJ, 0);
                cudaGetLastError(); // clear "already enabled" non-error
            }
        }
    }
    peerAccessEnabled_ = true;
}

CrossGpuRebalanceStats IndexShardsIVF::crossGpuRebalance() {
    CrossGpuRebalanceStats stats;
    int nshard = this->count();
    FAISS_THROW_IF_NOT_MSG(nshard > 0, "crossGpuRebalance: no shards");
    FAISS_THROW_IF_NOT_MSG(
            !list_to_shard_.empty(),
            "crossGpuRebalance: requires setListToShardMapping");

    // Enable peer access for NVLink transfers if not yet done
    enablePeerAccess();

    // Step 1: Collect per-list activation stats from all shards.
    // Each shard returns [listId0, probeCount0, loadCount0, lastProbeTs0, ...]
    // We aggregate probe counts across shards for each list.
    std::vector<uint64_t> globalProbeCount(nlist, 0);
    for (int s = 0; s < nshard; s++) {
        auto* shard = dynamic_cast<gpu::GpuIndexIVFFlat*>(this->at(s));
        if (!shard) continue;
        auto statVec = shard->getActivationStatsFlatVector();
        // Format: [listId, probeCount, loadCount, lastProbeTs] × nlist
        for (size_t i = 0; i + 3 < statVec.size(); i += 4) {
            idx_t lid = static_cast<idx_t>(statVec[i]);
            if (lid >= 0 && lid < nlist) {
                globalProbeCount[lid] += statVec[i + 1];
            }
        }
    }

    // Step 2: Compute per-shard pool budgets.
    std::vector<size_t> shardBudget(nshard, 0);
    for (int s = 0; s < nshard; s++) {
        auto* shard = dynamic_cast<gpu::GpuIndexIVFFlat*>(this->at(s));
        if (!shard) continue;
        auto poolStats = shard->getResources()->getPreallocPoolStats();
        auto devId = shard->getDevice();
        auto it = poolStats.find(devId);
        if (it != poolStats.end()) {
            shardBudget[s] = it->second.totalBytes;
        }
    }

    // Step 3: Estimate per-list byte sizes from the first shard's external backing.
    auto* shard0 = dynamic_cast<gpu::GpuIndexIVFFlat*>(this->at(0));
    int d = shard0 ? shard0->d : 0;
    std::vector<size_t> listBytes(nlist, 0);
    // Use IVFEvictLoadInterface to check if lists are on any GPU
    for (idx_t lid = 0; lid < nlist; lid++) {
        // Estimate bytes per vector: float32 codes + idx_t index
        size_t bytesPerVec = static_cast<size_t>(d) * sizeof(float) + sizeof(idx_t);
        // Try to get numVecs: check whichever shard currently owns this list
        int ownerShard = list_to_shard_[lid];
        auto* owner = dynamic_cast<gpu::GpuIndexIVFFlat*>(this->at(ownerShard));
        if (!owner) continue;

        // Use the external backing index to estimate list size
        auto* iface = dynamic_cast<IVFEvictLoadInterface*>(owner);
        if (iface && iface->isNoCopyEvictEnabled()) {
            // We can estimate from the external index; for now use a simple
            // heuristic: if the list is on GPU or was evicted, it has data
            if (iface->isListOnGpu(lid)) {
                // Approximate from the pool eviction estimate
                listBytes[lid] = bytesPerVec; // minimum 1 vec placeholder
            }
        }
        // A zero-byte list won't be assigned in the greedy step
    }

    // Step 4: Greedy assignment — distribute lists to shards by probe count,
    // respecting per-shard budget constraints.
    std::vector<idx_t> sortedLists(nlist);
    std::iota(sortedLists.begin(), sortedLists.end(), 0);
    std::sort(sortedLists.begin(), sortedLists.end(),
            [&globalProbeCount](idx_t a, idx_t b) {
                return globalProbeCount[a] > globalProbeCount[b];
            });

    std::vector<int> newAssignment(nlist, -1);
    std::vector<size_t> shardUsed(nshard, 0);
    for (auto lid : sortedLists) {
        if (listBytes[lid] == 0) continue;
        // Find shard with most remaining budget
        int bestShard = 0;
        size_t bestRemaining = 0;
        for (int s = 0; s < nshard; s++) {
            size_t remaining = (shardBudget[s] > shardUsed[s])
                    ? shardBudget[s] - shardUsed[s]
                    : 0;
            if (remaining > bestRemaining) {
                bestRemaining = remaining;
                bestShard = s;
            }
        }
        if (bestRemaining >= listBytes[lid]) {
            newAssignment[lid] = bestShard;
            shardUsed[bestShard] += listBytes[lid];
        }
        // else: list doesn't fit anywhere, stays on current shard
    }

    // Step 5: Execute migrations for lists whose assignment changed.
    for (idx_t lid = 0; lid < nlist; lid++) {
        int curShard = list_to_shard_[lid];
        int newShard = newAssignment[lid];
        if (newShard < 0 || newShard == curShard) {
            continue;
        }

        auto* src = dynamic_cast<gpu::GpuIndexIVFFlat*>(this->at(curShard));
        auto* dst = dynamic_cast<gpu::GpuIndexIVFFlat*>(this->at(newShard));
        if (!src || !dst) continue;

        // Only migrate if the list is actually on the source GPU
        if (!src->isListOnGpu(lid)) {
            // Update mapping even if not on GPU (list may be evicted)
            list_to_shard_[lid] = newShard;
            continue;
        }

        size_t bytes = src->migrateListTo(lid, dst);
        stats.bytesTransferred += bytes;
        stats.listsMigrated++;

        // Track NVLink vs CPU fallback
        int srcDev = src->getDevice();
        int dstDev = dst->getDevice();
        int canAccess = 0;
        if (srcDev != dstDev) {
            cudaDeviceCanAccessPeer(&canAccess, dstDev, srcDev);
        }
        if (canAccess) {
            stats.nvlinkTransfers++;
        } else {
            stats.cpuFallbacks++;
        }

        // Update list_to_shard_ mapping
        list_to_shard_[lid] = newShard;
    }

    return stats;
}

} // namespace faiss
