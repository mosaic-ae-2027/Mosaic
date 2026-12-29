/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <faiss/IndexIVF.h>
#include <faiss/IndexShards.h>
#include <faiss/IVFEvictLoadInterface.h>
#include <cstdint>
#include <vector>

namespace faiss {

namespace gpu {
class GpuIndexIVFFlat;
} // namespace gpu

/// Statistics for a cross-GPU rebalance operation.
struct CrossGpuRebalanceStats {
    size_t listsMigrated = 0;
    size_t bytesTransferred = 0;
    size_t nvlinkTransfers = 0;
    size_t cpuFallbacks = 0;
};

/**
 * IndexShards with a common coarse quantizer. All the indexes added should be
 * IndexIVFInterface indexes so that the search_precomputed can be called.
 */
struct IndexShardsIVF : public IndexShards, Level1Quantizer {
    explicit IndexShardsIVF(
            Index* quantizer,
            size_t nlist,
            bool threaded = false,
            bool successive_ids = true);

    void addIndex(Index* index) override;

    void add_with_ids(idx_t n, const component_t* x, const idx_t* xids)
            override;

    void train(idx_t n, const component_t* x) override;

    void search(
            idx_t n,
            const component_t* x,
            idx_t k,
            distance_t* distances,
            idx_t* labels,
            const SearchParameters* params = nullptr) const override;

    /// Set list-to-shard mapping for evict/load forwarding (used by multi-GPU
    /// IVF sharding). Must be called after add_shard. list_to_shard[listId]
    /// gives the shard index owning that list.
    void setListToShardMapping(const std::vector<int>& list_to_shard);

    /// Update a single list's owning shard index. Used by the coordinated-
    /// shrink executor after a successful per-list migrateListTo call so
    /// future evict/load/search dispatch reaches the new owner. No-op when
    /// the mapping has not yet been populated via setListToShardMapping.
    /// NOTE: void setListShard(idx_t listId, int shardIdx);

    /// Read-only accessor for the current list_to_shard mapping (or empty
    /// vector if setListToShardMapping has not been called). Allows the
    /// coordinated-shrink executor (T-I) to consult the current owner
    /// before issuing a migration.
    /// NOTE: const std::vector<int>& getListToShardMapping() const {
        return list_to_shard_;
    }

    /// Evict/load forwarding: dispatch to the shard that owns each list.
    /// Requires setListToShardMapping to have been called and shards to be
    /// IVFEvictLoadInterface (e.g. GpuIndexIVFFlat).
    size_t evictCentroidToCpu(idx_t listId);
    size_t loadCentroidToGpu(idx_t listId);
    std::vector<uint64_t> evictCentroidsToCpu(
            const std::vector<idx_t>& listIds);
    std::vector<uint64_t> loadCentroidsToGpu(
            const std::vector<idx_t>& listIds);
    bool isListOnGpu(idx_t listId) const;
    std::vector<idx_t> getEvictedLists() const;

    /// Return per-list data sizes in bytes (codes + indices) across all
    /// shards. Requires setListToShardMapping to have been called.
    std::vector<size_t> getListDataSizes() const;

    /// Rebalance IVF lists across GPU shards based on activation statistics.
    /// Uses NVLink direct transfer when peer access is available, otherwise
    /// falls back to noCopyEvict evict + CPU load.
    /// NOT thread-safe with concurrent search(). Caller must synchronize.
    CrossGpuRebalanceStats crossGpuRebalance();

    /// Enable CUDA peer access between all shard GPU pairs (for NVLink).
    /// Called automatically during crossGpuRebalance if not yet done.
    void enablePeerAccess();

 private:
    std::vector<int> list_to_shard_;
    bool peerAccessEnabled_ = false;
};

} // namespace faiss
