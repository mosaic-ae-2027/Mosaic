// @lint-ignore-every LICENSELINT
/**
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>

namespace faiss {
namespace gpu {

/// Commands that can be sent via shared memory to control the preallocated
/// memory pool.
enum class ResizeCommand : uint32_t {
    Nop = 0,       /// No operation
    ExpandTo = 1,  /// Expand pool to at least `targetSizeBytes`
    ShrinkTo = 2,  /// Shrink pool down to (but not below usage) `targetSizeBytes`
    Query = 3,     /// Query current pool state
    ExpandBy = 4   /// Expand pool by `deltaBytes`
};

/// Status of a resize operation.
enum class ResizeStatus : uint32_t {
    Pending = 0,  /// Operation not yet processed
    Success = 1,  /// Operation completed successfully
    Failed = 2,   /// Operation failed
    Partial = 3   /// Partial success (e.g., shrink couldn't fully reach target)
};

/// Shared-memory control block layout for IPC communication.
///
/// This structure is intentionally POD and has a fixed layout that is mirrored
/// on the client side (e.g., Python) using `struct` with the following format:
///
///     CTRL_FORMAT = "=IIIIiiqqqq256s"
///
/// Memory layout (total 312 bytes):
///   Offset  Size  Field
///   ------  ----  -----
///      0      4   version (uint32_t)
///      4      4   command (uint32_t, ResizeCommand)
///      8      4   status (uint32_t, ResizeStatus)
///     12      4   reserved (uint32_t, padding)
///     16      4   deviceId (int32_t)
///     20      4   reserved2 (int32_t, padding)
///     24      8   targetSizeBytes (int64_t)
///     32      8   deltaBytes (int64_t)
///     40      8   actualSizeBytes (int64_t)
///     48      8   availableBytes (int64_t)
///     56    256   errorMsg (char[256])
///
/// Protocol:
///   1. Client increments `version` and sets `command` + parameters
///   2. Server detects version change, processes command
///   3. Server updates `status`, `actualSizeBytes`, `availableBytes`, `errorMsg`
///   4. Server clears `command` to Nop to signal completion
///   5. Client polls until `command == Nop`, then reads response
///
/// Shared memory path convention: /faiss_gpu_pool_ctrl_{device_id}
///   e.g., GPU 0 uses /faiss_gpu_pool_ctrl_0
struct ShmControlBlock {
    /// Version number, incremented by client for each new command
    uint32_t version;

    /// Command to execute (ResizeCommand enum)
    uint32_t command;

    /// Status of last operation (ResizeStatus enum)
    uint32_t status;

    /// Reserved for alignment (unused)
    uint32_t reserved;

    /// Target GPU device ID
    int32_t deviceId;

    /// Reserved for alignment (unused)
    int32_t reserved2;

    /// Target size in bytes for ExpandTo/ShrinkTo commands
    int64_t targetSizeBytes;

    /// Delta size in bytes for ExpandBy command
    int64_t deltaBytes;

    /// Actual pool size after operation (response field)
    int64_t actualSizeBytes;

    /// Available (free) bytes in pool (response field)
    int64_t availableBytes;

    /// Error message if operation failed (null-terminated)
    char errorMsg[256];

    /// Initialize control block to default state
    void init(int device) {
        std::memset(this, 0, sizeof(ShmControlBlock));
        deviceId = device;
    }

    /// Set error message safely (ensures null-termination)
    void setErrorMsg(const char* msg) {
        if (msg) {
            std::strncpy(errorMsg, msg, sizeof(errorMsg) - 1);
            errorMsg[sizeof(errorMsg) - 1] = '\0';
        } else {
            errorMsg[0] = '\0';
        }
    }

    /// Set error message from std::string
    void setErrorMsg(const std::string& msg) {
        setErrorMsg(msg.c_str());
    }

    /// Clear error message
    void clearErrorMsg() {
        errorMsg[0] = '\0';
    }
};

// Verify struct size matches expected layout (312 bytes)
static_assert(sizeof(ShmControlBlock) == 312,
              "ShmControlBlock size mismatch - check alignment");

// Verify field offsets match expected layout
static_assert(offsetof(ShmControlBlock, version) == 0, "version offset mismatch");
static_assert(offsetof(ShmControlBlock, command) == 4, "command offset mismatch");
static_assert(offsetof(ShmControlBlock, status) == 8, "status offset mismatch");
static_assert(offsetof(ShmControlBlock, reserved) == 12, "reserved offset mismatch");
static_assert(offsetof(ShmControlBlock, deviceId) == 16, "deviceId offset mismatch");
static_assert(offsetof(ShmControlBlock, reserved2) == 20, "reserved2 offset mismatch");
static_assert(offsetof(ShmControlBlock, targetSizeBytes) == 24, "targetSizeBytes offset mismatch");
static_assert(offsetof(ShmControlBlock, deltaBytes) == 32, "deltaBytes offset mismatch");
static_assert(offsetof(ShmControlBlock, actualSizeBytes) == 40, "actualSizeBytes offset mismatch");
static_assert(offsetof(ShmControlBlock, availableBytes) == 48, "availableBytes offset mismatch");
static_assert(offsetof(ShmControlBlock, errorMsg) == 56, "errorMsg offset mismatch");

// NOTE: MemInfoBlock: Infuma-facing budget/usage SHM interface.
// Base layout matches infuma MEM_INFO_FIELDS protocol contract: 3 x int64 = 24 bytes.
// Field ownership: Infuma writes total_size (elastic budget); FAISS writes used_size/prealloc_size.
// Cross-process visibility: x86-64 MAP_SHARED guarantees cache-coherent stores;
// plain int64_t + compiler fence matches existing ShmControlBlock pattern.
//
// NOTE: Budget semantic unification (2025-05):
//   total_size   = elastic_budget only (Infuma writes, does NOT include fixed overhead).
//                  Infuma's budget is the pool capacity Faiss can dynamically expand/shrink.
//   fixed_size   = temp_mem + pinned oversized lists + persistent non-IVF device data.
//                  FAISS updates it as persistent allocations change; it is not
//                  subject to elastic budget rebalancing.
//   upper_bound_size = elastic MUB only (FAISS writes, does NOT include fixed).
//
// Utilization = (used_size + fixed_size) / (total_size + fixed_size)
//
// Faiss-specific extension starts at offset 24. These fields are a Faiss-specific
// superset of the cross-component MEM_INFO_FIELDS contract (which stays at 3 fields /
// 24 bytes — kvcached need not track these fields). Infuma's FaissConnector reads
// these for budget clamping and utilization reporting.
// upper_bound_size is published as 0 until the engine calls _publish_expand_upper_bound
// (INV-MUB-4: 0 == "not yet published").
struct MemInfoBlock {
    int64_t total_size;          // Offset 0:  Infuma-owned elastic budget (bytes, pool-only)
    int64_t used_size;           // Offset 8:  FAISS-owned pool usage (bytes)
    int64_t prealloc_size;       // Offset 16: FAISS-owned free-in-pool (bytes)
    int64_t upper_bound_size;    // Offset 24: FAISS-owned elastic expand upper bound (pool-only)
    int64_t fixed_size;          // Offset 32: FAISS-owned non-elastic device overhead
    int64_t pinned_size;         // Offset 40: FAISS-owned pinned oversized lists subset
    int64_t utilization_hint;    // Offset 48: FAISS-owned: (used+fixed)/(total+fixed)*10000
    // Component-neutral feasible budget domain.  These fields describe only
    // bytes; IVF list identities and placement policy remain private to Faiss.
    int64_t domain_min_size;     // Offset 56: smallest elastic pool target
    int64_t domain_max_size;     // Offset 64: largest useful elastic target
    int64_t domain_quantum_size; // Offset 72: native pool allocation quantum

    void init(
            int64_t elasticBudget,
            int64_t fixedBytes,
            int64_t pinnedBytes,
            int64_t quantumBytes) {
        total_size = elasticBudget;
        used_size = 0;
        prealloc_size = std::max<int64_t>(0, elasticBudget);
        upper_bound_size = 0;  // 0 == "not yet published"
        fixed_size = fixedBytes;
        pinned_size = pinnedBytes;
        utilization_hint = 0;
        // The chunked pool cannot converge below one native allocation
        // quantum: even after all evictable IVF lists move to CPU, allocator
        // scratch/metadata may keep a partial chunk live.  Publishing zero
        // creates an action-domain point that has no strong terminal.
        domain_min_size = std::max<int64_t>(1, quantumBytes);
        domain_max_size = 0;  // 0 == useful upper bound not yet published
        domain_quantum_size = std::max<int64_t>(1, quantumBytes);
        std::atomic_thread_fence(std::memory_order_release);
    }
};

static_assert(sizeof(MemInfoBlock) == 80, "MemInfoBlock must be exactly 80 bytes");
static_assert(
        offsetof(MemInfoBlock, total_size) == 0,
        "total_size offset mismatch");
static_assert(
        offsetof(MemInfoBlock, used_size) == 8,
        "used_size offset mismatch");
static_assert(
        offsetof(MemInfoBlock, prealloc_size) == 16,
        "prealloc_size offset mismatch");
static_assert(
    offsetof(MemInfoBlock, upper_bound_size) == 24,
    "upper_bound_size offset mismatch");
static_assert(
    offsetof(MemInfoBlock, fixed_size) == 32,
    "fixed_size offset mismatch");
static_assert(
    offsetof(MemInfoBlock, pinned_size) == 40,
    "pinned_size offset mismatch");
static_assert(
        offsetof(MemInfoBlock, utilization_hint) == 48,
        "utilization_hint offset mismatch");
static_assert(
        offsetof(MemInfoBlock, domain_min_size) == 56,
        "domain_min_size offset mismatch");
static_assert(
        offsetof(MemInfoBlock, domain_max_size) == 64,
        "domain_max_size offset mismatch");
static_assert(
        offsetof(MemInfoBlock, domain_quantum_size) == 72,
        "domain_quantum_size offset mismatch");

/// Shared memory name prefix for GPU pool MemInfo (Infuma budget interface)
constexpr const char* kMemInfoShmNamePrefix = "/faiss_gpu_pool_meminfo_";

/// Generate MemInfo shared memory name for a specific device
inline std::string getMemInfoShmName(int deviceId) {
    return std::string(kMemInfoShmNamePrefix) + std::to_string(deviceId);
}

/// Result of a resize/query operation on the pool.
/// Used internally on the server side (not shared via IPC).
struct ResizeResult {
    ResizeStatus status;
    size_t actualSize;
    size_t availableSize;
    std::string errorMsg;

    ResizeResult()
            : status(ResizeStatus::Pending),
              actualSize(0),
              availableSize(0),
              errorMsg() {}

    ResizeResult(
            ResizeStatus s,
            size_t actual,
            size_t available,
            const std::string& err = "")
            : status(s),
              actualSize(actual),
              availableSize(available),
              errorMsg(err) {}

    /// Check if operation was successful
    bool isSuccess() const {
        return status == ResizeStatus::Success;
    }

    /// Check if operation partially succeeded (for shrink operations)
    bool isPartial() const {
        return status == ResizeStatus::Partial;
    }

    /// Check if operation failed
    bool isFailed() const {
        return status == ResizeStatus::Failed;
    }
};

/// Shared memory name prefix for GPU pool control
constexpr const char* kShmNamePrefix = "/faiss_gpu_pool_ctrl_";

/// Generate shared memory name for a specific device
inline std::string getShmName(int deviceId) {
    return std::string(kShmNamePrefix) + std::to_string(deviceId);
}

} // namespace gpu
} // namespace faiss
