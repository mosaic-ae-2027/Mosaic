// SPDX-FileCopyrightText: Copyright contributors to the kvcached project
// SPDX-License-Identifier: Apache-2.0

#include <fcntl.h>
#include <sys/mman.h>
#include <stdexcept>

#include "constants.hpp"
#include "cuda_utils.hpp"
#include "ftensor.hpp"
#include "page.hpp"

namespace kvcached {

static std::atomic<size_t> g_vaddr_allocated_offset = 0;

static inline generic_ptr_t alloc_virtual_mem(const torch::Device &dev,
                                              size_t size) {
  size_t alignment_2mb = 2 * 1024 * 1024;
  ASSERT(size % alignment_2mb == 0,
         "alloc size not aligned."); // Ensure alignment.

  generic_ptr_t vaddr;
  size_t offset = g_vaddr_allocated_offset.fetch_add(size);
  if (dev.is_cuda()) {
    CHECK_DRV(cuMemAddressReserve(reinterpret_cast<CUdeviceptr *>(&vaddr), size,
                                  alignment_2mb, kStartAddr + offset, 0ULL));
  } else {
    vaddr = mmap(reinterpret_cast<void *>(kStartAddr + offset), size,
                 PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    ASSERT(vaddr != MAP_FAILED, "mmap failed.");
  }
  // LOGE("Allocated virtual memory at %p", vaddr);
  return vaddr;
}

static inline std::unique_ptr<Page> make_unique_page(const torch::Device &dev,
                                                     page_id_t page_id,
                                                     size_t page_size = 0) {
  if (dev.is_cuda()) {
    return std::make_unique<GPUPage>(page_id, dev.index(), page_size);
  } else if (dev.is_cpu()) {
    return std::make_unique<CPUPage>(page_id, page_size);
  }
  ASSERT(false, "Unsupported device type.");
  return nullptr;
}

FTensor::FTensor(const std::string &name, size_t size, torch::Dtype dtype,
                 torch::Device dev, std::shared_ptr<Page> zero_page,
                 size_t page_size)
    : name_(name), vaddr_(nullptr), size_(size),
      page_size_(page_size > 0 ? page_size : kPageSize), dtype_(dtype),
      dev_(dev), zero_page_(zero_page) {
  vaddr_ = alloc_virtual_mem(dev_, size_);
  if (!init_with_zero_()) {
    // init_with_zero_ rolls back every successful page mapping. A failed
    // constructor has no destructor, so release the address reservation here.
    CHECK_DRV(cuMemAddressFree(reinterpret_cast<CUdeviceptr>(vaddr_), size_));
    vaddr_ = nullptr;
    throw std::runtime_error("KV zero-page initialization failed for " + name_ +
                             " on " + dev_.str());
  }

  auto num_elems = static_cast<int64_t>(size / torch::elementSize(dtype_));
  auto options =
      torch::TensorOptions().dtype(dtype_).device(dev_).requires_grad(false);
  try {
    tensor_ =
        torch::from_blob(reinterpret_cast<void *>(vaddr_), {num_elems}, options);
  } catch (...) {
    CHECK_DRV(cuMemUnmap(reinterpret_cast<CUdeviceptr>(vaddr_), size_));
    CHECK_DRV(cuMemAddressFree(reinterpret_cast<CUdeviceptr>(vaddr_), size_));
    vaddr_ = nullptr;
    throw;
  }
}

FTensor::~FTensor() {
  mapping_.clear(); // Free all physical pages directly.
  zero_page_.reset();
  if (vaddr_) {
    CHECK_DRV(cuMemUnmap(reinterpret_cast<CUdeviceptr>(vaddr_), size_));
    CHECK_DRV(cuMemAddressFree(reinterpret_cast<CUdeviceptr>(vaddr_), size_));
  }
}

bool FTensor::map(offset_t offset) {
  assert(offset % page_size_ == 0); // Ensure alignment.

  page_id_t page_id = offset / page_size_;
  if (mapping_.find(page_id) != mapping_.end()) {
    LOGE("Page %ld is already mapped.", page_id);
    return false;
  }

  auto vaddr = reinterpret_cast<generic_ptr_t>(
      reinterpret_cast<uintptr_t>(vaddr_) + offset);
  // Allocate physical memory before replacing the zero-page mapping.  An OOM
  // therefore leaves the virtual address in its original, readable state.
  auto page = make_unique_page(dev_, page_id, page_size_);

  const auto unmap_result =
      cuMemUnmap(reinterpret_cast<CUdeviceptr>(vaddr), page_size_);
  if (unmap_result != CUDA_SUCCESS) {
    LOGE("failed to unmap zero page %ld before mapping", page_id);
    return false;
  }

  if (!page->map(vaddr)) {
    // GPUPage::map removes any incomplete physical mapping before returning.
    // Restore the shared zero page so a failed allocation is observationally
    // atomic to callers.
    if (!zero_page_->map(vaddr)) {
      LOGE("failed to restore zero page %ld after mapping failure", page_id);
    }
    return false;
  }
  mapping_[page_id] = std::move(page);
  return true;
}

bool FTensor::unmap(offset_t offset) {
  assert(offset % page_size_ == 0); // Ensure alignment.

  page_id_t page_id = offset / page_size_;
  if (mapping_.find(page_id) == mapping_.end()) {
    LOGE("Page %ld is not mapped.", page_id);
    return false;
  }

  auto vaddr = reinterpret_cast<generic_ptr_t>(
      reinterpret_cast<uintptr_t>(vaddr_) + offset);
  const auto unmap_result =
      cuMemUnmap(reinterpret_cast<CUdeviceptr>(vaddr), page_size_);
  if (unmap_result != CUDA_SUCCESS) {
    LOGE("failed to unmap physical page %ld", page_id);
    return false;
  }

  // Map the zero page instead to ensure memory integrity.
  if (!map_(zero_page_.get(), offset)) {
    LOGE("failed to restore zero page %ld while unmapping", page_id);
    return false;
  }

  mapping_.erase(page_id);
  return true;
}

bool FTensor::map_(Page *page, offset_t offset, bool set_access) {
  assert(offset % page_size_ == 0); // Ensure alignment.
  assert(page);
  auto vaddr =
      reinterpret_cast<void *>(reinterpret_cast<uintptr_t>(vaddr_) + offset);
  return page->map(vaddr, set_access);
}

bool FTensor::set_access_(generic_ptr_t addr, size_t size) {
  CUmemAccessDesc accessDesc_{
      .location =
          {
              .type = CU_MEM_LOCATION_TYPE_DEVICE,
              .id = dev_.index(),
          },
      .flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
  };
  CHECK_DRV(cuMemSetAccess(reinterpret_cast<CUdeviceptr>(addr), size,
                           &accessDesc_, 1));
  return true;
}

bool FTensor::init_with_zero_() {
  assert(reinterpret_cast<uintptr_t>(vaddr_) % page_size_ ==
         0);                       // Ensure alignment.
  assert(size_ % page_size_ == 0); // Ensure alignment.

  for (size_t offset = 0; offset < size_; offset += page_size_) {
    if (!map_(zero_page_.get(), offset, /* set_access = */ true)) {
      LOGE("KV zero-page initialization failed: tensor=%s device=%d "
           "offset=%zu size=%zu page_size=%zu",
           name_.c_str(), dev_.index(), offset, size_, page_size_);
      // GPUPage::map already removes the failed page. Only the successfully
      // mapped prefix remains; remove it before releasing this VA reservation.
      for (size_t previous = 0; previous < offset; previous += page_size_) {
        auto addr = reinterpret_cast<CUdeviceptr>(vaddr_) + previous;
        CHECK_DRV(cuMemUnmap(addr, page_size_));
      }
      return false;
    }
  }
  return true;
}

} // namespace kvcached
