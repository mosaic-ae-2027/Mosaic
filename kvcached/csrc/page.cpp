// SPDX-FileCopyrightText: Copyright contributors to the kvcached project
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

#include "constants.hpp"
#include "cuda_utils.hpp"
#include "page.hpp"

namespace kvcached {

namespace {

std::string cuda_driver_error(CUresult result) {
  const char *message = nullptr;
  (void)cuGetErrorString(result, &message);
  return message == nullptr ? "unknown CUDA driver error" : message;
}

} // namespace

GPUPage::GPUPage(page_id_t page_id, int dev_idx, size_t page_size)
    : page_id_(page_id), dev_(dev_idx),
      page_size_(page_size > 0 ? page_size : kPageSize), handle_(0) {
  // CHECK_DRV(cuCtxGetDevice(&dev_));

  CUmemAllocationProp prop = {
      .type = CU_MEM_ALLOCATION_TYPE_PINNED,
      .location =
          {
              .type = CU_MEM_LOCATION_TYPE_DEVICE,
              .id = dev_,
          },
  };
  const auto result = cuMemCreate(&handle_, page_size_, &prop, 0);
  if (result != CUDA_SUCCESS) {
    throw std::runtime_error("cuMemCreate failed: " +
                             cuda_driver_error(result));
  }
}

GPUPage::~GPUPage() {
  if (handle_ == 0)
    return;
  const auto result = cuMemRelease(handle_);
  if (result != CUDA_SUCCESS) {
    LOGE("cuMemRelease failed for page %ld: %s", page_id_,
         cuda_driver_error(result).c_str());
  }
}

bool GPUPage::map(generic_ptr_t vaddr, bool set_access) {
  CUmemAccessDesc accessDesc_{
      .location =
          {
              .type = CU_MEM_LOCATION_TYPE_DEVICE,
              .id = dev_,
          },
      .flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE,
  };
  auto result = cuMemMap(reinterpret_cast<CUdeviceptr>(vaddr), page_size_, 0,
                         handle_, 0);
  if (result != CUDA_SUCCESS) {
    LOGE("cuMemMap failed for page %ld: %s", page_id_,
         cuda_driver_error(result).c_str());
    return false;
  }
  if (set_access) {
    result = cuMemSetAccess(reinterpret_cast<CUdeviceptr>(vaddr), page_size_,
                            &accessDesc_, 1);
    if (result != CUDA_SUCCESS) {
      LOGE("cuMemSetAccess failed for page %ld: %s", page_id_,
           cuda_driver_error(result).c_str());
      const auto unmap_result =
          cuMemUnmap(reinterpret_cast<CUdeviceptr>(vaddr), page_size_);
      if (unmap_result != CUDA_SUCCESS) {
        LOGE("rollback cuMemUnmap failed for page %ld: %s", page_id_,
             cuda_driver_error(unmap_result).c_str());
      }
      return false;
    }
  }
  return true;
}

// TODO: finish CPUPage impl.
CPUPage::CPUPage(page_id_t page_id, size_t page_size)
    : page_id_(page_id), page_size_(page_size > 0 ? page_size : kPageSize),
      mapped_addr_(nullptr) {}

CPUPage::~CPUPage() {}

bool CPUPage::map(void *vaddr, bool set_access) {
  mapped_addr_ = vaddr;
  return true;
}

} // namespace kvcached
