/**
 * Copyright (c) 2026 Centre for Development of Advanced Computing (C-DAC)
 *
 * This file is part of the ParaS Compiler, a component of the ParaS Ecosystem.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     https://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <synapse_api.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>
#include <sys/mman.h>
#include "sycl/device.hpp"

namespace paras_gaudi::detail {
inline void check(synStatus status, const std::string &what) {
  if (status != synSuccess)
    throw std::runtime_error("ParaS Gaudi: " + what +
                             " failed (Synapse status " +
                             std::to_string(int(status)) + ")");
}

inline size_t checked_mul(size_t a, size_t b) {
  if (b && a > SIZE_MAX / b)
    throw std::length_error("Gaudi byte count overflow");
  return a * b;
}

struct card {
  synDeviceId id{};
  int module;

  explicit card(int module) : module(module) {
    check(synDeviceAcquireByModuleId(&id, module),
          "synDeviceAcquireByModuleId(" + std::to_string(module) + ")");
  }
  ~card() { synDeviceRelease(id); }
  card(const card &) = delete;
};

inline std::shared_ptr<card> acquire(const sycl::device &dev) {
  if (dev.get_backend() != sycl::backend::gaudi)
    throw std::invalid_argument("Expected a Gaudi queue or device");
  // Keep the registry alive for extension destructors. The last allocation or
  // stream releases its card. Synapse itself may be shared with other clients.
  static auto *lock = new std::mutex;
  static auto *cards = new std::map<int, std::weak_ptr<card>>;
  std::lock_guard guard(*lock);
  static const bool initialized = [] {
    auto status = synInitialize();
    if (status != synAlreadyInitialized)
      check(status, "synInitialize");
    uint32_t count = 0;
    if (synTPCLibraryGetVersionSize(&count) == synSuccess && count) {
      std::vector<const char *> names(count);
      std::vector<uint32_t> versions(count);
      if (synTPCLibraryGetVersions(names.data(), versions.data()) == synSuccess)
        for (auto name : names)
          if (name && std::strstr(name, "libtpc_kernels"))
            return true;
    }
    std::fputs("ParaS Gaudi: TPC PerfLib not detected. Set "
               "GC_KERNEL_PATH=/usr/lib/habanalabs/libtpc_kernels.so before "
               "startup.\n",
               stderr);
    return true;
  }();
  (void)initialized;
  const int module = dev.get_native_id();
  auto &slot = (*cards)[module];
  auto result = slot.lock();
  if (!result)
    slot = result = std::make_shared<card>(module);
  return result;
}

// HBM virtual addresses can overlap across modules and with host addresses.
// Reserve a unique inaccessible USM address range without committing host RAM.
// The actual HBM address, including the byte offset, goes directly to Synapse.
struct allocation {
  std::shared_ptr<card> owner;
  void *base = nullptr;
  size_t capacity;
  uint64_t raw_hbm = 0;
  uint64_t hbm = 0;

  allocation(const sycl::device &dev, bool device, size_t bytes, size_t mask)
      : owner(acquire(dev)), capacity(bytes) {
    if (device) {
      base =
          mmap(nullptr, bytes, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      if (base == MAP_FAILED)
        throw std::bad_alloc();
      if (synDeviceMalloc(owner->id, bytes, 0, 0, &raw_hbm) != synSuccess) {
        munmap(base, bytes);
        throw std::bad_alloc();
      }
      hbm = (raw_hbm + mask) & ~mask;
    } else if (synHostMalloc(owner->id, bytes, 0, &base) != synSuccess)
      throw std::bad_alloc();
  }
  allocation(const allocation &) = delete;
  ~allocation() {
    if (hbm) {
      synDeviceFree(owner->id, raw_hbm, 0);
      munmap(base, capacity);
    } else {
      synHostFree(owner->id, base, 0);
    }
  }
};
} // namespace paras_gaudi::detail
