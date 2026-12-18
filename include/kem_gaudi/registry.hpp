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

// This interface is also built into DeviceDiscoveryModule without the SDK.
#include "sycl/device.hpp"
#include "sycl/usm_alloc.hpp"
#include <map>
#include <memory>
#include <mutex>

namespace paras_gaudi::detail {
struct card;
struct allocation;
struct usm_record {
  void *base;
  size_t bytes;
  sycl::usm::alloc kind;
  sycl::device dev;
  std::shared_ptr<allocation> gaudi{};
};

struct registry {
  std::mutex usm_mutex;
  std::map<uintptr_t, usm_record> records;
  std::mutex device_mutex;
  std::once_flag initialized;
  std::map<int, std::weak_ptr<card>> cards;
  std::map<int, std::shared_ptr<card>> borrowed;
};

// Include the standard library namespace, string ABI, debug containers and
// shared layouts in the imported symbol. Incompatible builds must not bind
// silently. The rest of ParaS still requires a compatible C++ toolchain.
template <class String, class Map, size_t... Sizes> struct abi_tag {};
using registry_abi = abi_tag<std::string, std::map<int, int>, sizeof(registry),
                             sizeof(usm_record), sizeof(sycl::device),
                             sizeof(std::mutex), sizeof(std::once_flag)>;
__attribute__((visibility("default"))) registry &registry_v2(registry_abi = {});

// Ownership of the opaque job passes to the runtime only on success.
extern "C" __attribute__((visibility("default"))) bool
paras_gaudi_post(const void *stream, void *job,
                 void (*run)(void *) noexcept) noexcept;
} // namespace paras_gaudi::detail
