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

#include "kem/usm_core.hpp"
#include "sycl/event.hpp"
#include <array>
#include <algorithm>

namespace paras_gaudi::detail {

struct address {
  uint64_t value;
  bool device;
  bool pinned;
};

inline address resolve(const card &owner, const void *ptr, size_t bytes) {
  if (!ptr && bytes)
    throw std::invalid_argument("Null Gaudi operand");
  auto p = reinterpret_cast<uintptr_t>(ptr);
  std::lock_guard lock(sycl::detail::usm_mutex());
  auto &records = sycl::detail::usm_records();
  auto it = records.upper_bound(p);
  if (it != records.begin()) {
    --it;
    const auto &r = it->second;
    const auto offset = p - it->first;
    if (r.gaudi && (offset < r.bytes || (r.gaudi->hbm && offset == r.bytes))) {
      if (bytes > r.bytes - offset)
        throw std::out_of_range("Gaudi operation exceeds USM allocation");
      if (r.gaudi->owner->module != owner.module)
        throw std::invalid_argument("Gaudi USM belongs to another module");
      if (r.gaudi->hbm)
        return {r.gaudi->hbm + offset, true, false};
      return {p, false, true};
    }
  }
  return {p, false, false};
}

struct recipe;
struct stream : sycl::detail::queue_gpu_state {
  std::shared_ptr<card> owner;
  // Interop callbacks may query or wait on their own queue. The inherited
  // mutex protects only the free event list, including returns on other
  // threads.
  std::recursive_mutex submission_mutex;
  static constexpr size_t event_capacity = 64;
  std::map<std::string, std::shared_ptr<recipe>> recipes;
  struct buffer {
    uint64_t ptr = 0;
    size_t bytes = 0;
  };
  // One workspace and independent staging slots, serialized by the stream.
  std::array<buffer, 6> buffers{};
  void *bounce = nullptr;
  size_t bounce_bytes = 0;

  using base = sycl::detail::queue_gpu_state;
  synStreamHandle handle() const {
    return static_cast<synStreamHandle>(base::stream);
  }

  void init(const sycl::device &dev) {
    std::lock_guard lock(submission_mutex);
    if (handle())
      return;
    free_events.reserve(event_capacity);
    owner = acquire(dev);
    native_device = owner->module;
    synStreamHandle h{};
    check(synStreamCreateGeneric(&h, owner->id, 0), "synStreamCreateGeneric");
    base::stream = h;
    wait_until = [](base &s, unsigned long long seq, void *e) {
      check(synEventSynchronize(static_cast<synEventHandle>(e)),
            "synEventSynchronize");
      s.note_completed(seq);
    };
    is_done = [](base &s, unsigned long long seq, void *e) {
      auto status = synEventQuery(static_cast<synEventHandle>(e));
      if (status == synBusy)
        return false;
      check(status, "synEventQuery");
      s.note_completed(seq);
      return true;
    };
    release_event = [](base &s, void *e) noexcept {
      std::lock_guard lock(s.mtx);
      if (s.free_events.size() < event_capacity)
        s.free_events.push_back(e);
      else
        synEventDestroy(static_cast<synEventHandle>(e));
    };
  }

  synEventHandle take_event() {
    // Synapse stream waits capture the recording at submission. Re-recording
    // after the last SYCL reference is dropped cannot retarget an older wait.
    {
      std::lock_guard lock(mtx);
      if (!free_events.empty()) {
        auto e = free_events.back();
        free_events.pop_back();
        return static_cast<synEventHandle>(e);
      }
    }
    synEventHandle e{};
    check(synEventCreate(&e, owner->id, 0), "synEventCreate");
    return e;
  }

  ~stream() {
    if (!handle())
      return;
    synStreamSynchronize(handle());
    for (auto e : free_events)
      synEventDestroy(static_cast<synEventHandle>(e));
    recipes.clear();
    for (auto &b : buffers)
      if (b.ptr)
        synDeviceFree(owner->id, b.ptr, 0);
    if (bounce)
      synHostFree(owner->id, bounce, 0);
    synStreamDestroy(handle());
  }

  void sync() {
    check(synStreamSynchronize(handle()), "synStreamSynchronize");
    note_completed(submitted.load());
  }

  uint64_t reserve(size_t slot, size_t bytes) {
    if (!bytes)
      return 0;
    auto &b = buffers.at(slot);
    if (bytes > b.bytes) {
      if (b.ptr) {
        sync();
        check(synDeviceFree(owner->id, b.ptr, 0), "synDeviceFree(scratch)");
        b = {};
      }
      check(synDeviceMalloc(owner->id, bytes, 0, 0, &b.ptr),
            "synDeviceMalloc(scratch)");
      b.bytes = bytes;
    }
    return b.ptr;
  }

  template <class Fn>
  static sycl::event enqueue(const std::shared_ptr<stream> &s,
                             const std::vector<sycl::event> &deps, Fn fn) {
    // A foreign device or a host future needs a host wait, outside the lock.
    for (const auto &dep : deps) {
      auto gpu = dep.paras_state()->gpu;
      if (!gpu || gpu->native_device != s->native_device)
        dep.wait();
    }
    std::lock_guard lock(s->submission_mutex);
    for (const auto &dep : deps) {
      auto d = dep.paras_state();
      if (d->gpu && d->gpu != s && d->gpu->native_device == s->native_device)
        check(synStreamWaitEvent(
                  s->handle(), static_cast<synEventHandle>(d->gpu_event.load()),
                  0),
              "synStreamWaitEvent");
    }
    sycl::event result;
    auto native = s->take_event();
    try {
      fn(*s);
      check(synEventRecord(native, s->handle()), "synEventRecord");
    } catch (...) {
      synEventDestroy(native);
      throw;
    }
    result.paras_attach_gpu(s, ++s->submitted, native);
    return result;
  }

  // Pageable memory cannot be submitted to the DMA engine. Only this path
  // blocks, so the bounce buffer can be reused immediately by the next call.
  void copy(address dst, address src, size_t bytes) {
    if (!bytes || (src.value == dst.value && src.device == dst.device))
      return;
    if (!src.device && !dst.device) {
      sync();
      std::memmove(reinterpret_cast<void *>(dst.value),
                   reinterpret_cast<const void *>(src.value), bytes);
      return;
    }
    auto direction =
        src.device ? (dst.device ? DRAM_TO_DRAM : DRAM_TO_HOST) : HOST_TO_DRAM;
    const bool upload = !src.device && !src.pinned;
    const bool download = !dst.device && !dst.pinned;
    if ((upload || download) && bytes > bounce_bytes) {
      if (bounce) {
        check(synHostFree(owner->id, bounce, 0), "synHostFree(staging)");
        bounce = nullptr;
        bounce_bytes = 0;
      }
      check(synHostMalloc(owner->id, bytes, 0, &bounce),
            "synHostMalloc(staging)");
      bounce_bytes = bytes;
    }
    if (upload)
      std::memcpy(bounce, reinterpret_cast<const void *>(src.value), bytes);
    check(synMemCopyAsync(handle(), upload ? uintptr_t(bounce) : src.value,
                          bytes, download ? uintptr_t(bounce) : dst.value,
                          direction),
          "synMemCopyAsync");
    if (upload || download)
      sync();
    if (download)
      std::memcpy(reinterpret_cast<void *>(dst.value), bounce, bytes);
  }

  template <class T> void fill(void *ptr, const T &value, size_t count) {
    static_assert(std::is_trivially_copyable_v<T>);
    if (!count)
      return;
    auto dst = resolve(*owner, ptr, checked_mul(count, sizeof(T)));
    if (!dst.device) {
      sync();
      std::fill_n(static_cast<T *>(ptr), count, value);
    } else if constexpr (sizeof(T) == 1 || sizeof(T) == 2 || sizeof(T) == 4) {
      uint32_t bits = 0;
      std::memcpy(&bits, &value, sizeof(T));
      if constexpr (sizeof(T) == 1)
        check(synMemsetD8Async(dst.value, bits, count, handle()),
              "synMemsetD8Async");
      if constexpr (sizeof(T) == 2)
        check(synMemsetD16Async(dst.value, bits, count, handle()),
              "synMemsetD16Async");
      if constexpr (sizeof(T) == 4)
        check(synMemsetD32Async(dst.value, bits, count, handle()),
              "synMemsetD32Async");
    } else {
      copy(dst, {uintptr_t(&value), false, false}, sizeof(T));
      for (size_t n = 1; n < count;) {
        const auto chunk = std::min(n, count - n);
        copy({dst.value + n * sizeof(T), true, false}, dst, chunk * sizeof(T));
        n += chunk;
      }
    }
  }
};
} // namespace paras_gaudi::detail
