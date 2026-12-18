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
#include <optional>
#include <utility>
#include <algorithm>

namespace paras_gaudi::detail {

struct address {
  uint64_t value;
  bool device;
  bool pinned;
};

inline address resolve(const card &owner, const void *ptr, size_t bytes,
                       const std::shared_ptr<fence> &use = {}) {
  if (!ptr && bytes)
    throw std::invalid_argument("Null Gaudi operand");
  auto p = reinterpret_cast<uintptr_t>(ptr);
  std::lock_guard lock(sycl::detail::usm_mutex());
  auto &records = sycl::detail::usm_records();
  auto it = records.upper_bound(p);
  // Aligned device tokens can have inaccessible padding on both sides.
  if (it != records.end()) {
    auto &next = it->second;
    if (next.gaudi && next.gaudi->is_device &&
        (p >= uintptr_t(next.base) || bytes > uintptr_t(next.base) - p))
      throw std::out_of_range("Gaudi operation overlaps device reservation");
  }
  if (it != records.begin()) {
    --it;
    const auto &r = it->second;
    const auto offset = p - it->first;
    if (r.gaudi &&
        (offset < r.bytes ||
         (r.gaudi->is_device &&
          (offset == r.bytes || p - uintptr_t(r.base) < r.gaudi->capacity)))) {
      if (offset > r.bytes || bytes > r.bytes - offset)
        throw std::out_of_range("Gaudi operation exceeds USM allocation");
      if (r.gaudi->owner->module != owner.module)
        throw std::invalid_argument("Gaudi USM belongs to another module");
      auto &storage = *r.gaudi;
      if (storage.releasing || storage.quarantined)
        throw std::logic_error("Gaudi USM unavailable pending successful free");
      if (use) {
        auto key = use->queue.lock().get();
        if (!storage.uses.contains(key))
          std::erase_if(storage.uses, [](const auto &entry) {
            return entry.second->retired->load();
          });
        storage.uses[key] = use;
      } else {
        storage.exported = true;
      }
      if (r.gaudi->is_device)
        return {r.gaudi->hbm + offset, true, false};
      return {p, false, true};
    }
  }
  return {p, false, false};
}

struct recipe;
struct stream : sycl::detail::queue_gpu_state {
  std::shared_ptr<card> owner;
  std::shared_ptr<fence> current;
  // A retired stream cannot have outstanding references to user storage.
  std::shared_ptr<std::atomic<bool>> retired =
      std::make_shared<std::atomic<bool>>(false);
  bool needs_recovery = false;
  address operand(const void *p, size_t bytes) const {
    return resolve(*owner, p, bytes, current);
  }
  // Interop callbacks may query or wait on their own queue. The inherited
  // mutex protects only the free event list, including returns on other
  // threads.
  std::recursive_mutex submission_mutex;
  std::shared_future<void> host_tail;
  std::thread::id host_thread;

  // Order subsequent device commands after a host task without holding the
  // submission lock across user code. The callback can query its own queue.
  auto lock_ready() {
    std::unique_lock lock(submission_mutex);
    while (host_thread != std::this_thread::get_id() && host_tail.valid() &&
           host_tail.wait_for(std::chrono::seconds(0)) !=
               std::future_status::ready) {
      auto pending = host_tail;
      lock.unlock();
      pending.wait();
      lock.lock();
    }
    return lock;
  }

  // A queued command has not yet recorded its native event. Reject premature
  // frees in this interval rather than resolving a stale token as host RAM.
  struct pending_uses {
    std::vector<std::shared_ptr<allocation>> allocations;
    void pin(std::initializer_list<const void *> operands) {
      std::lock_guard lock(sycl::detail::usm_mutex());
      auto &records = sycl::detail::usm_records();
      for (auto ptr : operands) {
        if (!ptr)
          continue;
        auto p = uintptr_t(ptr);
        auto it = records.upper_bound(p);
        if (it == records.begin())
          continue;
        --it;
        auto &r = it->second;
        if (!r.gaudi || p - it->first >= r.bytes)
          continue;
        if (r.gaudi->releasing || r.gaudi->quarantined)
          throw std::logic_error(
              "Gaudi USM unavailable pending successful free");
        allocations.push_back(r.gaudi);
        ++r.gaudi->pending;
      }
    }
    ~pending_uses() {
      for (auto &a : allocations)
        --a->pending;
    }
  };

  template <class Fn>
  static sycl::event host_task(std::shared_ptr<stream> s,
                               const std::vector<sycl::event> &deps, Fn fn,
                               bool deferred_native = false) {
    std::promise<void> done;
    auto future = done.get_future().share();
    auto result = sycl::event::paras_async(future, deps);
    std::lock_guard lock(s->submission_mutex);
    auto work = [s, deferred_native, state = result.paras_state(),
                 fn = std::optional<Fn>(std::move(fn))]() mutable {
      try {
        {
          std::lock_guard lock(s->submission_mutex);
          s->host_thread = std::this_thread::get_id();
        }
        sycl::event::wait(state->deps);
        if (!deferred_native) {
          std::lock_guard lock(s->submission_mutex);
          s->sync();
        }
        state->prof_start.store(sycl::event::paras_now_ns());
        (*fn)(*s);
      } catch (...) {
        state->error = std::current_exception();
      }
      {
        std::lock_guard lock(s->submission_mutex);
        // Interop may enqueue arbitrary native work. A deferred command
        // already waited for its own recording on this stream.
        try {
          if (!deferred_native || state->error)
            s->sync();
        } catch (...) {
          if (!state->error)
            state->error = std::current_exception();
        }
      }
      // Capture destructors may query this queue too.
      fn.reset();
      {
        std::lock_guard lock(s->submission_mutex);
        s->host_thread = {};
      }
      state->prof_end.store(sycl::event::paras_now_ns());
    };
    // Drop captured operands, user closures and stream references before
    // publishing completion to consumers or extension teardown code.
    struct Job {
      decltype(work) run;
      std::promise<void> done;
    };
    auto job = std::make_unique<Job>(std::move(work), std::move(done));
    if (!paras_gaudi_post(s.get(), job.get(), [](void *data) noexcept {
          std::unique_ptr<Job> owned(static_cast<Job *>(data));
          auto ready = std::move(owned->done);
          owned->run();
          owned.reset();
          ready.set_value();
        }))
      throw std::runtime_error("Cannot schedule Gaudi host task");
    job.release();
    s->host_tail = future;
    return result;
  }
  static constexpr size_t event_capacity = 64;
  std::map<std::string, std::shared_ptr<recipe>> recipes;
  uint64_t recipe_clock = 0;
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

  static std::shared_ptr<stream> create() {
    return std::shared_ptr<stream>(new stream, [](stream *s) noexcept {
      if (s->handle() && synStreamSynchronize(s->handle()) != synSuccess &&
          synDeviceSynchronize(s->owner->id) != synSuccess) {
        // No safe point to destroy in-flight recipes, scratch or the device.
        // A persistent hardware failure requires process teardown.
        std::fprintf(stderr,
                     "ParaS Gaudi: cannot drain module %d on shutdown, "
                     "retaining stream resources\n",
                     s->owner->module);
        return;
      }
      delete s;
    });
  }

  ~stream() {
    if (!handle())
      return;
    retired->store(true);
    for (auto e : free_events)
      synEventDestroy(static_cast<synEventHandle>(e));
    recipes.clear();
    for (auto &b : buffers)
      if (b.bytes)
        synDeviceFree(owner->id, b.ptr, 0);
    if (bounce)
      synHostFree(owner->id, bounce, 0);
    synStreamDestroy(handle());
  }

  void sync() {
    auto status = synStreamSynchronize(handle());
    needs_recovery = status != synSuccess;
    check(status, "synStreamSynchronize");
    note_completed(submitted.load());
  }

  uint64_t reserve(size_t slot, size_t bytes) {
    if (!bytes)
      return 0;
    auto &b = buffers.at(slot);
    if (bytes > b.bytes) {
      if (b.bytes) {
        sync();
        check(synDeviceFree(owner->id, b.ptr, 0), "synDeviceFree(scratch)");
        b = {};
      }
      uint64_t ptr{};
      check(synDeviceMalloc(owner->id, bytes, 0, 0, &ptr),
            "synDeviceMalloc(scratch)");
      b = {ptr, bytes};
    }
    return b.ptr;
  }

  template <class Fn>
  static sycl::event enqueue(const std::shared_ptr<stream> &s,
                             const std::vector<sycl::event> &deps, Fn fn,
                             std::initializer_list<const void *> operands) {
    // Only defer value-owned commands. Native interop callbacks can borrow
    // caller state and must be invoked before returning to the caller.
    if (operands.size()) {
      std::lock_guard lock(s->submission_mutex);
      const auto pending = [](const auto &f) {
        return f.valid() &&
               f.wait_for(std::chrono::seconds(0)) != std::future_status::ready;
      };
      if (s->host_thread != std::this_thread::get_id() &&
          (pending(s->host_tail) ||
           std::any_of(deps.begin(), deps.end(), [&](const auto &d) {
             return pending(d.paras_state()->done);
           }))) {
        auto pins = std::make_unique<pending_uses>();
        pins->pin(operands);
        return host_task(
            s, deps,
            [s, fn = std::move(fn), pins = std::move(pins)](stream &) mutable {
              enqueue_now(s, {}, fn).wait();
            },
            true);
      }
    }
    return enqueue_now(s, deps, fn);
  }

  template <class Fn>
  static sycl::event enqueue_now(const std::shared_ptr<stream> &s,
                                 const std::vector<sycl::event> &deps, Fn &fn) {
    // A foreign device or a host future needs a host wait, outside the lock.
    for (const auto &dep : deps) {
      auto gpu = dep.paras_state()->gpu;
      if (!gpu || gpu->native_device != s->native_device)
        dep.wait();
    }
    auto lock = s->lock_ready();
    if (s->needs_recovery)
      s->sync();
    for (const auto &dep : deps) {
      auto d = dep.paras_state();
      if (d->gpu && d->gpu != s && d->gpu->native_device == s->native_device)
        check(synStreamWaitEvent(
                  s->handle(), static_cast<synEventHandle>(d->gpu_event.load()),
                  0),
              "synStreamWaitEvent");
    }
    sycl::event result;
    auto use = std::make_shared<fence>();
    use->owner = s->owner;
    use->queue = s;
    use->retired = s->retired;
    use->native = s->take_event();
    auto previous = std::exchange(s->current, use);
    try {
      fn(*s);
      check(synEventRecord(use->native, s->handle()), "synEventRecord");
    } catch (...) {
      // Work may already have reached Synapse. An unrecorded event cannot
      // establish completion. Preserve the original error and fence recovery.
      s->current = previous;
      s->needs_recovery = synStreamSynchronize(s->handle()) != synSuccess;
      use->state =
          s->needs_recovery ? fence::phase::uncertain : fence::phase::drained;
      throw;
    }
    s->current = previous;
    use->sequence = ++s->submitted;
    use->state = fence::phase::recorded;
    result.paras_state()->native_owner = use;
    result.paras_attach_gpu(s, use->sequence, use->native);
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
      void *ptr{};
      check(synHostMalloc(owner->id, bytes, 0, &ptr), "synHostMalloc(staging)");
      bounce = ptr;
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
    auto dst = operand(ptr, checked_mul(count, sizeof(T)));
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
