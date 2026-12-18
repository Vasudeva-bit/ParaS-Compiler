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

#include "kem_gaudi/registry.hpp"
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <list>
#include <thread>
#include <stdexcept>

namespace paras_gaudi::detail {
registry &registry_v2(registry_abi) {
  // Extension memory pools may call free after static destruction has begun.
  static auto *state = new registry;
  return *state;
}
namespace {
// A busy stream owns one FIFO. Reuse idle workers across streams, but never
// put two independent streams behind the same blocked user callback.
class workers {
  struct job {
    void *data;
    void (*run)(void *) noexcept;
  };
  struct lane {
    const void *key = nullptr;
    std::deque<job> jobs;
    std::condition_variable ready;
    std::thread thread;
  };
  std::mutex mutex;
  std::list<lane> lanes;
  bool stopping = false;

  void drain(lane &w) {
    std::unique_lock lock(mutex);
    for (;;) {
      w.ready.wait(lock, [&] { return stopping || !w.jobs.empty(); });
      if (w.jobs.empty())
        return;
      auto next = w.jobs.front();
      w.jobs.pop_front();
      lock.unlock();
      next.run(next.data);
      lock.lock();
      if (w.jobs.empty())
        w.key = nullptr;
    }
  }

public:
  void post(const void *key, job next) {
    std::lock_guard lock(mutex);
    if (stopping)
      throw std::runtime_error("Gaudi workers stopping");
    lane *chosen = nullptr;
    for (auto &w : lanes) {
      if (w.key == key) {
        chosen = &w;
        break;
      }
      if (!w.key)
        chosen = &w;
    }
    if (!chosen) {
      chosen = &lanes.emplace_back();
      try {
        chosen->thread = std::thread([this, chosen] { drain(*chosen); });
      } catch (...) {
        lanes.pop_back();
        throw;
      }
    }
    chosen->jobs.push_back(next);
    chosen->key = key;
    chosen->ready.notify_one();
  }

  void shutdown() {
    {
      std::lock_guard lock(mutex);
      stopping = true;
      for (auto &w : lanes)
        w.ready.notify_one();
    }
    for (auto &w : lanes)
      w.thread.join();
  }
};
} // namespace

extern "C" bool paras_gaudi_post(const void *stream, void *job,
                                 void (*run)(void *) noexcept) noexcept {
  try {
    // A later extension destructor can still call post. Leave the stopped
    // pool reachable so that such submissions fail without touching dead locks.
    static auto *pool = new workers;
    static const int registered = std::atexit([] { pool->shutdown(); });
    if (registered != 0)
      return false;
    pool->post(stream, {job, run});
    return true;
  } catch (...) {
    return false;
  }
}
} // namespace paras_gaudi::detail
