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

#include <sycl/sycl.hpp>
#include <cassert>

float *allocate_in_another_tu(sycl::queue &);

struct LatePool {
  sycl::queue *q = nullptr;
  float *ptr = nullptr;
  bool completed = false;
  ~LatePool() {
    if (q)
      assert(completed);
    if (ptr)
      sycl::free(ptr, *q);
    delete q;
  }
};
// Construct before the first USM call so the pool outlives local statics.
static LatePool pool;

extern "C" void exercise_pool() {
  pool.q = new sycl::queue(sycl::default_selector_v);
  pool.ptr = allocate_in_another_tu(*pool.q);
  float value = 0;
  pool.q->copy(pool.ptr, &value, 1).wait();
  assert(value == 42.f);
  // No explicit wait. The runtime must drain the worker before this older
  // static pool and the linked mock library are torn down.
  pool.q->submit(
      [](sycl::handler &h) { h.host_task([] { pool.completed = true; }); });
}
