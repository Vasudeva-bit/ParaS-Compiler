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

int main() {
  sycl::queue q;
  auto *a = sycl::malloc_shared<float>(5, q);
  auto *b = sycl::malloc_shared<float>(5, q);
  auto *c = sycl::malloc_shared<float>(5, q);
  q.fill(a, 2.f, 5);
  q.fill(b, 3.f, 5);
  q.parallel_for(4, [=](sycl::id<1> i) { c[i] = a[i] + b[i] * a[i]; });
  q.wait();
  assert(c[3] == 8);
  q.parallel_for(4, [=](sycl::id<1> i) { c[i] = a[i] + (i[0] + 1) * b[i]; });
  assert(c[3] == 14);
  q.parallel_for(4, [=](sycl::id<1> i) { c[i + 1] = a[i] + b[i]; });
  assert(c[4] == 5);
  q.single_task([=] { a[0] = 12; });
  assert(a[0] == 12);
  auto p = sycl::malloc_device<float>(4, q);
  bool rejected = false;
  try {
    q.parallel_for(4, [=](sycl::id<1> i) { p[i] = a[i] + 1; });
  } catch (const std::runtime_error &) {
    rejected = true;
  }
  assert(rejected);
  for (auto ptr : {p, a, b, c})
    sycl::free(ptr, q);
}
