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

// Compile coverage for the kernel-properties wrapper, mixed precision,
// named kernels, captured offsets and handler-local variables.
void precision(sycl::queue &q, float *x, sycl::half *a, sycl::half *b,
               paras_gaudi::bfloat16 *u, paras_gaudi::bfloat16 *v,
               size_t count) {
  q.parallel_for(count,
                 [=](sycl::id<1> i) { a[i] = static_cast<sycl::half>(x[i]); });
  q.parallel_for(count, [=](sycl::id<1> i) { a[i] = a[i] + b[i]; });
  q.parallel_for(count,
                 [=](sycl::id<1> i) { x[i] = static_cast<float>(b[i]); });
  q.parallel_for(count, [=](sycl::id<1> i) { u[i] = u[i] * v[i]; });
  sycl::range<3> dims{1, 1, count};
  q.submit([&](sycl::handler &h) {
    auto ptr = x + 1;
    h.parallel_for<class ThreeD>(dims, [data = ptr](sycl::item<3> i) {
      data[i.get_linear_id()] = sycl::sqrt(data[i.get_linear_id()]);
    });
  });
}

float *allocate_in_another_tu(sycl::queue &q) {
  auto p = sycl::malloc_device<float>(1, q);
  q.fill(p, 42.f, 1);
  return p;
}

// Both concrete instantiations refer to one lambda in the source file.
template <class T>
void add_template(sycl::queue &q, const T *a, const T *b, T *dst) {
  q.submit([&](sycl::handler &h) {
    h.parallel_for(16, [=](sycl::id<1> i) { dst[i] = a[i] + b[i]; });
  });
}
template void add_template<float>(sycl::queue &, const float *, const float *,
                                  float *);
template void add_template<sycl::half>(sycl::queue &, const sycl::half *,
                                       const sycl::half *, sycl::half *);
