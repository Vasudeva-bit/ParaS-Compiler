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

// Only these two C entry points are exported by the hidden-visibility DSO.
extern "C" __attribute__((visibility("default"))) float *provider_allocate() {
  sycl::queue q;
  auto ptr = sycl::malloc_device<float>(4, q);
  q.fill(ptr, 21.f, 4);
  return ptr;
}

extern "C" __attribute__((visibility("default"))) void
provider_free(float *ptr) {
  sycl::free(ptr, sycl::queue{});
}
