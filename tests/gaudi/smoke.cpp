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
#include <cmath>
#include <iostream>
#include <cstdlib>
#include <string>

using namespace paras_gaudi;
constexpr auto gaudi = sycl::backend::gaudi;
#ifdef PARAS_TEST_MOCK
extern int compiles, launches, waits, synced, copies, device_allocs;
#endif

#ifndef PARAS_TEST_MOCK
// Check the installed cast and low-precision arithmetic GUIDs on hardware.
template <class T> static void precision(sycl::queue &q, float *a, float *c) {
  auto x = sycl::malloc_device<T>(6, q);
  auto y = sycl::malloc_device<T>(6, q);
  unary(q, op::cast, {6}, a, x);
  binary(q, op::add, {6}, x, x, y);
  unary(q, op::cast, {6}, y, c);
  float result[6];
  q.copy(c, result, 6).wait();
  for (int i = 0; i < 6; ++i)
    assert(result[i] == 2 * (i - 3));
  binary(q, op::add, {6}, x, x, y, 2.f);
  unary(q, op::cast, {6}, y, c);
  q.copy(c, result, 6).wait();
  for (int i = 0; i < 6; ++i)
    assert(result[i] == 3 * (i - 3));
  sycl::free(x, q);
  sycl::free(y, q);
}
#endif

static void exercise(sycl::device card) {
  sycl::queue q(card, sycl::property_list{sycl::property::queue::in_order{}});
  sycl::queue other(card);
  auto copy = q;
  assert(q.get_backend() == gaudi && q.get_context().get_backend() == gaudi);
  assert(sycl::get_native<gaudi>(q) == sycl::get_native<gaudi>(copy));
  assert(sycl::get_native<gaudi>(other) != sycl::get_native<gaudi>(q));
  constexpr size_t count = 6;
  auto a = sycl::aligned_alloc_device<float>(4096, count, q);
  auto b = sycl::malloc_device<float>(count, q);
  auto c = sycl::malloc_device<float>(count, q);
  auto host = sycl::malloc_host<float>(count, q);
  auto shared = sycl::malloc_shared<float>(count, q);
  assert(a && b && c && shared && host && uintptr_t(a) % 4096 == 0);
  assert(sycl::get_pointer_type(a + 1, q.get_context()) ==
         sycl::usm::alloc::device);
  assert(sycl::get_pointer_device(a, q.get_context()) == card);
  for (int i = 0; i < 6; ++i)
    host[i] = i - 3;
  auto input = q.copy(host, a, count);
  auto filled = other.fill(b, 2.f, count, input);
#ifdef PARAS_TEST_MOCK
  assert(waits > 0 && !filled.is_ready());
  int before = compiles, transfers = copies, syncs = synced, allocs = 0;
#endif
  auto add = [&](float alpha) {
    return copy.submit([&](sycl::handler &h) {
      h.depends_on(filled);
      h.parallel_for(sycl::range<1>(count),
                     [=](sycl::id<1> i) { c[i] = a[i] + alpha * b[i]; });
    });
  };
  add(2);
#ifdef PARAS_TEST_MOCK
  allocs = device_allocs;
#endif
  auto second = add(2);
#ifdef PARAS_TEST_MOCK
  assert(compiles == before + 1 && copies == transfers && synced == syncs &&
         device_allocs == allocs);
#endif
  assert(second.get_backend() == gaudi && second.get_wait_list().size() == 1);
  second.wait_and_throw();
  assert(second.is_ready());
  q.copy(c, shared, count).wait();
  for (int i = 0; i < 6; ++i)
    assert(shared[i] == i + 1);
  add(-0.5f);
  q.parallel_for(count, [=](sycl::id<1> i) { c[i] = sycl::max(c[i], 0.f); });
  q.copy(c, shared, count);
  copy.wait_and_throw();
  for (int i = 0; i < 6; ++i)
    assert(shared[i] == std::max(i - 4, 0));
  q.memset(c, 0, count * sizeof(float)).wait();
  q.memcpy(c + 1, a, 5 * sizeof(float)).wait();
  float result[count]{};
  q.copy(c, result, count).wait();
  assert(result[0] == 0 && result[1] == -3 && result[5] == 1);

  struct View {
    float *p;
  };
  View view{shared};
  q.parallel_for(sycl::range<2>(2, 3), [=](sycl::item<2> i) {
     view.p[i.get_linear_id()] = a[i.get_linear_id()] * b[i.get_linear_id()];
   }).wait();
  for (int i = 0; i < 6; ++i)
    assert(shared[i] == 2 * (i - 3));
  size_t width = 3;
  q.parallel_for(sycl::range<2>(2, width), [=](sycl::id<2> i) {
    const auto j = i[0] * width + i[1];
    c[j] = a[j] > 0.f ? a[j] : 0.f;
  });
  q.copy(c, result, count).wait();
  assert(result[0] == 0 && result[5] == 2);
  shared[1] = 11;
  q.parallel_for(5, [=](sycl::id<1> i) { c[i] = -(view.p + 1)[i]; }).wait();
  q.copy(c, result, 5).wait();
  assert(result[0] == -11 && result[4] == -4);
  q.submit([&](sycl::handler &h) {
     h.host_task([&](sycl::interop_handle ih) {
       assert(ih.get_backend() == gaudi);
       assert(ih.get_native_device<gaudi>() == sycl::get_native<gaudi>(card));
       assert(ih.get_native_mem<gaudi>(a + 1) ==
              ih.get_native_mem<gaudi>(a) + sizeof(float));
       assert(ih.get_native_queue<gaudi>() == sycl::get_native<gaudi>(q));
       assert(ih.get_native_mem<gaudi>(a) % 4096 == 0);
     });
   }).wait();
  q.parasSYCL_enqueue_custom_operation([&](sycl::interop_handle ih) {
    auto status = synMemsetD32Async(ih.get_native_mem<gaudi>(c), 0, count,
                                    ih.get_native_queue<gaudi>());
    assert(status == synSuccess);
  });
  q.copy(c, result, count).wait();
  assert(result[0] == 0 && result[count - 1] == 0);
  q.fill(c, 1.f, 1);
  q.parallel_for(sycl::range<1>(count), sycl::reduction(c, sycl::plus<float>{}),
                 [=](sycl::id<1> i, auto &r) { r += a[i]; });
  q.copy(c, result, 1).wait();
  assert(result[0] == -2);
  reduce(q, op::mean, {2, 3}, 2, a, c);
  q.copy(c, result, 2).wait();
  assert(result[0] == -2 && result[1] == 1);
  reduce(q, op::reduce_max, {2, 3}, 3, a, c);
  q.copy(c, result, 1).wait();
  assert(result[0] == 2);
  unary(q, op::gelu, {1, 1, 2, 3}, a, c);
  q.copy(c, result, count).wait();
  assert(std::abs(result[4] - 0.841345f) < 0.002f);

  for (auto [kind, expected] : {std::pair{op::abs, 2.f},
                                {op::sigmoid, 0.119203f},
                                {op::exp, 0.135335f},
                                {op::tanh, -0.964028f}}) {
    unary(q, kind, {2, 3}, a, c);
    q.copy(c, result, count).wait();
    assert(std::abs(result[1] - expected) < 0.002f);
  }
  q.parallel_for(count, [=](sycl::id<1> i) { c[i] = sycl::sqrt(b[i]); });
  q.copy(c, result, count).wait();
  assert(std::abs(result[0] - std::sqrt(2.f)) < 0.002f);
  for (auto [kind, expected] : {std::pair{op::min, -2.f},
                                {op::max, 2.f},
                                {op::fmin, -2.f},
                                {op::fmax, 2.f},
                                {op::sub, -4.f},
                                {op::div, -1.f}}) {
    binary(q, kind, {6}, a, b, c);
    q.copy(c, result, count).wait();
    assert(result[1] == expected);
  }
  q.parallel_for(count, [=](sycl::id<1> i) { c[i] = a[i] - 2.f * b[i]; });
  q.copy(c, result, count).wait();
  assert(result[1] == -6);
  reduce(q, op::reduce_min, {2, 3}, 2, a, c);
  q.copy(c, result, 2).wait();
  assert(result[0] == -3 && result[1] == 0);
#ifndef PARAS_TEST_MOCK
  precision<sycl::half>(q, a, c);
  precision<bfloat16>(q, a, c);
#endif

  size_t m = 2, k = 3, n = 2;
  q.parallel_for(sycl::range<2>(m, n), [=](sycl::id<2> i) {
    float sum = 0;
    for (size_t j = 0; j < k; ++j)
      sum += a[i[0] * k + j] * b[j * n + i[1]];
    c[i[0] * n + i[1]] = sum;
  });
  q.copy(c, result, 4).wait();
  assert(result[0] == -12 && result[3] == 6);
  linear(q, m, k, n, a, b, c, b);
  q.copy(c, result, 4).wait();
  assert(result[0] == -10 && result[3] == 8);
  addmm(q, m, k, n, b, a, b, c, 2, 3);
  q.copy(c, result, 4).wait();
  assert(result[0] == -18 && result[3] == 18);
  gemm(q, {2, 1, 1}, 3, a, b, c);
  q.copy(c, result, 2).wait();
  assert(result[0] == -12 && result[1] == 6);
  // A zero trip count stores the initial accumulator without reading A or B.
  k = 0;
  q.parallel_for(sycl::range<2>(m, n), [=](sycl::id<2> i) {
    float sum = 0;
    for (size_t j = 0; j < k; ++j)
      sum += a[i[0] * k + j] * b[j * n + i[1]];
    c[i[0] * n + i[1]] = sum;
  });
  q.copy(c, result, 4).wait();
  for (int i = 0; i < 4; ++i)
    assert(result[i] == 0);
  const float *empty = nullptr;
  addmm(q, m, k, n, a, empty, empty, c, 2, 3, true);
  q.copy(c, result, 4).wait();
  assert(result[0] == -9 && result[1] == -6 && result[2] == -9 &&
         result[3] == -6);
  linear(q, m, k, n, empty, empty, c, a);
  q.copy(c, result, 4).wait();
  assert(result[0] == -3 && result[3] == -2);
  gemm(q, {2, 1, 2}, 0, empty, empty, shared);
  q.wait();
  for (int i = 0; i < 4; ++i)
    assert(shared[i] == 0);
  gemm(q, {0, 3}, 2, empty, empty, c).wait();

  // Nonuniform rectangular weights expose transposition and layout mistakes.
  float weights[] = {1, 2, 3, -2, 1, 4};
  q.copy(weights, b, 6);
  linear(q, 2, 3, 2, a, b, c);
  q.copy(c, result, 4).wait();
  assert(result[0] == -10 && result[1] == 0 && result[2] == 8 &&
         result[3] == 9);

  q.parallel_for(sycl::range<2>(2, 2), [=](sycl::id<2> i) {
    float sum = 0;
    for (int j = 0; j < 3; ++j)
      sum += b[j * 2 + i[1]] * a[i[0] * 3 + j];
    c[i[0] * 2 + i[1]] = sum;
  });
  q.copy(c, result, 4).wait();
  assert(result[0] == -10 && result[1] == -6 && result[2] == 5 &&
         result[3] == 6);

  bool rejected = false;
  try {
    q.fill(c + 1, 1.f, count);
  } catch (const std::out_of_range &) {
    rejected = true;
  }
  assert(rejected);
  rejected = false;
  try {
    q.parallel_for(sycl::range<2>(2, 2), [=](sycl::id<2> i) {
      const auto j = i[0] * width + i[1];
      c[j] = -a[j];
    });
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  assert(rejected);
  for (auto p : {a, b, c, host, shared})
    sycl::free(p, q);
}

int main() {
  auto cards = sycl::device::get_devices(sycl::info::device_type::accelerator);
  assert(!cards.empty());
  assert(sycl::queue(sycl::accelerator_selector_v).get_device() == cards[0]);
  assert(sycl::queue{}.get_device() == cards[0]);
  assert(sycl::platform::get_platforms().front().get_name() == "gaudi");
#ifdef PARAS_TEST_MOCK
  assert(cards.size() == 2 && cards[0].get_native_id() == 2 &&
         cards[1].get_native_id() == 5);
  assert(sycl::device::get_devices(sycl::info::device_type::gpu) == cards);
  {
    sycl::queue q(cards[0]), other(cards[1]);
    auto p = sycl::malloc_device<int>(1, q);
    bool rejected = false;
    try {
      other.memset(p, 0, sizeof(int));
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    assert(rejected);
    sycl::free(p, q);
  }
#endif
  const char *module = std::getenv("GAUDI_TEST_MODULE");
  bool tested = false;
  for (auto &card : cards) {
    if (module && std::to_string(card.get_native_id()) != module)
      continue;
    tested = true;
    assert(card.has(sycl::aspect::accelerator) && !card.is_gpu());
    exercise(card);
    std::cout << "Gaudi module " << card.get_native_id() << " passed\n";
  }
  if (!tested) {
    std::cerr << "Requested Gaudi module was not discovered\n";
    return 1;
  }
#ifdef PARAS_TEST_MOCK
  assert(device_allocs == 0 && launches > compiles);
#endif
}
