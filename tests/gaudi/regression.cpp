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
#include <future>
#include <iostream>

using namespace paras_gaudi;
extern "C" float *provider_allocate();
extern "C" void provider_free(float *);
extern int device_syncs, event_syncs, device_allocs, acquisitions, compiles,
    synced;
extern bool zero_hbm;
extern bool fail_alloc, fail_free, fail_device_sync, fail_event_sync,
    fail_record, fail_stream_sync, fail_launch, fail_compile;

template <class Error = std::runtime_error, class Fn> void expect_error(Fn fn) {
  try {
    fn();
  } catch (const Error &) {
    return;
  }
  assert(false && "expected exception");
}

static void hidden_library() {
  sycl::queue q;
  auto before = acquisitions;
  auto a = provider_allocate();
  assert(sycl::get_pointer_type(a + 1, q.get_context()) ==
         sycl::usm::alloc::device);
  auto b = sycl::malloc_device<float>(4, q);
  assert(acquisitions == before + 1);
  binary(q, op::add, {4}, a, a, b);
  float values[4];
  q.copy(b, values, 4).wait();
  assert(values[0] == 42 && values[3] == 42);
  sycl::free(a, q);
  provider_free(b);
  assert(device_syncs == 0);
}

static void lifetime() {
  sycl::queue q, other;
  fail_alloc = true;
  assert(!sycl::malloc_device<float>(4, q));
  auto p = sycl::malloc_device<float>(4, q);
  auto count = device_allocs;
  auto before = event_syncs;
  auto first = q.fill(p, 1.f, 2);
  other.fill(p + 2, 2.f, 2);
  q.fill(p, 3.f, 2);
  sycl::free(p, q);
  assert(event_syncs == before + 2 && device_syncs == 0 && first.is_ready());

  p = sycl::malloc_device<float>(4, q);
  auto padding = reinterpret_cast<void *>(uintptr_t(p) + 20);
  expect_error<std::out_of_range>([&] { q.memset(padding, 1, 1); });
  q.fill(p, 2.f, 4);
  fail_event_sync = true;
  expect_error([&] { sycl::free(p, q); });
  assert(device_allocs == count && sycl::get_pointer_type(p, q.get_context()) ==
                                       sycl::usm::alloc::device);
  expect_error<std::logic_error>([&] { q.fill(p, 3.f, 4); });
  fail_free = true;
  expect_error([&] { sycl::free(p, q); });
  assert(device_allocs == count);
  sycl::free(p, q);
  assert(device_allocs == count - 1);

  p = sycl::malloc_device<float>(4, q);
  q.parasSYCL_enqueue_custom_operation([&](sycl::interop_handle ih) {
     assert(ih.get_native_mem<sycl::backend::gaudi>(p));
   }).wait();
  fail_device_sync = true;
  expect_error([&] { sycl::free(p, q); });
  assert(device_allocs == count);
  sycl::free(p, q);
  assert(device_syncs == 2);

  p = sycl::malloc_device<float>(4, q);
  fail_record = fail_stream_sync = true;
  expect_error([&] { q.fill(p, 1.f, 4); });
  fail_device_sync = true;
  expect_error([&] { sycl::free(p, q); });
  assert(device_allocs == count);
  sycl::free(p, q);
}

static void zero_address() {
  sycl::queue q;
  zero_hbm = true;
  auto p = sycl::malloc_device<float>(4, q);
  assert(p);
  q.parasSYCL_enqueue_custom_operation([&](sycl::interop_handle ih) {
     assert(ih.get_native_mem<sycl::backend::gaudi>(p) == 0);
     assert(ih.get_native_mem<sycl::backend::gaudi>(p + 1) == sizeof(float));
   }).wait();
  sycl::free(p, q);
  zero_hbm = true;
  auto s = q.paras_gaudi_stream();
  assert(s->reserve(0, 32) == 0);
  s->reserve(0, 64);
}

static void host_tasks() {
  int reports = 0;
  sycl::queue q(sycl::async_handler{[&](sycl::exception_list errors) {
    assert(errors.size() == 1);
    ++reports;
  }});
  std::promise<void> gate;
  auto pending = sycl::event::paras_async(gate.get_future().share(), {});
  int value = 0;
  auto failed = q.submit([&](sycl::handler &h) {
    h.depends_on(pending);
    h.host_task([&] {
      q.wait();
      value = 11;
      throw std::runtime_error("host failure");
    });
  });
  assert(!failed.is_ready() && reports == 0);
  auto next = q.submit([&](sycl::handler &h) {
    h.host_task([&] {
      assert(value == 11);
      value = 12;
    });
  });
  gate.set_value();
  next.wait();
  assert(value == 12);
  failed.wait_and_throw();
  q.wait_and_throw();
  assert(reports == 1);

  sycl::queue plain;
  auto err = plain.submit([](sycl::handler &h) {
    h.host_task([] { throw std::runtime_error("async error"); });
  });
  err.wait();
  plain.submit([](sycl::handler &h) {
    h.host_task([] { throw std::runtime_error("second async error"); });
  });
  expect_error([&] { plain.wait_and_throw(); });
  expect_error([&] { plain.wait_and_throw(); });
  plain.wait_and_throw();
  err.wait_and_throw();
}

template <class T>
static sycl::event twice(sycl::queue &q, T *p, size_t count) {
  return q.parallel_for(count, [=](sycl::id<1> i) { p[i] = p[i] + p[i]; });
}

static void deferred_commands() {
  sycl::queue q, other;
  auto p = sycl::malloc_device<float>(4, q);
  auto out = sycl::malloc_host<float>(4, q);
  std::promise<void> gate;
  auto trigger = gate.get_future().share();
  auto host = q.submit(
      [&](sycl::handler &h) { h.host_task([trigger] { trigger.wait(); }); });
  // All three submissions must return before the callback can finish.
  q.fill(p, 3.f, 4);
  auto doubled = twice(q, p, 4);
  auto copied = other.copy(p, out, 4, doubled);
  assert(!host.is_ready() && !copied.is_ready());
  expect_error<std::logic_error>([&] { sycl::free(p, q); });
  gate.set_value();
  copied.wait_and_throw();
  assert(out[0] == 6 && out[3] == 6);

  // A deferred validation error belongs to the returned event. Its pins
  // must be released even when no native event could be recorded.
  std::promise<void> start;
  auto pending = sycl::event::paras_async(start.get_future().share(), {});
  auto invalid = q.fill(p + 1, 0.f, 4, pending);
  start.set_value();
  expect_error<std::out_of_range>([&] { invalid.wait_and_throw(); });
  q.wait_and_throw();
  sycl::free(p, q);
  sycl::free(out, q);

  std::weak_ptr<int> first;
  for (int i = 0; i < 256; ++i) {
    std::promise<void> signal;
    auto dep = sycl::event::paras_async(signal.get_future().share(), {});
    auto keep = std::make_shared<int>(i);
    if (!i)
      first = keep;
    dep.paras_set_reporter([keep](auto) {});
    auto task = q.submit([&](sycl::handler &h) {
      h.depends_on(dep);
      h.host_task([] {});
    });
    signal.set_value();
    task.wait();
  }
  assert(first.expired());
}

static void cache_and_recovery() {
  sycl::queue q;
  auto p = sycl::malloc_device<float>(130, q);
  auto out = sycl::malloc_device<float>(130, q);
  q.fill(p, 2.f, 130);
  auto run = [&](size_t n) { unary(q, op::neg, {n}, p, out); };
  fail_compile = true;
  expect_error([&] { run(1); });
  fail_alloc = true;
  expect_error([&] { run(1); });
  fail_launch = true;
  expect_error([&] { run(1); });
  for (size_t n = 1; n <= 128; ++n)
    run(n);
  run(1);
  int before = compiles, syncs = synced;
  run(129);
  run(1);
  run(128);
  assert(compiles == before + 1 && synced == syncs);
  run(2);
  assert(compiles == before + 2 &&
         q.paras_gaudi_stream()->recipes.size() == 128);
  float value;
  q.copy(out, &value, 1).wait();
  assert(value == -2);
  sycl::free(p, q);
  sycl::free(out, q);
}

int main(int argc, char **argv) {
  if (argc == 2) {
    auto cards =
        sycl::device::get_devices(sycl::info::device_type::accelerator);
    if (std::string(argv[1]) == "none") {
      assert(cards.empty());
      return 0;
    }
    if (std::string(argv[1]) == "legacy") {
      assert(cards.size() == 1 && cards.front().get_native_id() == 5);
      return 0;
    }
    auto module = std::stoi(argv[1]);
    assert(cards.size() == 1 && cards.front().get_native_id() == module);
    assert(cards.front().get_info<sycl::info::device::global_mem_size>() ==
           (module == 2 ? 95000ULL : 96000ULL) << 20);
    assert(cards.front().get_info<sycl::info::device::driver_version>() ==
           (module == 2 ? "mock-v1" : "mock-v2"));
    return 0;
  }
  hidden_library();
  lifetime();
  zero_address();
  host_tasks();
  deferred_commands();
  cache_and_recovery();
  assert(device_allocs == 0);
  std::cout << "Gaudi ownership, recovery, host tasks and cache passed\n";
}
