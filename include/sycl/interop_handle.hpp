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

#ifndef __PARAS_INTEROP_HANDLE_HPP__
#define __PARAS_INTEROP_HANDLE_HPP__

#include "device.hpp"
#if PARAS_GAUDI_BACKEND
#include "kem_gaudi/stream.hpp"
#endif

struct CUstream_st;

namespace sycl {

class queue;
class handler;

#if PARAS_GAUDI_BACKEND
template <> struct backend_return<backend::gaudi, device> {
  using type = synDeviceId;
};
template <> struct backend_return<backend::gaudi, queue> {
  using type = synStreamHandle;
};
template <>
inline synDeviceId get_native<backend::gaudi, device>(const device &dev) {
  // A borrowed native handle must remain valid even before a queue exists.
  static auto *mutex = new std::mutex;
  static auto *owners =
      new std::map<int, std::shared_ptr<paras_gaudi::detail::card>>;
  std::lock_guard lock(*mutex);
  auto &owner = (*owners)[dev.get_native_id()];
  owner = paras_gaudi::detail::acquire(dev);
  return owner->id;
}
#endif

class interop_handle {
private:
  void *backend_ptr_;
  backend backend_;

  interop_handle(void *p, backend b) : backend_ptr_(p), backend_(b) {}

  friend class handler;

public:
  interop_handle() = delete;

  backend get_backend() const noexcept { return backend_; }

#if PARAS_GAUDI_BACKEND
  void *get_native_queue() { return gaudi_stream().handle(); }
  template <backend B> synDeviceId get_native_device() const {
    static_assert(B == backend::gaudi);
    return gaudi_stream().owner->id;
  }
  template <backend B> uint64_t get_native_mem(const void *ptr) const {
    static_assert(B == backend::gaudi);
    auto addr = paras_gaudi::detail::resolve(*gaudi_stream().owner, ptr, 1);
    if (!addr.device)
      throw std::invalid_argument("Expected Gaudi device USM");
    return addr.value;
  }

private:
  paras_gaudi::detail::stream &gaudi_stream() const {
    if (backend_ != backend::gaudi)
      throw std::invalid_argument("Expected Gaudi interop handle");
    return *static_cast<paras_gaudi::detail::stream *>(backend_ptr_);
  }

public:
#else
  void *get_native_queue();
#endif

  template <backend Backend>
  backend_return_t<Backend, queue> get_native_queue() const;
};

#if PARAS_GAUDI_BACKEND
template <>
inline synStreamHandle
interop_handle::get_native_queue<backend::gaudi>() const {
  return gaudi_stream().handle();
}
#endif
} // namespace sycl

#endif
