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

#include "kem/usm_queue_impl.hpp"
#include "graph.hpp"
#if defined(PARAS_GAUDI_HOST_FALLBACK)
#include "kem/threadpool.hpp"
#endif

namespace sycl {
template <>
inline synStreamHandle get_native<backend::gaudi, queue>(const queue &q) {
  return q.paras_gaudi_stream()->handle();
}

inline void handler::memcpy(void *dest, const void *src, size_t bytes) {
  paras_gaudi_enqueue(
      [=](auto &s) {
        s.copy(s.operand(dest, bytes), s.operand(src, bytes), bytes);
      },
      {dest, src});
}
inline void handler::memset(void *ptr, int value, size_t bytes) {
  fill(static_cast<unsigned char *>(ptr), static_cast<unsigned char>(value),
       bytes);
}
} // namespace sycl

namespace paras_gaudi {
namespace detail {
template <class F> struct kernel {
  F describe;
};
template <class F> kernel(F) -> kernel<F>;
template <class T> constexpr bool lowered = false;
template <class F> constexpr bool lowered<kernel<F>> = true;

template <class Props, class F>
constexpr bool lowered<sycl::detail::kernel_with_props<Props, F>> = lowered<F>;
inline void check_extent(size_t actual, size_t expected) {
  if (actual != expected)
    throw std::invalid_argument(
        "Gaudi kernel requires a contiguous row-major range");
}
template <class F, int D> auto describe(const kernel<F> &k, sycl::range<D> r) {
  return k.describe(r);
}
template <class Props, class F, int D>
auto describe(const sycl::detail::kernel_with_props<Props, F> &k,
              sycl::range<D> r) {
  return describe(k.f, r);
}

template <int D> shape dimensions(sycl::range<D> r) {
  shape dims(D);
  for (int i = 0; i < D; ++i)
    dims[i] = r[i];
  return dims;
}

template <class T, class U> operation unary(op kind, const T *a, U *dst) {
  if (kind < op::relu || kind > op::cast ||
      (kind != op::cast && dtype<T>() != dtype<U>()))
    throw std::invalid_argument("Invalid Gaudi unary operation or dtype");
  return {kind, dtype<T>(), dtype<U>(), a, nullptr, dst};
}
template <class T>
operation binary(op kind, const T *a, const T *b, T *dst, float alpha = 1) {
  if (kind > op::fmax)
    throw std::invalid_argument("Expected a Gaudi binary operation");
  return {kind, dtype<T>(), dtype<T>(), a, b, dst, alpha};
}
template <class T>
operation matmul(const T *a, const T *b, T *dst, size_t k, size_t n) {
  return {op::gemm, dtype<T>(), dtype<T>(), a, b, dst, 1, 0, k, n};
}
template <class T>
operation reduction(op kind, const T *x, T *out, unsigned axes) {
  if (kind < op::sum || kind > op::reduce_max)
    throw std::invalid_argument("Expected a Gaudi reduction");
  return {kind, dtype<T>(), dtype<T>(), x, nullptr, out, 1, axes};
}
} // namespace detail

inline void execute(sycl::handler &h, const shape &dims,
                    detail::operation cmd) {
  h.paras_gaudi_enqueue([=](auto &s) { cmd.run(s, dims); },
                        {cmd.x, cmd.y, cmd.out, cmd.bias});
}

inline sycl::event execute(sycl::queue &q, const shape &dims,
                           detail::operation cmd,
                           const std::vector<sycl::event> &deps = {}) {
  return q.submit([&](sycl::handler &h) {
    h.depends_on(deps);
    execute(h, dims, cmd);
  });
}

template <class T, class U>
sycl::event unary(sycl::queue &q, op kind, const shape &dims, const T *a,
                  U *dst, const std::vector<sycl::event> &deps = {}) {
  return execute(q, dims, detail::unary(kind, a, dst), deps);
}

template <class T>
sycl::event binary(sycl::queue &q, op kind, const shape &dims, const T *a,
                   const T *b, T *dst, float alpha = 1,
                   const std::vector<sycl::event> &deps = {}) {
  return execute(q, dims, detail::binary(kind, a, b, dst, alpha), deps);
}

// Bit i selects row-major axis i. Reduced dimensions have extent one.
template <class T>
sycl::event reduce(sycl::queue &q, op kind, const shape &dims, unsigned axes,
                   const T *x, T *dst,
                   const std::vector<sycl::event> &deps = {}) {
  return execute(q, dims, detail::reduction(kind, x, dst, axes), deps);
}

template <class T>
sycl::event gemm(sycl::queue &q, const shape &output, size_t k, const T *a,
                 const T *b, T *dst, bool transpose_b = false,
                 const std::vector<sycl::event> &deps = {}) {
  if (output.size() < 2)
    throw std::invalid_argument("Gaudi GEMM requires at least two dimensions");
  auto cmd = detail::matmul(a, b, dst, k, output.back());
  cmd.transpose_b = transpose_b;
  return execute(q, output, cmd, deps);
}

template <class T>
sycl::event addmm(sycl::queue &q, size_t m, size_t k, size_t n, const T *bias,
                  const T *a, const T *b, T *dst, float alpha = 1,
                  float beta = 1, bool vector_bias = false,
                  const std::vector<sycl::event> &deps = {}) {
  if (beta != 0 && !bias)
    throw std::invalid_argument("Gaudi addmm requires bias for nonzero beta");
  auto cmd = detail::matmul(a, b, dst, k, n);
  cmd.bias = bias;
  cmd.alpha = alpha;
  cmd.beta = beta;
  cmd.vector_bias = vector_bias;
  return execute(q, {m, n}, cmd, deps);
}

template <class T>
sycl::event linear(sycl::queue &q, size_t m, size_t k, size_t n, const T *input,
                   const T *weights, T *dst, const T *bias = nullptr,
                   const std::vector<sycl::event> &deps = {}) {
  auto cmd = detail::matmul(input, weights, dst, k, n);
  cmd.transpose_b = true;
  cmd.bias = bias;
  cmd.vector_bias = true;
  return execute(q, {m, n}, cmd, deps);
}
} // namespace paras_gaudi

namespace sycl {
template <typename KernelName, typename Func, int dim>
void handler::parallel_for(range<dim> r, Func f) {
  if constexpr (paras_gaudi::detail::lowered<Func>) {
    paras_gaudi::execute(*this, paras_gaudi::detail::dimensions(r),
                         paras_gaudi::detail::describe(f, r));
  } else {
#if defined(PARAS_GAUDI_HOST_FALLBACK)
    paras_gaudi_fallback();
    threadpool{}.parallel_for<KernelName>(r, f);
#elif !defined(PARAS_GAUDI_PREPARSE)
    static_assert(paras_gaudi::detail::lowered<Func>,
                  "Unsupported Gaudi kernel. Use a contiguous standard "
                  "operation or the paras_gaudi API.");
#endif
  }
}

template <typename KernelName, typename Func, int dim>
void handler::parallel_for(const nd_range<dim> &r, Func f) {
#if defined(PARAS_GAUDI_HOST_FALLBACK)
  paras_gaudi_fallback();
  threadpool{}.parallel_for<KernelName>(r, f);
#elif !defined(PARAS_GAUDI_PREPARSE)
  static_assert(!sizeof(Func), "Gaudi does not support nd_range kernels");
#endif
}

template <typename KernelName, int dim, typename First, typename... Rest,
          typename>
void handler::parallel_for(range<dim> r, First &&red, Rest &&...rest) {
#if !defined(PARAS_GAUDI_PREPARSE)
  using namespace paras_gaudi;
  using Binary = typename std::decay_t<First>::binary_operation;
  constexpr bool sum = detail::op_is_v<Binary, plus>;
  constexpr bool min = detail::op_is_v<Binary, minimum>;
  constexpr bool max = detail::op_is_v<Binary, maximum>;
  if constexpr (sizeof...(Rest) == 1 && (sum || min || max) &&
                (paras_gaudi::detail::lowered<std::decay_t<Rest>> && ...)) {
    if (red.count != 1)
      throw std::invalid_argument("Gaudi reduction expects a scalar output");
    if (!r.size()) {
      if (red.init_to_identity)
        fill(red.target, red.identity, 1);
      else
        paras_gaudi_enqueue([](auto &) {});
      return;
    }
    auto cmd = paras_gaudi::detail::reduction(
        sum   ? op::sum
        : min ? op::reduce_min
              : op::reduce_max,
        (paras_gaudi::detail::describe(rest, r), ...), red.target,
        (1u << dim) - 1);
    cmd.accumulate = !red.init_to_identity;
    paras_gaudi::execute(*this, paras_gaudi::detail::dimensions(r), cmd);
  } else {
    static_assert(!sizeof(First),
                  "Unsupported Gaudi reduction. Use paras_gaudi::reduce.");
  }
#endif
}
template <typename KernelName, int dim, typename First, typename... Rest,
          typename>
void handler::parallel_for(const nd_range<dim> &, First &&, Rest &&...) {
#if !defined(PARAS_GAUDI_PREPARSE)
  static_assert(!sizeof(First), "Gaudi does not support nd_range reductions");
#endif
}
} // namespace sycl
