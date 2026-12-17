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

#include "stream.hpp"
#include "sycl/half.hpp"
#include <perf_lib_layer_params.h>
#include <initializer_list>

namespace paras_gaudi {

// All public dimensions and axes are in contiguous row-major order.
using shape = std::vector<size_t>;
enum class op {
  add,
  sub,
  mul,
  div,
  min,
  max,
  fmin,
  fmax,
  relu,
  gelu,
  sigmoid,
  tanh,
  exp,
  sqrt,
  neg,
  abs,
  cast,
  sum,
  mean,
  reduce_min,
  reduce_max,
  gemm
};
using bfloat16 = __bf16;

namespace detail {
template <class T> constexpr synDataType dtype() {
  if constexpr (std::is_same_v<T, float>)
    return syn_type_float;
  else if constexpr (std::is_same_v<T, sycl::half> ||
                     std::is_same_v<T, _Float16>)
    return syn_type_fp16;
  else {
    static_assert(std::is_same_v<T, bfloat16>,
                  "Expected f32, f16 or bf16 Gaudi storage");
    return syn_type_bf16;
  }
}
inline std::string suffix(synDataType t) {
  return t == syn_type_float ? "f32" : t == syn_type_fp16 ? "f16" : "bf16";
}

struct tensor {
  shape dims;
  synDataType type;
  size_t bytes() const {
    if (dims.empty() || dims.size() > 4)
      throw std::invalid_argument("Expected a rank 1-4 Gaudi tensor");
    size_t n = type == syn_type_float ? 4 : 2;
    for (auto d : dims) {
      if (d > UINT32_MAX)
        throw std::length_error("Gaudi tensor dimension exceeds UINT32_MAX");
      n = checked_mul(n, d);
    }
    return n;
  }
};

struct node {
  std::string guid;
  std::vector<tensor> tensors; // inputs followed by one output
  const void *params = nullptr;
  unsigned size = 0;
  uint32_t parameter_bits = 0;
  bool subtract = false;

  // Dimensions determine all strides. Include the exact scalar representation
  // (including signed zero) and never hash uninitialized SDK struct padding.
  std::string key() const {
    auto k = guid;
    k.push_back(0);
    auto append = [&](auto v) {
      k.append(reinterpret_cast<const char *>(&v), sizeof v);
    };
    append(parameter_bits);
    append(subtract);
    for (auto &t : tensors) {
      append(t.type);
      append(t.dims.size());
      for (auto d : t.dims)
        append(d);
    }
    return k;
  }
};

struct graph {
  synGraphHandle handle{};
  synSectionHandle sections[3]{};
  synTensor tensors[3]{};
  graph() { check(synGraphCreate(&handle, synDeviceGaudi2), "synGraphCreate"); }
  graph(const graph &) = delete;
  ~graph() {
    // synGraphDestroy invalidates all connected tensor handles. Drop our
    // references first, including any tensors from a failed node creation.
    for (auto t : tensors)
      if (t)
        synTensorDestroy(t);
    for (auto s : sections)
      if (s)
        synSectionDestroy(s);
    synGraphDestroy(handle);
  }
};

struct recipe {
  uint64_t access = 0;
  std::shared_ptr<fence> last_use;
  synRecipeHandle handle{};
  uint64_t workspace{};
  std::array<synLaunchTensorInfo, 3> bindings{};
  ~recipe() {
    if (handle)
      synRecipeDestroy(handle);
  }

  void compile(const node &n) {
    graph g;
    const char *names[] = {"input", "second", "output"};
    const unsigned count = n.tensors.size();
    for (unsigned i = 0; i < count; ++i) {
      auto &t = n.tensors[i];
      check(synSectionCreate(&g.sections[i], 0, g.handle), "synSectionCreate");
      check(synSectionSetPersistent(g.sections[i], true),
            "synSectionSetPersistent");
      synTensorDescriptor desc{};
      desc.m_name = bindings[i].tensorName = names[i];
      desc.m_tensorType = bindings[i].tensorType = DATA_TENSOR;
      desc.m_dataType = t.type;
      desc.m_dims = t.dims.size();
      for (unsigned j = 0; j < desc.m_dims; ++j)
        desc.m_sizes[j] = bindings[i].tensorSize[j] =
            t.dims[desc.m_dims - j - 1];
      check(synTensorCreate(&g.tensors[i], &desc, g.sections[i], 0),
            "synTensorCreate");
    }
    // PerfLib GELU also produces an intermediate for backward. It is
    // graph-local and must not appear in the persistent launch bindings.
    const bool gelu = n.guid.find("gelu_fwd_") == 0;
    if (gelu) {
      synTensorDescriptor aux{};
      aux.m_name = "gelu_aux";
      aux.m_dataType = n.tensors[0].type;
      aux.m_dims = n.tensors[0].dims.size();
      std::reverse_copy(n.tensors[0].dims.begin(), n.tensors[0].dims.end(),
                        aux.m_sizes);
      check(synTensorCreate(&g.tensors[2], &aux, nullptr, 0),
            "synTensorCreate(gelu_aux)");
    }
    check(synNodeCreate(g.handle, g.tensors, g.tensors + count - 1, count - 1,
                        gelu ? 2 : 1, n.params, n.size, n.guid.c_str(), "paras",
                        nullptr, nullptr),
          "synNodeCreate(" + n.guid + ")");
    check(synGraphCompile(&handle, g.handle, n.guid.c_str(), nullptr),
          "synGraphCompile(" + n.guid +
              "), check GC_KERNEL_PATH and SDK support");
    check(synWorkspaceGetSize(&workspace, handle), "synWorkspaceGetSize");
    uint64_t ids[3]{};
    check(synTensorRetrieveIds(handle, names, ids, count),
          "synTensorRetrieveIds");
    for (unsigned i = 0; i < count; ++i)
      bindings[i].tensorId = ids[i];
  }
};

inline void launch(stream &s, const node &n,
                   std::initializer_list<address> args) {
  auto key = n.key();
  auto it = s.recipes.find(key);
  if (it == s.recipes.end()) {
    auto compiled = std::make_shared<recipe>();
    compiled->compile(n);
    // Bound the cache without draining unrelated work or losing hot entries.
    if (s.recipes.size() >= 128) {
      auto victim = std::min_element(
          s.recipes.begin(), s.recipes.end(), [](const auto &a, const auto &b) {
            return a.second->access < b.second->access;
          });
      victim->second->last_use->wait();
      s.recipes.erase(victim);
    }
    it = s.recipes.emplace(std::move(key), std::move(compiled)).first;
  }
  auto &r = *it->second;
  r.access = ++s.recipe_clock;
  r.last_use = s.current;
  const auto count = args.size();
  const auto out = args.begin()[count - 1];
  auto tensors = r.bindings;
  bool stage_out = !out.device;
  for (size_t i = 0; i + 1 < count; ++i) {
    auto src = args.begin()[i];
    const auto bytes = n.tensors[i].bytes();
    if (!src.device) {
      address tmp{s.reserve(i + 1, bytes), true, false};
      s.copy(tmp, src, bytes);
      src = tmp;
    }
    // Separate persistent sections may not alias at launch.
    if (out.device && (src.value <= out.value
                           ? out.value - src.value < bytes
                           : src.value - out.value < n.tensors.back().bytes()))
      stage_out = true;
    tensors[i].pTensorAddress = src.value;
  }
  const auto bytes = n.tensors.back().bytes();
  address dst = stage_out ? address{s.reserve(3, bytes), true, false} : out;
  tensors[count - 1].pTensorAddress = dst.value;
  auto workspace = s.reserve(0, r.workspace);
  check(synLaunch(s.handle(), tensors.data(), count, workspace, r.handle, 0),
        "synLaunch(" + n.guid + ")");
  if (stage_out)
    s.copy(out, dst, bytes);
}

inline const char *guid(op kind) {
  switch (kind) {
  case op::add:
    return "add";
  case op::sub:
    return "sub";
  case op::mul:
    return "mult";
  case op::div:
    return "div";
  case op::min:
    return "min";
  case op::max:
    return "max";
  case op::fmin:
    return "fmin";
  case op::fmax:
    return "fmax";
  case op::relu:
    return "relu";
  case op::gelu:
    return "gelu";
  case op::sigmoid:
    return "sigmoid";
  case op::tanh:
    return "tanh";
  case op::exp:
    return "exp";
  case op::sqrt:
    return "sqrt";
  case op::neg:
    return "neg";
  case op::abs:
    return "abs";
  case op::sum:
    return "reduce_sum_multi_dim";
  case op::mean:
    return "reduce_mean_multi_dim";
  case op::reduce_min:
    return "reduce_min_multi_dim";
  case op::reduce_max:
    return "reduce_max_multi_dim";
  default:
    throw std::invalid_argument("Invalid Gaudi operator");
  }
}

inline void binary_node(stream &s, op kind, tensor a, tensor b, address x,
                        address y, address out, float alpha = 1) {
  if (kind > op::fmax)
    throw std::invalid_argument("Expected a Gaudi binary operation");
  auto name = std::string(guid(kind)) + "_fwd_" + suffix(a.type);
  ns_BinaryWithAlphaKernel::Params p{};
  node n{name, {a, b, a}};
  if (alpha != 1) {
    if (kind != op::add && kind != op::sub)
      throw std::invalid_argument("Only add and sub accept alpha");
    n.guid = "binary_with_alpha_fwd_" + suffix(a.type);
    p.alpha.f = alpha;
    p.mode = kind == op::add ? BINARY_WITH_ALPHA_MODE_ADD
                             : BINARY_WITH_ALPHA_MODE_SUB;
    n.params = &p;
    n.size = sizeof p;
    std::memcpy(&n.parameter_bits, &alpha, sizeof alpha);
    // Mode must be distinct even for two equal alpha bit patterns.
    n.subtract = kind == op::sub;
  }
  launch(s, n, {x, y, out});
}

struct operation {
  op kind;
  synDataType input, output;
  const void *x;
  const void *y;
  void *out;
  float alpha = 1;
  unsigned axes = 0;
  size_t inner = 0;
  size_t columns = 0;
  bool transpose_b = false;
  bool accumulate = false;
  const void *bias = nullptr;
  bool vector_bias = false;
  float beta = 1;

  void run(stream &s, const shape &dims) const {
    tensor a{dims, input}, b = a, result{dims, output};
    const auto bytes = a.bytes();
    if (!bytes) {
      if (kind >= op::sum && kind <= op::reduce_max)
        throw std::invalid_argument("Empty Gaudi reduction");
      return;
    }
    if (kind == op::gemm) {
      if (dims.size() < 2 || dims.back() != columns)
        throw std::invalid_argument("Invalid Gaudi GEMM shape or row stride");
      a.dims.back() = inner;
      b.dims[b.dims.size() - 2] = transpose_b ? columns : inner;
      b.dims.back() = transpose_b ? inner : columns;
      synGEMMParams p(false, transpose_b);
      auto dst = s.operand(out, result.bytes());
      bool combine = bias && beta != 0;
      bool scale = alpha != 1;
      auto product = combine || scale
                         ? address{s.reserve(4, result.bytes()), true, false}
                         : dst;
      // An empty contraction produces zero without reading either operand.
      // Keep the bias and scaling path for linear and addmm.
      if (!inner) {
        if (product.device)
          check(synMemsetD8Async(product.value, 0, result.bytes(), s.handle()),
                "synMemsetD8Async(empty GEMM)");
        else
          s.fill(static_cast<unsigned char *>(out),
                 static_cast<unsigned char>(0), result.bytes());
      } else
        launch(s,
               {dims.size() == 2 ? "gemm" : "batch_gemm",
                {a, b, result},
                &p,
                sizeof p,
                unsigned(transpose_b)},
               {s.operand(x, a.bytes()), s.operand(y, b.bytes()), product});
      if (combine || scale) {
        tensor bias_tensor = result;
        if (vector_bias)
          bias_tensor.dims = {columns};
        address base{};
        if (combine)
          base = s.operand(bias, bias_tensor.bytes());
        if (!combine || beta != 1) {
          address zero{s.reserve(5, result.bytes()), true, false};
          check(synMemsetD8Async(zero.value, 0, result.bytes(), s.handle()),
                "synMemsetD8Async");
          if (combine)
            binary_node(s, op::add, result, bias_tensor, zero, base, zero,
                        beta);
          base = zero;
          bias_tensor = result;
        }
        // For vector bias use GEMM + broadcast add. Scale the product
        // independently if the bias must be broadcast in the second slot.
        if (bias_tensor.dims != result.dims) {
          if (scale) {
            address zero{s.reserve(5, result.bytes()), true, false};
            check(synMemsetD8Async(zero.value, 0, result.bytes(), s.handle()),
                  "synMemsetD8Async");
            binary_node(s, op::add, result, result, zero, product, product,
                        alpha);
          }
          binary_node(s, op::add, result, bias_tensor, product, base, dst);
        } else {
          binary_node(s, op::add, result, result, base, product, dst, alpha);
        }
      }
      return;
    }
    auto src = s.operand(x, bytes);
    if (kind >= op::sum && kind <= op::reduce_max) {
      if (!axes || axes >= (1u << dims.size()))
        throw std::invalid_argument("Invalid Gaudi reduction axes");
      ns_Reduction::ParamsV2 p{};
      p.keepDim = true;
      for (unsigned i = 0; i < dims.size(); ++i)
        if (axes & (1u << i)) {
          result.dims[i] = 1;
          p.reductionDimensionMask |= 1u << (dims.size() - 1 - i);
        }
      auto dst = s.operand(out, result.bytes());
      auto tmp =
          accumulate ? address{s.reserve(4, result.bytes()), true, false} : dst;
      launch(s,
             {std::string(guid(kind)) + "_fwd_" + suffix(input),
              {a, result},
              &p,
              sizeof p,
              axes},
             {src, tmp});
      if (accumulate)
        binary_node(s,
                    kind == op::sum          ? op::add
                    : kind == op::reduce_min ? op::min
                                             : op::max,
                    result, result, dst, tmp, dst);
      return;
    }
    auto dst = s.operand(out, result.bytes());
    if (kind <= op::fmax) {
      binary_node(s, kind, a, b, src, s.operand(y, bytes), dst, alpha);
      return;
    }
    if (kind == op::cast) {
      if (input == output) {
        s.copy(dst, src, bytes);
        return;
      }
      ns_CastKernel::Params p{CAST_ROUND_HALF_NE};
      launch(s,
             {"cast_" + suffix(input) + "_to_" + suffix(output),
              {a, result},
              &p,
              sizeof p},
             {src, dst});
      return;
    }
    ns_GeluKernel::Params p{false};
    node n{std::string(guid(kind)) + "_fwd_" + suffix(input), {a, result}};
    if (kind == op::gelu) {
      n.params = &p;
      n.size = sizeof p;
    }
    launch(s, n, {src, dst});
  }
};
} // namespace detail
} // namespace paras_gaudi
