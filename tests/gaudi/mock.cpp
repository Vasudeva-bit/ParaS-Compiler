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

// A small CPU test double compiled against the SDK declarations. No SDK
// objects or device driver are needed to link and run these tests.
#include <synapse_api.h>
#include <perf_lib_layer_params.h>
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>

struct InternalStreamHandle {
  synDeviceId device;
};
struct EventInterfaceExternal {
  synDeviceId device;
  bool ready = false;
};
struct SectionHandleExternal {
  bool persistent = false;
};
struct internalTensor {
  synTensorDescriptor desc;
};
struct InternalGraphHandle {
  std::string name;
  float alpha = 1;
  bool transposed = false;
  unsigned mask = 0;
  unsigned rank = 0;
};
struct InternalRecipeHandle : InternalGraphHandle {};

int compiles, launches, waits, synced, copies, device_allocs;
static int live_tensors;
int device_syncs, event_syncs, acquisitions;
bool zero_hbm;
bool fail_alloc, fail_free, fail_device_sync, fail_event_sync, fail_record,
    fail_stream_sync, fail_launch, fail_compile;

static bool inject(bool &flag) {
  bool fail = flag;
  flag = false;
  return fail;
}

synStatus synInitialize() { return synSuccess; }
synStatus synTPCLibraryGetVersionSize(uint32_t *n) {
  *n = 1;
  return synSuccess;
}
synStatus synTPCLibraryGetVersions(const char **names, uint32_t *v) {
  names[0] = "libtpc_kernels.so";
  *v = 1;
  return synSuccess;
}
synStatus synDeviceAcquireByModuleId(synDeviceId *d, synModuleId module) {
  assert(module == 2 || module == 5);
  ++acquisitions;
  *d = module + 10;
  return synSuccess;
}
synStatus synDeviceRelease(synDeviceId) { return synSuccess; }
synStatus synDeviceSynchronize(synDeviceId) {
  ++device_syncs;
  return inject(fail_device_sync) ? synFail : synSuccess;
}
synStatus synDeviceMalloc(synDeviceId, uint64_t n, uint64_t, uint32_t,
                          uint64_t *p) {
  if (inject(fail_alloc)) {
    *p = 123; // On failure SDK output parameters cannot be trusted.
    return synFail;
  }
  ++device_allocs;
  *p = inject(zero_hbm) ? 0 : uintptr_t(std::malloc(n));
  return synSuccess;
}
synStatus synDeviceFree(synDeviceId, uint64_t p, uint32_t) {
  if (inject(fail_free))
    return synFail;
  --device_allocs;
  std::free(reinterpret_cast<void *>(p));
  return synSuccess;
}
synStatus synHostMalloc(synDeviceId, uint64_t n, uint32_t, void **p) {
  *p = std::malloc(n);
  return synSuccess;
}
synStatus synHostFree(synDeviceId, const void *p, uint32_t) {
  std::free(const_cast<void *>(p));
  return synSuccess;
}
synStatus synStreamCreateGeneric(synStreamHandle *h, synDeviceId d, uint32_t) {
  *h = new InternalStreamHandle{d};
  return synSuccess;
}
synStatus synStreamSynchronize(synStreamHandle) {
  if (inject(fail_stream_sync))
    return synFail;
  ++synced;
  return synSuccess;
}
synStatus synStreamDestroy(synStreamHandle h) {
  delete h;
  return synSuccess;
}
synStatus synEventCreate(synEventHandle *e, synDeviceId d, uint32_t) {
  *e = new EventInterfaceExternal{d};
  return synSuccess;
}
synStatus synEventRecord(synEventHandle e, synStreamHandle s) {
  assert(e->device == s->device);
  if (inject(fail_record))
    return synFail;
  e->ready = false;
  return synSuccess;
}
synStatus synStreamWaitEvent(synStreamHandle s, synEventHandle e, uint32_t) {
  assert(e->device == s->device);
  ++waits;
  return synSuccess;
}
synStatus synEventQuery(synEventHandle e) {
  return e->ready ? synSuccess : synBusy;
}
synStatus synEventSynchronize(synEventHandle e) {
  ++event_syncs;
  if (inject(fail_event_sync))
    return synFail;
  e->ready = true;
  return synSuccess;
}
synStatus synEventDestroy(synEventHandle e) {
  delete e;
  return synSuccess;
}
synStatus synMemCopyAsync(synStreamHandle, uint64_t src, uint64_t bytes,
                          uint64_t dst, synDmaDir dir) {
  if (dir != DRAM_TO_DRAM)
    ++copies;
  std::memcpy(reinterpret_cast<void *>(dst), reinterpret_cast<void *>(src),
              bytes);
  return synSuccess;
}
synStatus synMemsetD8Async(uint64_t p, unsigned char v, size_t n,
                           synStreamHandle) {
  std::memset(reinterpret_cast<void *>(p), v, n);
  return synSuccess;
}
synStatus synMemsetD16Async(uint64_t p, uint16_t v, size_t n, synStreamHandle) {
  std::fill_n(reinterpret_cast<uint16_t *>(p), n, v);
  return synSuccess;
}
synStatus synMemsetD32Async(uint64_t p, uint32_t v, size_t n, synStreamHandle) {
  std::fill_n(reinterpret_cast<uint32_t *>(p), n, v);
  return synSuccess;
}
synStatus synGraphCreate(synGraphHandle *g, synDeviceType type) {
  assert(type == synDeviceGaudi2);
  *g = new InternalGraphHandle;
  return synSuccess;
}
synStatus synGraphDestroy(synGraphHandle g) {
  assert(!live_tensors && "release tensors before destroying their graph");
  delete g;
  return synSuccess;
}
synStatus synSectionCreate(synSectionHandle *s, uint64_t, synGraphHandle) {
  *s = new SectionHandleExternal;
  return synSuccess;
}
synStatus synSectionSetPersistent(synSectionHandle s, bool v) {
  s->persistent = v;
  return synSuccess;
}
synStatus synSectionDestroy(synSectionHandle s) {
  delete s;
  return synSuccess;
}
synStatus synTensorCreate(synTensor *t, const synTensorDescriptor *d,
                          synSectionHandle sec, uint64_t) {
  assert((sec && sec->persistent) || std::string(d->m_name) == "gelu_aux");
  ++live_tensors;
  *t = new internalTensor{*d};
  return synSuccess;
}
synStatus synTensorDestroy(synTensor t) {
  --live_tensors;
  delete t;
  return synSuccess;
}
synStatus synNodeCreate(synGraphHandle g, const synTensor *in,
                        const synTensor *, uint32_t, uint32_t outputs,
                        const void *params, unsigned bytes, const char *guid,
                        const char *, const char **, const char **) {
  g->name = guid;
  g->rank = in[0]->desc.m_dims;
  assert(outputs == (g->name == "gelu_fwd_f32" ? 2 : 1));
  if (g->name == "binary_with_alpha_fwd_f32") {
    assert(bytes == sizeof(ns_BinaryWithAlphaKernel::Params));
    auto p = static_cast<const ns_BinaryWithAlphaKernel::Params *>(params);
    g->alpha = p->mode == BINARY_WITH_ALPHA_MODE_SUB ? -p->alpha.f : p->alpha.f;
  } else if (g->name == "gemm" || g->name == "batch_gemm") {
    assert(bytes == sizeof(synGEMMParams));
    g->transposed = static_cast<const synGEMMParams *>(params)->transpose_b;
  } else if (g->name.starts_with("reduce_")) {
    auto p = static_cast<const ns_Reduction::ParamsV2 *>(params);
    assert(bytes == sizeof(*p) && p->keepDim);
    g->mask = p->reductionDimensionMask;
  }
  return synSuccess;
}
synStatus synGraphCompile(synRecipeHandle *r, synGraphHandle g, const char *,
                          const char *) {
  if (inject(fail_compile))
    return synFail;
  ++compiles;
  *r = new InternalRecipeHandle{*g};
  return synSuccess;
}
synStatus synRecipeDestroy(synRecipeHandle r) {
  delete r;
  return synSuccess;
}
synStatus synWorkspaceGetSize(uint64_t *n, synRecipeHandle) {
  *n = 128;
  return synSuccess;
}
synStatus synTensorRetrieveIds(synRecipeHandle, const char **, uint64_t *ids,
                               uint32_t n) {
  for (unsigned i = 0; i < n; ++i)
    ids[i] = 41 + i;
  return synSuccess;
}
synStatus synLaunch(synStreamHandle, const synLaunchTensorInfo *t, uint32_t n,
                    uint64_t ws, synRecipeHandle r, uint32_t) {
  if (inject(fail_launch))
    return synFail;
  ++launches;
  assert(ws);
  for (unsigned i = 0; i < n; ++i)
    assert(t[i].tensorId == 41 + i);
  auto x = reinterpret_cast<float *>(t[0].pTensorAddress);
  auto y = reinterpret_cast<float *>(t[1].pTensorAddress);
  auto z = reinterpret_cast<float *>(t[n - 1].pTensorAddress);
  assert(x != z && (n == 2 || y != z));
  auto a = t[0].tensorSize;
  auto b = t[1].tensorSize;
  unsigned count = 1;
  for (unsigned d = 0; d < r->rank; ++d)
    count *= a[d];
  if (r->name == "gemm" || r->name == "batch_gemm") {
    unsigned k = a[0], m = a[1], cols = r->transposed ? b[1] : b[0];
    for (unsigned batch = 0; batch < count / (k * m); ++batch)
      for (unsigned i = 0; i < m; ++i)
        for (unsigned j = 0; j < cols; ++j) {
          float v = 0;
          for (unsigned l = 0; l < k; ++l)
            v += x[(batch * m + i) * k + l] *
                 y[batch * k * cols +
                   (r->transposed ? j * k + l : l * cols + j)];
          z[(batch * m + i) * cols + j] = v;
        }
  } else if (r->mask) {
    assert(r->mask == 1 || r->mask == (1u << r->rank) - 1);
    unsigned width = r->mask == 1 ? a[0] : count;
    for (unsigned i = 0; i < count; i += width) {
      float v = x[i];
      for (unsigned j = 1; j < width; ++j)
        v = r->name.starts_with("reduce_max")   ? std::max(v, x[i + j])
            : r->name.starts_with("reduce_min") ? std::min(v, x[i + j])
                                                : v + x[i + j];
      z[i / width] = r->name.starts_with("reduce_mean") ? v / width : v;
    }
  } else
    for (unsigned i = 0; i < count; ++i) {
      if (r->name == "binary_with_alpha_fwd_f32" || r->name == "add_fwd_f32")
        z[i] = x[i] + r->alpha * y[r->rank == 2 && !b[1] ? i % b[0] : i];
      else if (r->name == "relu_fwd_f32")
        z[i] = std::max(x[i], 0.f);
      else if (r->name == "gelu_fwd_f32")
        z[i] = 0.5f * x[i] * (1 + std::erf(x[i] / std::sqrt(2.f)));
      else if (r->name == "mult_fwd_f32")
        z[i] = x[i] * y[i];
      else if (r->name == "sub_fwd_f32")
        z[i] = x[i] - y[i];
      else if (r->name == "div_fwd_f32")
        z[i] = x[i] / y[i];
      else if (r->name == "min_fwd_f32" || r->name == "fmin_fwd_f32")
        z[i] = std::fmin(x[i], y[i]);
      else if (r->name == "max_fwd_f32" || r->name == "fmax_fwd_f32")
        z[i] = std::fmax(x[i], y[i]);
      else if (r->name == "abs_fwd_f32")
        z[i] = std::abs(x[i]);
      else if (r->name == "sigmoid_fwd_f32")
        z[i] = 1 / (1 + std::exp(-x[i]));
      else if (r->name == "tanh_fwd_f32")
        z[i] = std::tanh(x[i]);
      else if (r->name == "exp_fwd_f32")
        z[i] = std::exp(x[i]);
      else if (r->name == "sqrt_fwd_f32")
        z[i] = std::sqrt(x[i]);
      else if (r->name == "neg_fwd_f32")
        z[i] = -x[i];
      else
        assert(false && "unexpected GUID");
    }
  return synSuccess;
}
