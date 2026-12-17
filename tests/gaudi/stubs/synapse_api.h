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
// Test-only types for mock.cpp on CPU machines with no SDK. Values and
// layouts are deliberately local to these tests. Never link to libSynapse.
#ifndef PARAS_TEST_STUBS
#error "The Gaudi test stub is only for the CPU mock suite"
#endif
#include <cstdint>
#include <cstddef>

using synDeviceId = unsigned;
using synModuleId = unsigned;
using synStreamHandle = struct InternalStreamHandle *;
using synEventHandle = struct EventInterfaceExternal *;
using synSectionHandle = struct SectionHandleExternal *;
using synTensor = struct internalTensor *;
using synGraphHandle = struct InternalGraphHandle *;
using synRecipeHandle = struct InternalRecipeHandle *;

enum synStatus { synSuccess, synBusy, synAlreadyInitialized, synFail };
enum synDeviceType { synDeviceGaudi2 };
enum synDataType { syn_type_float, syn_type_fp16, syn_type_bf16 };
enum synDmaDir { HOST_TO_DRAM, DRAM_TO_HOST, DRAM_TO_DRAM };
enum synTensorType { DATA_TENSOR };

struct synTensorDescriptor {
  const char *m_name;
  synTensorType m_tensorType;
  synDataType m_dataType;
  unsigned m_dims, m_sizes[4];
};
struct synLaunchTensorInfo {
  const char *tensorName;
  synTensorType tensorType;
  unsigned tensorSize[4];
  uint64_t pTensorAddress, tensorId;
};
struct synGEMMParams {
  bool transpose_a, transpose_b;
};

synStatus synInitialize();
synStatus synTPCLibraryGetVersionSize(uint32_t *n);
synStatus synTPCLibraryGetVersions(const char **names, uint32_t *v);
synStatus synDeviceAcquireByModuleId(synDeviceId *d, synModuleId module);
synStatus synDeviceRelease(synDeviceId);
synStatus synDeviceSynchronize(synDeviceId);
synStatus synDeviceMalloc(synDeviceId, uint64_t n, uint64_t, uint32_t,
                          uint64_t *p);
synStatus synDeviceFree(synDeviceId, uint64_t p, uint32_t);
synStatus synHostMalloc(synDeviceId, uint64_t n, uint32_t, void **p);
synStatus synHostFree(synDeviceId, const void *p, uint32_t);
synStatus synStreamCreateGeneric(synStreamHandle *h, synDeviceId d, uint32_t);
synStatus synStreamSynchronize(synStreamHandle);
synStatus synStreamDestroy(synStreamHandle h);
synStatus synEventCreate(synEventHandle *e, synDeviceId d, uint32_t);
synStatus synEventRecord(synEventHandle e, synStreamHandle s);
synStatus synStreamWaitEvent(synStreamHandle s, synEventHandle e, uint32_t);
synStatus synEventQuery(synEventHandle e);
synStatus synEventSynchronize(synEventHandle e);
synStatus synEventDestroy(synEventHandle e);
synStatus synMemCopyAsync(synStreamHandle, uint64_t src, uint64_t bytes,
                          uint64_t dst, synDmaDir dir);
synStatus synMemsetD8Async(uint64_t p, unsigned char v, size_t n,
                           synStreamHandle);
synStatus synMemsetD16Async(uint64_t p, uint16_t v, size_t n, synStreamHandle);
synStatus synMemsetD32Async(uint64_t p, uint32_t v, size_t n, synStreamHandle);
synStatus synGraphCreate(synGraphHandle *g, synDeviceType type);
synStatus synGraphDestroy(synGraphHandle g);
synStatus synSectionCreate(synSectionHandle *s, uint64_t, synGraphHandle);
synStatus synSectionSetPersistent(synSectionHandle s, bool v);
synStatus synSectionDestroy(synSectionHandle s);
synStatus synTensorCreate(synTensor *t, const synTensorDescriptor *d,
                          synSectionHandle sec, uint64_t);
synStatus synTensorDestroy(synTensor t);
synStatus synNodeCreate(synGraphHandle g, const synTensor *in,
                        const synTensor *, uint32_t, uint32_t outputs,
                        const void *params, unsigned bytes, const char *guid,
                        const char *, const char **, const char **);
synStatus synGraphCompile(synRecipeHandle *r, synGraphHandle g, const char *,
                          const char *);
synStatus synRecipeDestroy(synRecipeHandle r);
synStatus synWorkspaceGetSize(uint64_t *n, synRecipeHandle);
synStatus synTensorRetrieveIds(synRecipeHandle, const char **, uint64_t *ids,
                               uint32_t n);
synStatus synLaunch(synStreamHandle, const synLaunchTensorInfo *t, uint32_t n,
                    uint64_t ws, synRecipeHandle r, uint32_t);
