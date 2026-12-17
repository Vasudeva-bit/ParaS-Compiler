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
#ifndef PARAS_TEST_STUBS
#error "The Gaudi test stub is only for the CPU mock suite"
#endif
enum BinaryMode { BINARY_WITH_ALPHA_MODE_ADD, BINARY_WITH_ALPHA_MODE_SUB };
namespace ns_BinaryWithAlphaKernel {
struct Params {
  struct {
    float f;
  } alpha;
  BinaryMode mode;
};
} // namespace ns_BinaryWithAlphaKernel
namespace ns_Reduction {
struct ParamsV2 {
  unsigned reductionDimensionMask;
  bool keepDim;
};
} // namespace ns_Reduction
namespace ns_GeluKernel {
struct Params {
  bool approximation;
};
} // namespace ns_GeluKernel
enum CastMode { CAST_ROUND_HALF_NE };
namespace ns_CastKernel {
struct Params {
  CastMode mode;
};
} // namespace ns_CastKernel
