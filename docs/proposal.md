# ParaS × Intel Gaudi 2: Technical Design Proposal & Staged Roadmap (v0.1 → v0.5 → v1.0)

**Status:** v0.1 Prototype Verified on Intel Gaudi 2 (`HL-225`) Hardware (SYCL & `torch_paras`)  
**Target Branch:** `gaudi` (`Vasudeva-bit/ParaS-Compiler`)  
**Base Compiler:** `ParaS-Compiler` (Clang/LLVM v21.1.0)  
**Hardware / SDK Tested:** Intel Gaudi 2 (`HL-225`, 96 GiB HBM2e × 8 on `hcn04`), SynapseAI `1.22.1-97ec1a4` (`libSynapse.so`), PyTorch `2.14.1+cpu` via `Framework-Torch-ParaS` (`torch_paras`)

---

## 1. Executive Summary & Motivation

ParaS (`Code Once, Execute on All`) implements SYCL 2020 on top of Clang/LLVM 21, lowering SYCL kernels to CPU (`kem/threadpool.hpp`) and NVIDIA/AMD GPUs (`kem_gpu/`, CUDA/HIP offload compilation).

Intel Gaudi 2 is **not** a SIMT GPU—it does not execute CUDA/HIP `__global__` device binaries. Instead, Gaudi 2 exposes:
- **Matrix Multiplication Engines (MME)** and **Tensor Processing Cores (TPC)**
- Explicit host/HBM DMA engines over PCIe
- **SynapseAI C API** (`synapse_api.h`, `libSynapse.so`), which builds, compiles, and launches computation graphs composed of TPC/MME GUID nodes.

Rather than attempting full general-purpose SYCL-to-TPC IR lowering upfront, this proposal adopts a **staged delivery model**:

| Stage | Primary Goal | Lowering Strategy | Memory Model | PyTorch (`torch_paras`) |
|---|---|---|---|---|
| **v0.1** *(Done & Tested)* | Prove end-to-end `parascc` → SynapseAI → Gaudi 2 silicon path | Clang AST matcher (`c[i] = a[i] + b[i]` / `a[i] + alpha*b[i]`) → `::paras_gaudi::add_f32` (`add_fwd_f32`) | Host-resident USM (`posix_memalign`) + per-call `synHostMalloc` / `synDeviceMalloc` DMA round-trip | Contiguous `float32` `aten::add.out` on `paras:0` (`PARAS_GAUDI_AS_GPU=1`), other ops fallback to host CPU |
| **v0.5** *(Next)* | Real AI/PyTorch workloads without per-op CPU round-trips | Expanded AST/library dispatch + recipe cache + async stream/events + Synapse MME/TPC GUIDs (`gemm`, `binary_with_alpha_fwd_f32`, `relu`, etc.) | Persistent HBM residency (`sycl::malloc_device` → `synDeviceMalloc`, host-pinned `synHostMalloc`, lazy/explicit D2H) | Native `accelerator` discovery in `torch_paras`, multi-dim tensors, `bf16`/`fp16`/`f32`, MLP & small transformer blocks |
| **v1.0** *(Full Parity)* | Arbitrary SYCL 2020 execution on Gaudi | **ParaS IR** lowering → Synapse graph fusion + **TPC-LLVM** custom kernel ELF compilation | Full SYCL 2020 USM (`device`, `host`, `shared`) + accessors + `sycl::buffer` + multi-card HCCL | Full `Framework-Torch-ParaS` operator parity & multi-Gaudi scaling |

### 1.1 Why ParaS IR Is Essential for Gaudi (Unlike NVIDIA / AMD GPUs)

On **NVIDIA (CUDA)** and **AMD (HIP)** GPUs, Clang *itself* already provides native SIMT device backends (`nvptx` / `amdgcn`). ParaS only needs thin AST/source rewriting to turn a SYCL lambda into a `__global__` function, and Clang + the GPU driver handle register allocation, scheduling, and ISA generation.

**Intel Gaudi is fundamentally different** in three ways that break AST-only rewriting:

1. **Two Distinct Compute Engines (MME vs. TPC):**
   - Matrix operations (`matmul` / `conv`) must target the **MME** via high-level Synapse GUIDs (`gemm`), while elementwise and custom kernels target **TPC** cores.
   - An AST string matcher cannot reliably recognize `gemm` inside arbitrary loops, helper functions, or PyTorch `TensorIterator` templates—whereas **ParaS IR** can match linear-algebra idioms at the IR level and route them to MME.
2. **Graph-Level Compilation & SRAM Fusion (Not Isolated Kernel Launches):**
   - GPUs launch independent kernels asynchronously onto a stream. Gaudi relies on **SynapseAI compiling a multi-node graph (`synGraphHandle`)** so adjacent ops fuse in on-chip SRAM instead of round-tripping through HBM.
   - Per-`q.submit` AST rewriting forces one isolated graph per submission. **ParaS IR** preserves dataflow across command groups so multiple ops can be lowered into a single fused Synapse graph.
3. **Custom Kernels Require `tpc-clang` Lowering:**
   - Arbitrary SYCL `parallel_for` / `nd_range` kernels have no native Clang offload target on Gaudi. **ParaS IR** provides the backend-independent representation needed to lower loop nests, `nd_item` indexing, and local memory into **TPC-C / LLVM IR** for `tpc-clang` to compile into Synapse-loadable TPC ELFs.

---

## 2. v0.1 Architecture & Implementation (Verified on Hardware)

### 2.1 End-to-End Compilation & Execution Flow

```text
  User SYCL C++ / torch_paras C++
  (-parasdevice gaudi:gaudi2 -DPARASDEVICE=3 -DPARAS_GAUDI_BACKEND=1)
        │
        ▼
  1. driver.cpp (parseCommandLineArgs)
     • Validates backend == "gaudi" and arch == "gaudi2"
     • Defines -DPARASDEVICE=3 and -DPARAS_GAUDI_BACKEND=1
     • Omits CUDA/HIP offload flags (-x cuda, --offload-arch, --cuda-host-only)
        │
        ▼
  2. Preprocessor.cpp (preprocessor::process_file)
     • Injects #include "kem/threadpool.hpp" right after <sycl/sycl.hpp>
     • Ensures sycl::handler::{parallel_for, memcpy, memset} & threadpool are defined
       for Clang's AST pass (required by complex codebases like torch_paras)
        │
        ▼
  3. Clang LibTooling Pass (ParaSConsumer.cpp)
     • Registers submit-with-parallelfor BEFORE generic submitCall
     • Invokes VarDeclReplacer & SubmitFunctionCallback
        ├─► ParaSVarDeclHandler.cpp: returns early for "gaudi" so sycl::queue stays sycl::queue
        └─► ParaSSubmitHandler.cpp:
              ├─► isVectorAddKernel() == true:
              │     Rewrites q.submit(...) -> ::paras_gaudi::add_f32(N, a, b, c, alpha)
              └─► Other q.submit(...):
              │     Rewrites q.submit(...) -> ::paras_gaudi::unsupported_kernel(lambda)
              └─► HandleHeaders(): injects #include <kem_gaudi/synapse_runtime.hpp>
        │
        ▼
  4. Executor.cpp
     • Compiles rewritten temporary C++ as ordinary host C++ (skips -x / --offload-arch)
     • Links -lDeviceDiscoveryModule + user-supplied -L/usr/lib/habanalabs -lSynapse
        │
        ▼
  5. Runtime Execution (synapse_runtime.hpp + device.cpp + gpu_detection.cpp + usm_alloc.hpp)
     • hl-smi discovers Intel Gaudi 2 (HL-225)
     • add_f32() enforces alpha == 1.0f, creates persistent sections + 1D tensors,
       builds "add_fwd_f32" graph, compiles recipe, retrieves tensor IDs,
       copies host -> HBM, launches on generic stream, copies HBM -> host, syncs
```

---

### 2.2 Detailed Component Breakdown (v0.1 in `ParaS-Compiler`)

#### A. CLI Driver & Executor (`src/driver/driver.cpp`, `src/driver/Executor.cpp`)
- `driver.cpp` extends `-parasdevice <backend>:<arch>` to accept `gaudi:gaudi2` (rejecting any other `gaudi` arch in v0.1).
- Emits `-DPARASDEVICE=3` and `-DPARAS_GAUDI_BACKEND=1`.
- Both `driver.cpp` (`row0` for LibTooling) and `Executor.cpp` (`prefix` for final compilation/linking) skip `-x <backend>`, `--offload-arch=<arch>`, and `--cuda-host-only` when targeting `gaudi`, keeping compilation in ordinary host C++ mode.

#### B. Preprocessor & Queue Type Consistency (`src/driver/Preprocessor.cpp`, `src/driver/ParaSVarDeclHandler.cpp`)
- **`Preprocessor.cpp`**: For `bkend_target[0] == "gaudi"`, inserts `#include "kem/threadpool.hpp"` alongside `<sycl/sycl.hpp>`. `sycl::handler::memcpy`, `handler::memset`, and `handler::parallel_for` are only declared in `handler.hpp` and defined in `kem/threadpool.hpp` (host) or `kem_gpu/gpu_threadpool.hpp` (CUDA/HIP); without `kem/threadpool.hpp`, `<sycl/queue.hpp>` fails Pass 1 compilation across `torch_paras` files.
- **`ParaSVarDeclHandler.cpp` (Why `sycl::queue` is preserved instead of rewritten to `threadpool`)**:
  - For CUDA/HIP, `VarDeclReplacer` rewrites `sycl::queue` → `cuda_threadpool`/`rocm_threadpool` because GPUs launch individual SIMT kernels through a threadpool. Gaudi is **not** a SIMT threadpool device—it executes **compiled SynapseAI graphs**, and `kem/threadpool.hpp`'s `threadpool` is hardcoded to `sycl::backend::host`.
  - Initially, `new-queue` (`new sycl::queue(...)`) rewrote to `new threadpool(...)` under Gaudi while `FieldDecl` (`sycl::queue*`) and return types (`sycl::queue&`) did not—breaking `torch_paras`'s `Queue::Impl` (`sycl::queue* = new threadpool(...)`).
  - Adding an early return for `bkend_target[0] == "gaudi"` (right after `vec-braced-*` handling) keeps `sycl::queue` intact everywhere on Gaudi, preserving `backend::gaudi` device identity and multi-TU C++ header/ABI consistency (`sycl::queue& Queue::sycl_queue()`), while `ParaSSubmitHandler` lowers `q.submit(...)` directly to SynapseAI graph execution.

#### C. AST Matcher Ordering & Kernel Lowering (`src/driver/ParaSConsumer.cpp`, `src/driver/ParaSSubmitHandler.cpp`)
- **Matcher priority (`ParaSConsumer.cpp`)**: `submit-with-parallelfor` is registered **before** `submitCall`. Both match `sycl::queue::submit(...)` and share `ProcessedCallSites`; registering `submitCall` first previously caused it to hijack `parallel_for` submissions into `unsupported_kernel` before `submit-with-parallelfor` could run.
- **Expression stripping (`stripExpr` in `ParaSSubmitHandler.cpp`)**: Unwraps parentheses, implicit casts, `ExprWithCleanups`, `MaterializeTemporaryExpr`, `CXXBindTemporaryExpr`, and **`CXXFunctionalCastExpr`** (Clang 21 represents `sycl::range<1>(N)` as `CXXFunctionalCastExpr` wrapping `CXXConstructExpr`).
- **Index matching (`simpleIndexRef`)**: Matches `sycl::id<1> i` across direct `DeclRefExpr`, `CK_UserDefinedConversion` (`operator size_t()`), `CXXMemberCallExpr`, and `CXXOperatorCallExpr`.
- **Safe `alpha` matching (`isVectorAddKernel`)**:
  - Checks `sycl::range<1>`, 1-parameter lambda, single-statement `BO_Assign` returning `float`, non-`const` `float*` output `out[i]`, and `BO_Add` RHS.
  - Accepts `a[i] + b[i]` (`alphaStr = "1.0f"`) **or** `a[i] + alpha * b[i]` / `a[i] + b[i] * alpha` (requiring *exclusively* one side of `BO_Mul` to be `ArraySubscriptExpr` and rejecting scalars that reference the work-item index `i` or `x[i] * y[i]`).
  - Emits `::paras_gaudi::add_f32(count, a, b, c, (float)(alpha))`.
- **Fallback & header injection**: Non-matching submits rewrite to `::paras_gaudi::unsupported_kernel(lambda)`. `HandleHeaders()` inserts `#include <kem_gaudi/synapse_runtime.hpp>` after the last `#include`.

#### D. SynapseAI Runtime (`include/kem_gaudi/synapse_runtime.hpp`)
Implemented against the real SynapseAI `1.22.1` `synapse_api.h` surface verified on `hcn04`:
- **`unsupported_kernel`**:
  - Default: triggers a dependent `static_assert` describing the supported v0.1 form.
  - Opt-in `-DPARAS_GAUDI_HOST_FALLBACK`: executes the closure on `sycl::queue{sycl::cpu_selector_v}` and waits, allowing frameworks like `torch_paras` to compile and run auxiliary kernels on CPU while lowering supported ops to Gaudi.
- **`Runtime` singleton**: Calls `synInitialize()`, `synDeviceAcquireByDeviceType(&device, synDeviceGaudi2)`, and **`synStreamCreateGeneric(&stream, device, 0)`** (note: `synStreamCreate` / `STREAM_TYPE_*` do not exist in SynapseAI `1.22.1`).
- **`add_f32(count, a, b, c, alpha)`**:
  1. **Alpha guard**: `if (alpha != 1.0f) throw std::runtime_error(...)` — prevents silent wrong math when `alpha != 1.0f`.
  2. **Persistent sections & 1D tensors**: Creates `synSectionCreate` + `synSectionSetPersistent(sec, true)` for `"A"`, `"B"`, `"C"` (`m_dims = 1`, `syn_type_float`, `DATA_TENSOR`) to satisfy Synapse section validation.
  3. **Graph & recipe**: Creates `"add_fwd_f32"` node (`synNodeCreate`), compiles via `synGraphCompile`, queries `synWorkspaceGetSize`, and retrieves tensor IDs via `synTensorRetrieveIds(recipe, names, ids, 3)`.
  4. **DMA & Launch**: Allocates pinned host memory (`synHostMalloc`), device HBM (`synDeviceMalloc`), copies inputs (`HOST_TO_DRAM`), launches `synLaunch(rt.stream, launchTensors, 3, workspace, recipe, 0)`, copies output (`DRAM_TO_HOST`), calls `synStreamSynchronize`, `memcpy`s back to `c`, and cleans up all per-call handles under mutex protection.

#### E. USM Without Hardware UVMA & Host Registry Lifetime (`include/sycl/usm.hpp`, `include/sycl/usm_alloc.hpp`)
- **Why `malloc_shared` uses host memory + software staging (no hardware UVMA on Gaudi):**
  - Unlike NVIDIA (`cudaMallocManaged`) or AMD (`hipMallocManaged`), **Intel Gaudi 2 has no hardware page-faulting Unified Virtual Memory (UVMA)** across PCIe, and the CPU cannot dereference a Gaudi HBM address (`uint64_t`).
  - In SYCL 2020, USM is an API contract rather than a hardware requirement: on non-UVMA accelerators, `malloc_device` maps to device HBM (`synDeviceMalloc`), `malloc_host` maps to pinned DMA-accessible host RAM (`synHostMalloc`), and `malloc_shared` must be managed in software.
  - In v0.1, `sycl::malloc_shared` falls through to `posix_memalign` + `register_host_alloc(...)` in host RAM, and `::paras_gaudi::add_f32` emulates shared-memory semantics at kernel launch via `synHostMalloc` + `synDeviceMalloc` + `HOST_TO_DRAM` / `DRAM_TO_HOST` DMA copies (in v0.5, this upgrades to persistent `synDeviceMalloc` HBM buffers with dirty-tracked/explicit DMA sync).
- **Immortal `host_registry()` singleton (`usm_alloc.hpp`)**:
  - `host_registry_mutex()` and `host_registry()` were changed from function-local static value objects to heap-allocated immortal singletons (`new std::mutex()`, `new std::map<...>()`).
  - **Why**: In `torch_paras`, `MemoryPool` (`DeviceState`) is constructed *before* the first `malloc_shared` call, so C++ reverse-order destruction previously destroyed `host_registry()`'s `std::map` *before* `~MemoryPool()` → `Queue::dealloc()` → `unregister_host_alloc()`, causing a `SIGSEGV` in `_Rb_tree_rebalance_for_erase` at Python exit.

#### F. Device Identity, Discovery & Selectors
- **`include/sycl/device.hpp` & `src/pruntime_system/device.cpp`**: Adds `backend::gaudi` and `platform("gaudi")`. Vendor `"Intel Gaudi"` maps to `backend::gaudi` and `platform("gaudi")`.
- **`src/pruntime_system/gpu_detection.cpp`**: `detect_gaudi2_accelerators()` probes `hl-smi` once per process (via `static const auto cached`), matching `"gaudi 2"`, `"gaudi2"`, or `"hl-225"`, populating `"Intel Gaudi 2"` (`96 GiB`, `24` CUs, `is_accelerator = true`).
- **`include/sycl/device_selector.hpp` & `include/utilities/selector_logic.hpp`**: Under `PARASDEVICE == 3`, `default_selector_v` scores `backend::gaudi` at `4`, `select_device_no_selector()` selects `backend::gaudi`, and `accelerator_selector_v` explicitly returns the Gaudi device (while rejecting GPU `PARASDEVICE` 1/2).
- **`PARAS_GAUDI_AS_GPU` runtime bridge (`device.cpp`)**: Because `DeviceDiscoveryModule` (`libDeviceDiscoveryModule.so`) is built when ParaS is built (without `PARASDEVICE=3`), a compile-time `#if PARASDEVICE == 3` check would compile out. Instead, `device::get_devices(gpu)` checks `std::getenv("PARAS_GAUDI_AS_GPU")` at runtime when no NVIDIA/AMD GPUs are present, exposing Gaudi 2 to consumers like `torch_paras` that query `device_type::gpu`.
- **Packaging & Docs**: `include/CMakeLists.txt` installs `kem_gaudi/`; `docs/GAUDI.md` and `README.md` document usage and `-lSynapse`. `include/kem_gpu/gpu_threadpool_execute_1D_async.hpp` clarifies that Gaudi bypasses the GPU threadpool.

---

### 2.3 `Framework-Torch-ParaS` (`torch_paras`) Integration (v0.1)

`torch_paras` (`csrc/compat/paras_compat.cpp`) is written as a clean SYCL client (`sycl::device::get_devices(gpu)`, `sycl::malloc_shared`, `sycl::free`, `sycl_queue().memcpy`, `sycl_queue().memset`). To compile and run `torch_paras` on Gaudi 2 with `parascc`, **4 minimal changes** were applied in `Framework-Torch-ParaS`:

1. **`CMakeLists.txt`**:
   - Accepted `sycl:gaudi:gaudi2` in `PTSYCL_DEVICE`.
   - Added `--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/11` for `parascc`.
   - Added `habana_include`, `-L/usr/lib/habanalabs -lSynapse`, and `-L${PARAS_HOME}/lib -lDeviceDiscoveryModule` (with rpaths) for `gaudi:`.
   - Added `python3.10` + `/usr/lib/x86_64-linux-gnu` to `find_library(PTSYCL_PYTHON_LIBRARY ...)`.
   - Set `CMAKE_CXX_STANDARD 20` for PyTorch `2.14.1+cpu` (`std::strong_ordering` / `<=>`).
2. **`scripts/build.sh`**:
   - Added `gaudi) DEVICE="sycl:gaudi:gaudi2" ;;` flavor (`./scripts/build.sh gaudi`).
3. **`csrc/core/kernels.h`**:
   - Guarded `compat::parallel_for` with `#if defined(PTSYCL_BACKEND_SYCL) && !defined(PARAS_GAUDI_BACKEND)` so generic templated PyTorch kernels fall back to `host_parallel_for(n, f)`.
4. **`csrc/ops/pointwise_ops.cpp` (`add_out`)**:
   - Added `#if defined(PARAS_GAUDI_BACKEND)` fast-path for contiguous `float32` tensors on `queue_for(out).is_gpu()`, submitting `q.submit` with `c_ptr[i] = a_ptr[i] + alpha_f * b_ptr[i]` so `parascc` lowers `aten::add.out` directly to `::paras_gaudi::add_f32` (`add_fwd_f32`).

---

### 2.4 Hardware Verification Results (`hcn04`)

All three levels were verified on `hcn04` (8× Intel Gaudi 2 `HL-225`, `GC_KERNEL_PATH=/usr/lib/habanalabs/libtpc_kernels.so`):

1. **Standalone SynapseAI Probe (`vadd_probe`, `g++`)**:
   - `TPC libraries loaded: 3` (`libComplexGuid.so`, `libTPCFuser.so`, `/usr/lib/habanalabs/libtpc_kernels.so`)
   - `GUID 'add_fwd_f32' accepted and graph compiled.` → `PASS (N=1024, guid=add_fwd_f32)`
2. **Standalone SYCL (`test_gaudi_vadd.cpp`, `parascc -parasdevice gaudi:gaudi2`)**:
   - `--otf` verified rewrite to `::paras_gaudi::add_f32(N, a, b, c, 1.0f).wait();`
   - Runtime: `Device: Intel Gaudi 2` → `PASS (ParaS SYCL -> Gaudi 2)`
3. **PyTorch via `torch_paras` (`_C.so` built via `./scripts/build.sh gaudi`, `PARAS_GAUDI_AS_GPU=1`)**:
   - `x = x_cpu.to("paras:0"); y = y_cpu.to("paras:0"); z = x + y`
   - `Devices: paras:0 paras:0`
   - `Gaudi 2 vs CPU allclose: True`
   - `torch.add(x, y, alpha=2.0)` → `PASS: alpha=2.0 rejected: paras_gaudi::add_f32: alpha != 1.0 is not supported on Gaudi v0.1 (got alpha=2.000000)`
   - Clean exit (`Exit code: 0`, zero teardown segfault).

---

### 2.5 Key Insights & Limitations from v0.1
1. **`GC_KERNEL_PATH` requirement**: TPC GUIDs like `add_fwd_f32` live in `/usr/lib/habanalabs/libtpc_kernels.so`, which is only loaded when `GC_KERNEL_PATH` is set (ComplexGuids like `add_f32` load by default via `libComplexGuid.so`).
2. **Per-op compile & PCIe overhead**: Every `add_f32` call builds and compiles a fresh Synapse graph, allocates HBM, copies host → HBM → host, and synchronizes—unusable for multi-op performance.
3. **No persistent HBM residency**: `malloc_shared` allocates host memory, forcing round-trip DMA on every kernel launch.
4. **Brittle AST pattern matching**: Cannot handle general SYCL lambdas, `TensorIterator`/functors, multi-dimensional ranges, `bfloat16`/`half`, or `nd_range`.
5. **`PARAS_GAUDI_AS_GPU` alias**: Reporting Gaudi under `device_type::gpu` is a temporary v0.1 bridge so `torch_paras` discovers Gaudi without rewriting its enumeration logic.

### 2.6 Files Changed in v0.1 (vs. Upstream `ParaS-Compiler` `main`)

#### `ParaS-Compiler` (18 files modified/added + `docs/proposal.md`)
| File | Status | Role in v0.1 |
|---|---|---|
| [src/driver/driver.cpp](file:///home/kilaruvd/ParaS-Compiler/src/driver/driver.cpp) | Modified | `-parasdevice gaudi:gaudi2` CLI parsing, `PARASDEVICE=3`, `PARAS_GAUDI_BACKEND=1`, skips offload flags |
| [src/driver/Executor.cpp](file:///home/kilaruvd/ParaS-Compiler/src/driver/Executor.cpp) | Modified | Skips `-x` / `--offload-arch` during host C++ compilation |
| [src/driver/Preprocessor.cpp](file:///home/kilaruvd/ParaS-Compiler/src/driver/Preprocessor.cpp) | Modified | Injects `kem/threadpool.hpp` for Gaudi Pass 1 parsing |
| [src/driver/ParaSVarDeclHandler.cpp](file:///home/kilaruvd/ParaS-Compiler/src/driver/ParaSVarDeclHandler.cpp) | Modified | Preserves `sycl::queue` types on Gaudi (skips `threadpool` rewrite) |
| [src/driver/ParaSConsumer.cpp](file:///home/kilaruvd/ParaS-Compiler/src/driver/ParaSConsumer.cpp) | Modified | Registers `submit-with-parallelfor` before `submitCall` |
| [src/driver/ParaSSubmitHandler.cpp](file:///home/kilaruvd/ParaS-Compiler/src/driver/ParaSSubmitHandler.cpp) | Modified | AST validation (`CXXFunctionalCastExpr`, `alpha * b[i]`) & `add_f32` / `unsupported_kernel` rewrite |
| [include/kem_gaudi/synapse_runtime.hpp](file:///home/kilaruvd/ParaS-Compiler/include/kem_gaudi/synapse_runtime.hpp) | Added | SynapseAI runtime (`synStreamCreateGeneric`, persistent sections, `add_fwd_f32`, `alpha` guard, `PARAS_GAUDI_HOST_FALLBACK`) |
| [include/sycl/usm_alloc.hpp](file:///home/kilaruvd/ParaS-Compiler/include/sycl/usm_alloc.hpp) | Modified | Heap-allocated `host_registry()` / `host_registry_mutex()` preventing `~MemoryPool()` teardown segfault |
| [include/sycl/device.hpp](file:///home/kilaruvd/ParaS-Compiler/include/sycl/device.hpp) | Modified | Adds `backend::gaudi` enum and `"gaudi"` platform enumeration |
| [include/sycl/device_selector.hpp](file:///home/kilaruvd/ParaS-Compiler/include/sycl/device_selector.hpp) | Modified | `default_selector_v` for `PARASDEVICE == 3` |
| [include/utilities/selector_logic.hpp](file:///home/kilaruvd/ParaS-Compiler/include/utilities/selector_logic.hpp) | Modified | `accelerator_selector_v` & no-selector Gaudi selection |
| [include/utilities/gpu_detection.hpp](file:///home/kilaruvd/ParaS-Compiler/include/utilities/gpu_detection.hpp) | Modified | Declares `detect_gaudi2_accelerators()` |
| [src/pruntime_system/device.cpp](file:///home/kilaruvd/ParaS-Compiler/src/pruntime_system/device.cpp) | Modified | Maps `"Intel Gaudi"` vendor & `PARAS_GAUDI_AS_GPU` runtime bridge |
| [src/pruntime_system/gpu_detection.cpp](file:///home/kilaruvd/ParaS-Compiler/src/pruntime_system/gpu_detection.cpp) | Modified | Cached `hl-smi` Gaudi 2 (`HL-225`) detection |
| [include/CMakeLists.txt](file:///home/kilaruvd/ParaS-Compiler/include/CMakeLists.txt) | Modified | Installs `kem_gaudi/` headers |
| [include/kem_gpu/gpu_threadpool_execute_1D_async.hpp](file:///home/kilaruvd/ParaS-Compiler/include/kem_gpu/gpu_threadpool_execute_1D_async.hpp) | Modified | Architectural comment noting Gaudi bypasses GPU threadpools |
| [docs/GAUDI.md](file:///home/kilaruvd/ParaS-Compiler/docs/GAUDI.md) | Added | Gaudi v0.1 build/link (`-lSynapse`) and `torch_paras` preview documentation |
| [README.md](file:///home/kilaruvd/ParaS-Compiler/README.md) | Modified | Links to `docs/GAUDI.md` and documents Gaudi 2 preview |
| [docs/proposal.md](file:///home/kilaruvd/ParaS-Compiler/docs/proposal.md) | Added | This design proposal & staged roadmap |

#### `Framework-Torch-ParaS` (`torch_paras`, 4 files modified on test branch)
| File | Status | Role in v0.1 |
|---|---|---|
| `CMakeLists.txt` | Modified | `sycl:gaudi:gaudi2` target, `--gcc-install-dir`, `habana_include`, `-lSynapse`, `-lDeviceDiscoveryModule`, `python3.10`, C++20 |
| `scripts/build.sh` | Modified | Adds `gaudi` build flavor |
| `csrc/core/kernels.h` | Modified | Routes generic templated `parallel_for` to `host_parallel_for` under `PARAS_GAUDI_BACKEND` |
| `csrc/ops/pointwise_ops.cpp` | Modified | `PARAS_GAUDI_BACKEND` fast-path in `add_out` lowering contiguous `float32` add to `add_f32` |

---

## 3. v0.5 Design Plan: Persistent HBM, Recipe Caching & Core AI Ops

### 3.1 Goal & Scope
Enable real multi-layer PyTorch inference/training demos (e.g., MLP, `Linear + ReLU`, small Transformer blocks) and multi-op SYCL programs to execute **resident in Gaudi 2 HBM** with minimal PCIe transfers and high-value SynapseAI MME/TPC operators.

### 3.2 Dependencies
- **SynapseAI SDK**: `synapse_api.h`, `perf_lib_layer_params.h` (`ns_BinaryWithAlphaKernel`, `synGEMMParams`, etc.), `libSynapse.so`, `libtpc_kernels.so` (`GC_KERNEL_PATH`).
- **ParaS USM Layer**: Extending `include/sycl/usm.hpp` and `include/sycl/usm_alloc.hpp` for `PARAS_GAUDI_BACKEND` to distinguish host vs HBM (`device`) pointers.
- **CLAP / `Framework-Torch-ParaS`**: `torch_paras` `enumerate_devices()` updated to query `device_type::accelerator` natively, plus `Queue::copy` / `Queue::memset` routed through Synapse DMA/memset when pointers are HBM-resident.

### 3.3 Technical Design Changes

#### 1. Persistent Gaudi HBM Memory Model (`include/sycl/usm.hpp`, `synapse_runtime.hpp`)
- **`sycl::malloc_device` → `synDeviceMalloc`**: Allocates persistent HBM (`uint64_t` device address tracked in a Gaudi allocation table in `usm_alloc.hpp`).
- **`sycl::malloc_host` → `synHostMalloc`**: Allocates page-locked host memory for fast DMA.
- **`sycl::malloc_shared`**: Either:
  - *Dual-backed shadow buffer* (pinned host + HBM with dirty-bit tracking on `queue::wait()` / kernel launch), OR
  - *HBM-primary + explicit `q.memcpy`*: In `torch_paras`, tensors on `paras:0` move to `malloc_device` (pure HBM) while `Queue::copy(dst, src, nbytes)` inspects pointer kind (Host vs HBM) and issues `synMemCopyAsync` (`HOST_TO_DRAM`, `DRAM_TO_HOST`, or `DRAM_TO_DRAM`) without CPU staging!
- **`sycl::free`**: Calls `synDeviceFree` or `synHostFree` based on the allocation registry.

#### 2. Recipe Cache & Asynchronous Stream Execution (`synapse_runtime.hpp`)
- **Recipe Cache**: Key `(op_id, dtype, ndim, shape[], strides[], params_hash)` → cached `synRecipeHandle` + `workspaceBytes` + `tensorIds`. Eliminates the ~tens-of-ms `synGraphCompile` cost on repeated tensor shapes.
- **Async Execution**: `add_f32` / op launchers enqueue onto `rt.stream` and return a `sycl::event` wrapping a `synEventHandle` (`synEventRecord`), deferring `synStreamSynchronize` / `synEventSynchronize` to `event::wait()` or `queue::wait()`.

#### 3. Expanded SynapseAI GUID Coverage
- **`alpha != 1.0f` Addition**: Lower to `binary_with_alpha_fwd_f32` (using `ns_BinaryWithAlphaKernel::Params{alpha, mode}` from `perf_lib_layer_params.h`).
- **MME Matrix Multiply (`gemm`)**: Hook `torch.mm` / `torch.matmul` / `aten::addmm` (and CLAP BLAS) directly to SynapseAI `"gemm"` MME nodes (`synGEMMParams`), unlocking Gaudi 2’s Matrix Multiplication Engines.
- **Elementwise & Reduction TPC GUIDs**: `relu_fwd_f32`, `gelu_fwd_f32`, `softmax_fwd_f32`, `layer_norm_fwd_f32`, `add_fwd_bf16`, `gemm_bf16`.
- **Multi-Dimensional Shapes**: Support 1D–4D (`SYN_MAX_TENSOR_DIM`) tensor descriptors instead of 1D-only.

#### 4. Clean `torch_paras` Device Enumeration
- Update `torch_paras/csrc/compat/paras_compat.cpp` (`enumerate_devices`) to query both `device_type::gpu` and `device_type::accelerator` (removing the need for `PARAS_GAUDI_AS_GPU=1` when `torch_paras` is updated).

### 3.4 What v0.5 Fulfills
- PyTorch models (`nn.Linear`, `ReLU`, `LayerNorm`, `MLP`) run end-to-end with tensors staying in Gaudi 2 HBM between layers.
- `torch.add(x, y, alpha=2.0)` and `torch.mm(x, y)` execute on Gaudi 2 silicon.
- Eliminates `synGraphCompile` overhead for repeated shapes via recipe caching.

### 3.5 Expected Files Changed / Added in v0.5
| Repository | File / Component | Planned Change |
|---|---|---|
| `ParaS-Compiler` | `include/sycl/usm.hpp`, `include/sycl/usm_alloc.hpp` | Add `PARAS_GAUDI_BACKEND` paths (`synDeviceMalloc`, `synHostMalloc`, HBM pointer registry, `synDeviceFree`) |
| `ParaS-Compiler` | `include/sycl/queue.hpp`, `include/sycl/event.hpp` | Async `memcpy`/`memset` via Synapse DMA (`HOST_TO_DRAM`, `DRAM_TO_HOST`, `DRAM_TO_DRAM`) and `synEventHandle`-backed `event::wait()` |
| `ParaS-Compiler` | `include/kem_gaudi/synapse_runtime.hpp` *(split into `kem_gaudi/` modules)* | Recipe cache, `binary_with_alpha_fwd_f32`, MME `gemm`, `relu_fwd_f32`, `layer_norm_fwd_f32`, multi-dim descriptors, `bf16`/`fp16` |
| `ParaS-Compiler` | `src/driver/ParaSSubmitHandler.cpp` | Expand AST matchers for multi-dim `sycl::range` and elementwise ops (or library-level dispatch hooks) |
| `ParaS-Compiler` | `src/pruntime_system/device.cpp` | Remove `PARAS_GAUDI_AS_GPU` workaround once `torch_paras` queries `accelerator` directly |
| `Framework-Torch-ParaS` | `csrc/compat/paras_compat.cpp` | Enumerate `device_type::accelerator` natively; use `malloc_device` for Gaudi HBM tensors |
| `Framework-Torch-ParaS` | `csrc/ops/pointwise_ops.cpp`, `csrc/ops/clap_dnn_adapter.cpp` / `fused_ops.cpp` | Dispatch `add` (any `alpha`), `mm`/`addmm`/`linear` (`gemm`), `relu`, `gelu`, `layer_norm` to Gaudi runtime |

---

## 4. v1.0 Design Plan: General SYCL-to-Gaudi Compilation via ParaS IR & TPC

### 4.1 Goal & Scope
Achieve full **"Code Once, Execute on All"** SYCL 2020 parity on Intel Gaudi alongside NVIDIA CUDA and AMD HIP—allowing **arbitrary** user-written SYCL kernels (not just fixed AST patterns or pre-canned Synapse GUIDs) to compile and execute on Gaudi 2/3, plus multi-card distributed execution.

### 4.2 Dependencies
- **ParaS IR**: A unified mid-level kernel IR inside `ParaS-Compiler` (replacing brittle Clang AST string rewriting in `ParaSSubmitHandler.cpp`).
- **TPC Compiler Toolchain (`tpc-llvm` / Intel Gaudi TPC-C LLVM backend)**: Required to compile arbitrary kernel IR/C into Gaudi TPC ELF binaries (`tpc_elf`) loadable by SynapseAI (`synNodeCreate` with custom TPC kernel binary/GUID).
- **HCCL (`hccl.h`, `libhccl.so`)**: Intel Gaudi Collective Communications Library for multi-card collectives across the 8× HL-225 cards.

### 4.3 Technical Design Changes

#### 1. Replace AST Pattern Matching with ParaS IR Lowering
- In v0.1, `ParaSSubmitHandler.cpp` uses fragile Clang AST matchers (`isVectorAddKernel`) that break on helper functions, `TensorIterator`, control flow, or multi-statement kernels.
- In v1.0, `ParaS-Compiler` lowers SYCL `parallel_for` / `nd_range` / `single_task` lambdas into **ParaS IR**:
  - **High-level pattern/idiom recognition on IR** *(fast path)*: Recognizes standard linear algebra / tensor idioms (GEMM, elementwise binary/unary, reductions) and emits native SynapseAI MME/TPC GUIDs for peak MME utilization.
  - **General TPC-LLVM codegen** *(fallback path)*: Lowers arbitrary ParaS IR (loops, branches, custom math, `sycl::nd_item`, local memory / `local_accessor`) to **TPC-C / LLVM IR → TPC ELF** via `tpc-llvm`, registering the compiled ELF with SynapseAI so **any** valid SYCL kernel runs on Gaudi TPC cores.

#### 2. Synapse Graph Fusion & Command-Group DAGs
- Instead of 1-node-per-submit graphs, map SYCL command-group dependencies (`handler::depends_on`, `sycl::accessor` read/write hazards, in-order/out-of-order queues) into **multi-node `synGraphHandle` DAGs**, letting SynapseAI’s graph compiler fuse producer/consumer TPC ops in SRAM and eliminate intermediate HBM traffic.

#### 3. Full SYCL 2020 & Multi-Card Support
- Support `sycl::buffer` / `sycl::accessor`, `sycl::nd_range`, work-group barriers (`group_barrier`), `sycl::vec`, `sycl::half` / `bfloat16`, and reductions.
- Multi-device `sycl::queue` selection across all 8 Gaudi 2 cards (`hl-smi` device ordinals `0..7` → `synDeviceAcquire` by PCI bus ID / module ID) + HCCL collectives for distributed `torch_paras`.

### 4.4 What v1.0 Fulfills
- Arbitrary C++/SYCL 2020 applications (HPC kernels, custom ops, `CLAP`, full `Framework-Torch-ParaS`) compile once with `parascc -parasdevice gaudi:gaudi2` and run natively on Gaudi silicon.
- Removes all `PARAS_GAUDI_HOST_FALLBACK` and AST-subset restrictions.

### 4.5 Expected Files Changed / Added in v1.0
| Repository | File / Component | Planned Change |
|---|---|---|
| `ParaS-Compiler` | `src/ir/` *(new ParaS IR subsystem)* | Mid-level kernel IR representing `parallel_for`, `nd_range`, `accessor`, barriers, and reductions |
| `ParaS-Compiler` | `src/backends/gaudi/` *(new Gaudi IR lowering + TPC codegen)* | IR-to-Synapse-DAG builder (graph fusion) + `tpc-llvm` lowering to custom TPC ELFs for arbitrary SYCL kernels |
| `ParaS-Compiler` | `src/driver/ParaSSubmitHandler.cpp`, `ParaSConsumer.cpp` | Retire ad-hoc AST string rewriting for Gaudi in favor of ParaS IR extraction |
| `ParaS-Compiler` | `src/driver/driver.cpp`, `Executor.cpp` | Support multi-arch Gaudi targets (`gaudi2`, `gaudi3`), TPC ELF linking/embedding, and `-lhccl` |
| `ParaS-Compiler` | `include/kem_gaudi/` | Multi-node `synGraphHandle` DAG execution, `sycl::buffer`/`accessor` support, and multi-card HCCL runtime |
| `ParaS-Compiler` | `src/pruntime_system/gpu_detection.cpp`, `device.cpp` | Full multi-card Gaudi ordinal/PCIe mapping (`0..7`) |
| `Framework-Torch-ParaS` | `csrc/core/kernels.h`, `csrc/ops/*` | Remove Gaudi-specific `PARAS_GAUDI_BACKEND` workarounds; compile standard `torch_paras` SYCL kernels directly via ParaS IR + HCCL distributed backend |
