# Intel Gaudi 2 in ParaS v0.5

This experimental Linux target runs a subset of USM-based SYCL programs on
Intel Gaudi 2 (HL-225). The compiler recognizes standard operations and emits
C++ calls to a SynapseAI runtime. Synapse compiles graphs for TPC and MME.
There is no ParaS IR, custom TPC kernel compiler, or general SYCL device code
generator in this target.

## Build and select a card

Build and install ParaS as usual with LLVM 21. Use C++20 for applications.
The target SDK is SynapseAI 1.22.1. Provide both `synapse_api.h` and
`perf_lib_layer_params.h` on the include path. Use the same target and
fallback settings for every translation unit in an executable or extension.
Rebuild and reinstall the compiler, headers and `libDeviceDiscoveryModule.so`
together. All consumers must use one copy of that shared library and a
compatible C++ ABI. The new `registry_v2` symbol checks common ABI differences
at link or load time. Rebuild existing extensions. Keep provider libraries and
Synapse loaded until all callbacks, events, queues and allocations are gone.
Building the compiler and discovery library still requires no Synapse SDK.

```bash
hl-smi -Q name,module_id,index,memory.total,driver_version --format=csv,noheader,nounits
export GC_KERNEL_PATH=/usr/lib/habanalabs/libtpc_kernels.so
parascc -parasdevice gaudi:gaudi2 -std=c++20 -I/usr/include/habanalabs \
  tests/gaudi/smoke.cpp -L/usr/lib/habanalabs \
  -Wl,-rpath,/usr/lib/habanalabs -lSynapse -o gaudi-smoke
GAUDI_TEST_MODULE=0 ./gaudi-smoke
```

Choose a module ID from the first command. The test variable only filters
the smoke test. Applications select a device directly.

```cpp
#include <sycl/sycl.hpp>

auto cards = sycl::device::get_devices(sycl::info::device_type::accelerator);
sycl::queue q(cards.at(0), sycl::property_list{sycl::property::queue::in_order{}});
```

A default queue or `sycl::accelerator_selector_v` selects the first visible
Gaudi 2. `device::get_native_id()` is the module ID from `hl-smi`. It can
differ from the vector index and the acquired `synDeviceId`. Acquisition is
lazy and uses `synDeviceAcquireByModuleId`. The runtime shares a card across
its queues and allocations. Cross-module USM operations are rejected. Use
separate processes per module if the installed runtime limits acquisition.

Set visibility before the first query. Discovery is cached. Following
[Intel's device selection conventions](https://docs.habana.ai/en/latest/Orchestration/Multiple_Tenants_on_HPU/Multiple_Dockers_each_with_Single_Workload.html),
`HABANA_VISIBLE_MODULES` selects module IDs and `HABANA_VISIBLE_DEVICES`
selects physical indices. ParaS accepts `all` or comma-separated nonnegative
integers. It applies both filters when supplied. An empty or invalid list
selects no cards. This filter cannot grant access to a hidden card.

The [hl-smi query](https://docs.habana.ai/en/latest/Management_and_Monitoring/Embedded_System_Tools_Guide/System_Management_Interface_Tool.html)
uses PATH, then `/usr/bin/hl-smi`. Older tools can return only name, module
and optionally index. Without an index an explicit index list selects no
cards. If memory or driver metadata is unavailable, the defaults are 96 GiB
and `unknown`. An image without hl-smi cannot enumerate cards in v0.5.

Set `PARAS_GAUDI_AS_GPU=1` for legacy code that enumerates
`device_type::gpu`. Returned devices still report `is_accelerator()` and
`backend::gaudi`. Prefer the accelerator query for new code. Keep
`PARAS_SHOW_ALL_DEVICES` unset during normal execution. Visibility of other
platforms does not enable mixed-backend submissions.

## Memory and ordering

| Storage | Behavior |
|---|---|
| `malloc_device` and `aligned_alloc_device` | Persistent HBM. Kernels bind native addresses directly. CPU dereference is invalid. |
| `malloc_host` | DMA-pinned host storage. Use it for asynchronous copies. |
| `malloc_shared` | Pinned host storage with explicit, stream-ordered staging. Each kernel uploads its inputs and downloads its outputs. Wait before CPU access. |
| Ordinary host pointers | A reusable pinned bounce buffer makes transfers blocking. Host-to-host operations also wait for stream order. |

Gaudi 2 provides no fault-based shared memory. Use device allocations for
chains of operations that should remain in HBM. Each device allocation
reserves an inaccessible Linux virtual address range so identical native
addresses on different cards cannot collide in the USM registry. It consumes
address space without allocating a host copy. Pointer arithmetic within the
allocation is translated to byte offsets for DMA, kernels and interop.

```cpp
void scaled_relu(sycl::queue &q, const float *x, const float *y,
                 float *out, size_t n, float alpha) {
  auto a = sycl::malloc_device<float>(n, q);
  auto b = sycl::malloc_device<float>(n, q);
  auto c = sycl::malloc_device<float>(n, q);
  auto left = q.copy(x, a, n);
  auto right = q.copy(y, b, n);
  auto sum = q.submit([&](sycl::handler &h) {
    h.depends_on(left);
    h.depends_on(right);
    h.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
      c[i] = a[i] + alpha * b[i];
    });
  });
  auto active = q.parallel_for(n, sum, [=](sycl::id<1> i) {
    c[i] = sycl::max(c[i], 0.f);
  });
  q.copy(c, out, n, active).wait_and_throw();
  sycl::free(a, q);
  sycl::free(b, q);
  sycl::free(c, q);
}
```

Queue copies share a stream. Submissions on one stream are serialized even
without the in-order property. Independent queues have separate streams.
Same-module native dependencies use stream waits. Foreign devices require
a host wait. Keep buffers alive through completion, especially for host tasks.
While a deferred command has yet to finish, freeing a registered operand can
throw `std::logic_error`. Wait for its event and retry. This early rejection
leaves the allocation usable.
Free waits on the last recorded use of the allocation on each participating
stream. A native address exported via interop also requires a device wait,
since outside code can submit work on other streams. Failed submission
recovery may need that wait as well. If synchronization or native release
fails during free, the allocation stays registered and rejects new submissions.
Retry free after resolving the failure. The process-lifetime registry supports late extension destructors.

Each stream retains up to 128 recipes keyed by GUID, types, shapes and
parameters, including the exact alpha bits. Strides follow from the
contiguous shape. Each recipe retains its tensor IDs and workspace size.
Workspace, temporary outputs for in-place operations, staging buffers and
native events are reused. A miss at capacity replaces the least recently
used recipe after waiting for its last use. Growing a live scratch buffer
can still synchronize the stream. Queue profiling uses host timestamps.

## Supported operations

The driver replaces only the kernel lambda in recognized `queue::parallel_for`
and `handler::parallel_for` calls. This preserves captures, range evaluation,
command-group setup and dependencies, including with `PARAS_NO_QUEUE_REWRITE=1`.
Memory shortcuts use the queue runtime directly. Use `--otf` to inspect
the generated C++. For a function template, the driver considers concrete
instantiations seen in the translation unit. All must agree on the same edit
at a shared lambda site. Split incompatible specializations into separate
helpers or use explicit operations.

- Pointwise assignments use a common linear index. Use `id<1>`, `size_t`,
  `item<D>::get_linear_id()`, or contiguous row-major expressions such as
  `i[0] * width + i[1]`. The captured width must match the range. Named
  pointers, pointer members and invariant pointer offsets are supported.
- Binary expressions include addition, subtraction, multiplication, division,
  min, max, fmin and fmax. Scaled add and subtract take a work-item-independent
  float multiplier. Unary forms include negation, absolute value, sqrt, exp,
  tanh, casts and ReLU. Use the explicit API for GELU and sigmoid.
  `std::max(x, 0.f)` can preserve a NaN or negative zero in x and is excluded
  from ReLU matching. Use `sycl::max(x, 0.f)` only where device ReLU semantics
  are acceptable. Use float scalars such as `2.f` to avoid double promotion.
- Scalar SYCL reductions accept plus, minimum and maximum with a direct
  input element and a reducer reference. Existing output values participate
  unless initialization to the identity was requested.
- A canonical two-dimensional float accumulation loop lowers to GEMM.
  Either multiplication order is supported. Use a `size_t` loop counter with
  unsigned dimensions or literals. An `int` loop needs literal K and N with
  K × N fitting in signed 32 bits. See [smoke.cpp](../tests/gaudi/smoke.cpp).
  Use the explicit API for different loop structures, batched products and biases.

The following functions in `paras_gaudi` return `sycl::event`. All accept
an optional final vector of dependencies. Shapes use row-major order and
rank 1 through 4. Storage types are `float`, `sycl::half`, `_Float16` and
`paras_gaudi::bfloat16`. Availability and numerical precision depend on
the installed kernel library and device. Validate tolerances for your model.

| Example call | Meaning |
|---|---|
| `binary(q, op::add, {m,n}, x, y, out, alpha)` | Elementwise x + alpha × y |
| `unary(q, op::gelu, {m,n}, x, out)` | GELU with approximation disabled |
| `unary(q, op::cast, {m,n}, x, out)` | Convert to the output storage type |
| `reduce(q, op::mean, {m,n}, 2, x, out)` | Reduce columns, retaining shape {m,1}. Bit i selects axis i. Other kinds are sum, reduce_min and reduce_max. |
| `gemm(q, {m,n}, k, a, b, out)` | Multiply {m,k} by {k,n}. Pass true after out for transposed B. |
| `gemm(q, {batch,m,n}, k, a, b, out)` | Batched GEMM with matching leading dimensions on both operands |
| `linear(q, m, k, n, x, weights, out, bias)` | Multiply by transposed {n,k} weights and add optional {n} bias |
| `addmm(q, m, k, n, bias, a, b, out, alpha, beta)` | alpha × AB + beta × bias. Pass true after beta for vector bias. |

Unsupported kernels fail compilation by default. For bring-up,
`-DPARAS_GAUDI_HOST_FALLBACK` runs unrecognized range, nd-range and
single-task closures synchronously on the CPU after dependencies complete.
It refuses execution while any Gaudi device USM is live, since a closure can
hide HBM pointers. Use host-accessible storage in this mode. Unsupported
reductions, buffers and accessors are outside this fallback. Graph compilation
and launch errors are reported to the caller. A PerfLib warning at startup
means the runtime could not confirm that `libtpc_kernels.so` loaded. Set
`GC_KERNEL_PATH` before the first Synapse call.

## Library integration

Use `q.parasSYCL_enqueue_custom_operation` to enqueue native work in stream
order. The returned event covers work submitted to that stream by the
callback. A `handler::host_task` runs on a worker after earlier commands
and dependencies complete. The event includes native work queued in the
callback. The runtime reuses a worker per busy stream and joins workers at
normal process exit. Copies, fills and typed operations can queue behind a
pending host task or host dependency. They return an event before executing.
Execution errors on that path are asynchronous. Native custom operations
may borrow caller state and can still block during submission. Capture by
value or keep referenced objects alive. Drain queues before unloading code.
Use `wait_and_throw()` to deliver task errors to the async handler. Without
a handler, it rethrows the error. A plain wait only waits for completion.

```cpp
constexpr auto backend = sycl::backend::gaudi;
auto done = q.parasSYCL_enqueue_custom_operation([&](sycl::interop_handle ih) {
  auto stream = ih.get_native_queue<backend>();
  auto device = ih.get_native_device<backend>();
  auto address = ih.get_native_mem<backend>(device_ptr);
  // Enqueue the library call on stream using device and address.
});
```

The handles are borrowed. Use `get_native_mem` only for device USM.
`sycl::get_native<sycl::backend::gaudi>(q)` also exposes the stream.
Requesting the native device directly via `sycl::get_native` keeps the
acquired module alive for the process lifetime.

For Torch-ParaS, build the extension with the Gaudi target and SDK flags.
Use accelerator discovery or the compatibility variable. Its shared
allocator incurs transfers at each kernel. For resident tensors, route
supported dispatches to the explicit operations, switch their storage to
device USM and stage unsupported CPU paths explicitly. Generic functors
inside framework headers cannot be assumed to match the compiler patterns.
CLAP can call the GEMM API or use the native callback above. Neither
companion project is modified by this backend.

## Verification

These tests are opt-in. Run them after rebuilding and installing a Gaudi
change. They do not run on every ParaS commit. From the repository root,
put the matching `parascc` on PATH and use a C++20 host compiler. Override
`PARASCC`, `CXX`, `SYNAPSE_INCLUDE` and `SYNAPSE_LIB` for other installations.

```bash
tests/gaudi/run.sh
tests/gaudi/run.sh sanitize
GAUDI_TEST_MODULE=0 tests/gaudi/run.sh hardware
tests/gaudi/run.sh hardware
```

The first two modes work on Linux without hardware or an SDK. When the
default SDK headers are absent the runner uses isolated test declarations
in `tests/gaudi/stubs`. They are never installed. Set `SYNAPSE_INCLUDE`
explicitly to require SDK headers and catch signature changes. The sanitizer
mode adds ASan and UBSan. The mock uses two simulated modules and eager CPU
operations, so it cannot validate DMA timing, the SDK ABI or installed GUIDs.

| Test | Regression coverage |
|---|---|
| [smoke.cpp](../tests/gaudi/smoke.cpp) | Selection, queue copies, native waits, DMA, fill, bounds, interop, operations, zero K, nonuniform weights and warm launches without host transfers |
| [regression.cpp](../tests/gaudi/regression.cpp) and [provider.cpp](../tests/gaudi/provider.cpp) | Hidden-library allocation and cross-boundary free, last-use waits, protected padding, failed frees, recovery, visibility, native address zero, gated cross-queue work, early free, async errors, event retention and eviction at 129 shapes |
| [fallback.cpp](../tests/gaudi/fallback.cpp) | Rejection by default, mixed template specializations, signed zero, NaN, explicit CPU fallback and device memory safety |
| [types.cpp](../tests/gaudi/types.cpp) and [teardown.cpp](../tests/gaudi/teardown.cpp) | Template and mixed-precision compilation under `-Werror`, named kernels, worker shutdown and late frees across translation units |

The runner also checks transformed source and the queue-rewrite opt-out.
A timeout guards the asynchronous ordering tests. Run with assertions enabled.

The hardware mode links `-lSynapse` and defaults to all visible Gaudi 2
modules. On hcn04, confirm the installed 1.22.1 headers and libraries,
run each available module, then check concurrent acquisition where supported.
The hardware path adds f16 and bf16 casts, addition and scaled addition. Profile repeated
launches after warm-up for graph compilation, DMA traffic and stream overlap.
Validate the full Python extension, process shutdown and CLAP dispatch on
the target system after integrating the companion projects.

## Engineering review and future work

- [Production-readiness audit and prioritized non-IR improvements](GAUDI_AUDIT.md)
- [ParaS team notes, upstream reproductions and integration handoff](GAUDI_TEAM_NOTES.md)
- [Proposed migration after ParaS IR](GAUDI_POST_IR.md)
