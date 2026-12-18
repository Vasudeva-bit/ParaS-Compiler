# Gaudi 2 engineering handoff and ParaS team notes

Review base `upstream/main` at `ef073a2`, implementation through `746d88d`.
For subsequent fixes and regression coverage, see the
[audit follow-up](GAUDI_AUDIT.md#follow-up-on-pg_v05).
Use [the build and API guide](GAUDI.md) for commands, [the audit](GAUDI_AUDIT.md)
for release decisions and [the IR plan](GAUDI_POST_IR.md) for future compiler work.

## What changed and why

| Revision | What to study |
|---|---|
| `6600492..62dc38a` | Original Gaudi prototype. Read `git show gaudi:docs/proposal.md` and `git show gaudi:include/kem_gaudi/synapse_runtime.hpp` for historical assumptions. |
| `6600492..ef073a2` | Upstream introduced first-class queues, shared native event state, centralized USM, platform filtering and revised compiler passes. The upstream unique temporary file implementation supersedes the old parallel-build workaround. |
| `4aac167` | Host C++ target in both driver passes. Avoid GPU language flags, prelude and offload attributes. Discover HL-225 by module ID through the shared discovery library. |
| `6847c7b` | Device and allocation lifetime in `kem_gaudi/device.hpp`, DMA and events in `stream.hpp`, recipes in `graph.hpp`, typed operations and handler integration in `runtime.hpp`. |
| `fd714dd` | `ParaSGaudi.cpp` matches individual lambdas. Keeping the outer queue and command group preserves local declarations, range evaluation, explicit dependencies and returned events. |
| `746d88d` | Build guide and tests for mocks, sanitizer runs, shared-library teardown and hardware. |
| `2ffe387` and `a915fa2` | Shared ownership, allocation fences, retryable failures, empty contractions, asynchronous errors, targeted recipe eviction and SDK-free regressions. |
| [Follow-up to a915fa2](GAUDI_AUDIT.md#independent-audit-follow-up-at-a915fa2) | Template matching, compile-only flags, ABI guard, worker reuse, deferred submissions, discovery filters and remaining production risks. |

### Upgrade checks for extension authors

Reinstall the compiler, discovery library and headers together. Rebuild
every Gaudi extension. A missing `registry_v1` or `registry_v2` symbol can
indicate stale binaries, different library search paths or incompatible
C++ build settings. Compare `ldd` output and inspect the registry import
and export with `nm -DC`. Do not bypass the guard by aliasing symbols.

Select modules before the first discovery query. Test both ID namespaces
on your deployment. A container's physical index can differ from its module
ID. See [device selection](GAUDI.md#build-and-select-a-card). Record the
driver, memory, SDK build, visible cards and any restrictions with results.
Keep all callback code loaded through completion. Inspect asynchronous
errors with `wait_and_throw()` before releasing pools.

### Lessons carried forward from v0.1

- Selecting any available card could silently run work on a different module.
  Discovery order, module ID and acquired device handle are separate identities.
  The GPU enumeration bridge preserves accelerator identity.
- The prototype compiled, allocated, transferred and synchronized for each add.
  Device USM now stays resident, queue copies share a stream, and recipes,
  workspace and events are reused. Host and shared allocations still stage.
  Native events have no host future. Waiting on the stream covers commands
  that the upstream pending-event list can skip.
- Unit-alpha-only addition became parameterized add and subtract. The cache
  distinguishes mode and exact float bits. Index-dependent scalars and
  unrecognized body shapes must be rejected or explicitly handled on CPU.
- Late extension pool destruction previously accessed a destroyed USM map.
  The registry and lock now survive static destruction. Extracting a record
  avoids default device discovery during free. This protects teardown within
  one registry. The hidden-provider mock checks cross-library frees. Real extension unloading still needs validation.
- Release tensor references before destroying the graph. The graph invalidates
  connected handles. Keep graph-local GELU output separate from persistent I/O.
- Preserve the working SDK conventions from hcn04. Link `-lSynapse`, use
  `synStreamCreateGeneric`, persistent sections, recipe tensor IDs and the
  six-argument launch. Set `GC_KERNEL_PATH` before initialization. A successful
  compilation of the C++ wrapper cannot confirm a GUID is installed.

## Independent upstream findings for the ParaS team

These line numbers refer to **ef073a2**. These are review notes only. The
Gaudi-specific paths do not repair the general CPU or mixed-GPU cases.

| Priority and location | Evidence and consequence | Proposed upstream change and regression test |
|---|---|---|
| High, `include/kem/threadpool.hpp` 550–556 | CPU handler copies and fills via memcpy/memset execute immediately despite `deps_`. A probe copied 42 before a pending dependency was fulfilled. The memset path has the same omission by inspection. | Honor dependency completion before both operations. Test a delayed producer, both memory commands, and their returned events with queue rewriting disabled. |
| High, `include/kem/usm_core.hpp` 97–99 and 118–138 | The host path assumes at least 256-byte natural alignment from malloc. In one run 31 of 32 simultaneously live 32-byte host allocations failed requested 256-byte alignment. Counts depend on the allocator. | Use a guaranteed host alignment or checked over-allocation and retain the original base. Test powers of two through page size, zero size, overflow, interior queries and free. |
| Medium, `include/sycl/device.hpp` 503–505 and 1185 onward | Equality and hash use ordinal and device category. CUDA 0 and HIP 0 can compare equal when both are visible. This is a code finding without a mixed-GPU run. | Include backend in equality and hashing. With all devices visible, insert two different backends at ordinal zero into an unordered set and require two entries. |
| Low, compiler link arguments | Compile-only invocations produced Clang unused linker input warnings for discovery library flags. This can affect builds using warnings as errors. | Fixed for Gaudi only. Check compile-only, syntax-only, shared-library and executable modes before changing common driver behavior. |

To repeat the CPU dependency probe, create a pending event using
`sycl::event::paras_async(gate.get_future().share(), {})` with a
`std::promise<void> gate`. Submit a handler on a worker thread that depends
on that event and copies an integer from 42 into a zero-initialized destination.
Check for worker completion before opening the gate. Read the destination only
after the worker has returned. Always open the gate and join before exit.
For alignment, retain 32 results from `sycl::aligned_alloc_host(256, 32, q)`
and count non-null addresses whose low eight bits are nonzero before freeing.
The local probes used the original upstream headers and the locally built
discovery library.

## Evidence and outstanding integration work

Local evidence comes from LLVM 21.1.8, a CPU vector-add run, two simulated
modules (2 and 5), the test runner in normal and sanitizer modes, and a
compile of the hardware smoke translation unit. ASan, UBSan and LeakSanitizer
passed with process inspection permitted. The generated code was inspected
with `--otf`, including the queue-rewrite opt-out. Unsupported kernels and
`gaudi:gaudi3` were rejected. The documented scaled ReLU example ran with
the mock. Neither CUDA nor HIP execution was exercised.

The SDK was unavailable locally. The build used a [public Synapse header
snapshot](https://github.com/heyuanliu-intel/Intel_Gaudi3_Software/tree/main/synapse/include)
and the corresponding [PerfLib declarations](https://github.com/heyuanliu-intel/Intel_Gaudi3_Software/blob/main/specs_external/perf_lib_layer_params.h).
GUID and parameter research used the [Intel bridge v1.22.0-740](https://github.com/HabanaAI/gaudi-pytorch-bridge/tree/v1.22.0-740/hpu_ops/backend).
These references cannot establish compatibility with the target 1.22.1-97ec1a4
installation. The hardware tests in [the guide](GAUDI.md#verification) remain pending.

**Torch-ParaS.** An external probe compiled the unmodified
`csrc/compat/paras_compat.cpp` with C++20, `PTSYCL_BACKEND_SYCL`, local
PyTorch 2.16 CPU libraries and the mock. It enumerated the second simulated
card, allocated shared storage, copied, zeroed, computed x + 2y, validated
the result and freed storage. This exercised the compatibility layer only.
For the extension, add Gaudi build flags, select accelerators, dispatch
contiguous supported operators explicitly before the generic functor path
in `csrc/core/kernels.h`, and provide intentional CPU staging for unsupported
operators. Switch tensors to device USM only once those paths are safe.
Test aliasing, views, dtype promotion, autograd support or explicit rejection,
device guards, streams, repeated Python shutdown and a small model against CPU.

**CLAP.** Validate a single GEMM first. Borrow the stream and device through
interop, translate device USM inside the callback, and return completion on
the same stream. Confirm allocator ownership across shared libraries before
passing pointers between them. Check independent queues and compare a
non-square product with a CPU reference. No CLAP execution was available.
