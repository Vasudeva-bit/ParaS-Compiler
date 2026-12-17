# Gaudi v0.5 production-readiness review

Reviewed `pg_v0.5` at `746d88d` against `ef073a2` on 17 December 2026.
This review covers the current non-IR design. All changes suggested below
are recommendations for that revision. See the follow-up below for changes
made after this audit.

## Follow-up on pg_v0.5

The findings below preserve the original evidence at `746d88d`. The
[current regression suite](GAUDI.md#verification) covers these subsequent
non-IR fixes.

| Original finding | Follow-up and remaining limits |
|---|---|
| Hidden library ownership | One versioned registry in the discovery library shares card leases, initialization and USM. Tested with an independently built hidden-visibility provider and executable sharing one mock library. Unloading a provider with live objects or mixing incompatible C++ ABIs remains unsupported. |
| Empty contraction | Zero K uses ordered zero initialization without touching the inputs. The normal bias and scaling path applies to addmm and linear. Tests cover empty batches of data, vector bias and device and shared destinations. |
| Host task exceptions | Tasks now run on workers outside the submission lock. Tests delay a dependency, query the same queue, check ordering and verify single delivery with and without a handler. Device submission after a host task may block. Worker count and cross-queue contention still need stress testing. |
| Bounds and recovery | Protected mapping padding is rejected. Failed free retains the record for retry and blocks reuse. Fault injection covers allocation, compilation, launch, record, stream drain, event and device synchronization and free. If both stream and device drain fail during destruction, the runtime logs and retains resources until process exit to avoid releasing live work. |
| Synchronization and cache | Last-use events replace general device waits on free. Exported addresses and uncertain recovery retain conservative waits. Eviction waits only on the least recently used entry. Tests check call counts and reuse, not hardware speed. |

**Current decision — continue hardware validation.** The mock confirms the
listed behaviors. The target SDK, hardware concurrency, numerical edge cases
and real performance still need independent evidence.

## Original review at 746d88d

**Decision — keep experimental.** The branch is suitable for controlled
Gaudi 2 bring-up. It falls short of production readiness for a general
SYCL backend or a multi-library PyTorch deployment. A valid device pointer
can lose its identity across library boundaries. Hardware support and
throughput remain unverified. Address those issues before broader rollout.

## Comparison criteria

[AdaptiveCpp's runtime backend interface](https://github.com/AdaptiveCpp/AdaptiveCpp/blob/develop/include/hipSYCL/runtime/backend.hpp)
separates backend identity, hardware management, allocation and execution.
ParaS already separates device discovery and queue execution. Gaudi state
ownership is spread across inline headers, and the public queue and handler
contain several backend branches. The highest-value improvement is one
well-defined owner for allocator and device state.

[PyTorch's accelerator operator guide](https://docs.pytorch.org/docs/2.15/accelerator/operators.html)
describes operator registration, fallback and autograd integration.
The typed Gaudi functions are useful dispatch targets. A compiler pattern
match alone provides no framework contract for dtype promotion, views,
mutation, autograd or unsupported operations. Require tests at the actual
framework boundary. This is a design comparison, with no claim of equivalent
coverage, benchmark results or certification by either project.

Keep the focused target flag, use of upstream queue identity and events,
conservative matching, explicit library entry points, and check for redundant
host transfers in the mock. These are useful foundations for the fixes below.

## Release blockers

### 1. A valid device address can be mistaken for host memory

**Reproduced with the mock.** See `include/kem/usm_core.hpp` (inline registry),
`include/kem_gaudi/device.hpp` (protected address reservations and card registry)
and `include/kem_gaudi/stream.hpp` lines 35–57 and 201–232 (resolution and copy).
The same inline function can have independent local statics in different
dynamic libraries when symbol visibility prevents coalescing.

1. Build `tests/gaudi/mock.cpp` as one shared library. Use the runner's
   simulated module IDs and link both consumers to this same mock.
2. With the Gaudi target, build a second shared library using
   `-fPIC -shared -fvisibility=hidden`. Export two default-visible C functions
   that allocate four floats with device USM and free the returned pointer.
3. In a separate executable, call the allocator, create a queue for the
   same module and inspect the pointer without dereferencing it.

```cpp
auto s = q.paras_gaudi_stream();
auto addr = paras_gaudi::detail::resolve(*s->owner, p, sizeof(float));
// Expected addr.device == true. Observed device == false and pinned == false.
```

4. Release the pointer through the allocating library. The probe stopped
   before attempting DMA or host access. A host memcpy on this protected
   reservation could fault. Real SDK acquisition might fail even earlier
   if the libraries independently attempt to acquire the same module.

The existing teardown executable calls into a library whose translation
units share state. It tests late free within that library. It does not pass
live USM between two independently built consumers.

**Proposed fix.** Export one versioned runtime owner for the allocation
registry, card leases and native handle translation. Keep small template
wrappers in headers. Ensure all modules load the same runtime instance.
Until then keep allocation, use, native translation and free within one
owning library. Pass explicit native handles with an agreed lifetime across
a boundary. Test default and hidden visibility, executable-to-library and
library-to-library calls, duplicate acquisition, teardown and foreign frees.

### 2. The target SDK and real execution have no acceptance evidence

**Validation gap.** The mock implements the expected GUIDs and runs memory
operations immediately. It cannot independently establish API compatibility,
kernel availability, correct asynchronous ordering or real MME layout.
The target is hcn04 with SynapseAI 1.22.1-97ec1a4. Run the
[hardware suite](GAUDI.md#verification) on each accessible module, record
the driver and loaded libraries, then test multiple queues and modules.
Use nonuniform rectangular matrices, distinct batches, transposed weights,
vector and matrix bias, and mixed-precision inputs. Constant weights in
the current smoke test can conceal a layout error. Verify against independent
CPU results. Publish the supported operation, rank and dtype combinations
with tolerances and explicit rejection behavior for unsupported combinations.

## High-priority correctness and reliability work

| Area and evidence | Change and acceptance condition |
|---|---|
| Empty contraction, reproduced. `src/driver/ParaSGaudi.cpp` matrix matcher and `graph.hpp` around 335 | A matched 1×1 output loop with unsigned K = 0 initializes the accumulator to zero and executes no iterations. The lowered operation threw “Invalid Gaudi GEMM shape or row stride”. Implement a stream-ordered zero fill for this loop without reading A or B. Define empty product and bias rules separately for addmm and linear. Test zero M, N and K independently. |
| Callback behavior, reproduced. `include/sycl/handler.hpp` 212–222 and `stream.hpp` 170–198 | A throwing host task escaped submit synchronously before an event was returned. The callback runs under the submission mutex after a stream sync. Concurrent callbacks that wait on each other's queues can deadlock through lock inversion. Preserve async error reporting and ordering without holding queue locks across arbitrary host code. Test exception delivery exactly once, delayed dependencies, reentrancy and two-queue contention with a timeout. Keep native enqueue distinct from CPU work. |
| Protected address bounds, reproduced defensively. `stream.hpp` 35–57 | A numeric address 20 bytes into a protected mapping for a 16-byte allocation classified as pageable host memory. This is an invalid operand, separate from the valid cross-library case. Track the reservation extent separately from the valid user interval and reject addresses in padding before host access. Test alignment padding, one-past, overflow and interior offsets without dereferencing invalid pointers. |
| Failure paths, by inspection. `usm_core.hpp` 174–190, `device.hpp` destructors, `stream.hpp` enqueue and teardown | Free extracts the record before synchronization succeeds. An exception can unwind the last owner and attempt release with completion unknown. Cleanup statuses are discarded. A failure after partial enqueue may leave work without a returned event. Define failure ownership, quarantine uncertain allocations and report the first error with module and operation context. Inject failure after each allocation, copy, launch, event record and sync. Verify no premature reuse, double release or lost error. |
| Numerical semantics, by inspection. `ParaSGaudi.cpp` 378–416, `graph.hpp` operation dispatch | Both a greater-than-zero ternary and max with zero map to ReLU. Their host behavior can differ for NaN and signed zero. GEMM and reductions can change floating-point evaluation order. Compare special values, infinities, subnormals, signed zeros and rounding at cast boundaries. Restrict lowering when required semantics cannot be preserved. Document permitted tolerances by operation. |
| CPU fallback, by inspection. `handler.hpp` 137–148 and `runtime.hpp` 180–206 | The global live-HBM check blocks unrelated host-only work and assumes every allocation is visible to this registry. It cannot inspect hidden captures. Retain conservative rejection for opaque closures. For known operators specify input, output, alias and copy-back rules and test explicit staging with independent live device allocations. |

## Simplicity, efficiency and maintainability

Work in this order after the correctness gates. Each item is independent
of ParaS IR.

1. **Reduce duplicated policy.** Move dependency handling for queue shortcuts
   into one helper and delegate to the existing handler. Replace positional
   operation aggregates and ordinal enum comparisons in `runtime.hpp` and
   `graph.hpp` with named constructors and explicit operation categories.
   Keep a small capability table for arity, types, layouts, parameters and
   SDK support. Check consistency against every public entry point.
2. **Remove unnecessary synchronization.** Measure device-wide sync on each
   free, growth of scratch slots, pageable bounce copies and synchronous
   host tasks. Reclaim memory after last use across all participating streams.
   Preserve a conservative path for untracked interop. Compare independent
   queue progress during allocation churn before enabling deferred release.
3. **Control cache churn.** `graph.hpp` clears all 128 recipes on the next
   miss after a stream sync. A cycle of 129 shapes can repeatedly recompile.
   Measure hit rate, compile time, retained bytes and tail latency at 1,
   128, 129 and 256 shapes. Evict individual completed entries under a
   budget. Share immutable recipes across queues only after proving SDK
   concurrency and lifetime guarantees. Keep mutable workspace per stream.
4. **Manage ownership explicitly.** Direct device extraction in
   `interop_handle.hpp` pins a module for process lifetime. The weak card
   registry in `device.hpp` needs stress testing for last-release versus
   reacquisition. Define device lease and shutdown rules with other Synapse
   clients. Track peak HBM, pinned bytes, protected mappings and card handles
   through repeated queue creation and extension unload.
5. **Improve diagnostics and test automation.** Explain the first unsupported
   construct at its source location and suggest the corresponding explicit
   API. Cover macros, nested captures, pointer offsets, aliases, non-contiguous
   indexing, generic functors and unsupported reductions. Run compiler and
   mock tests in CI with assertions enabled, add a delayed fake stream and
   failure injection, and gate releases on real hardware. Track CPU, CUDA
   and HIP regressions separately. Host timestamps cannot measure kernel time.

## Performance and release evidence to collect

Compare the same shapes and data against direct Synapse calls on the same
module. Include small latency-bound vectors, large bandwidth-bound chains,
reductions and rectangular GEMMs. Separate cold graph compilation from
warm execution. Measure both device-resident and end-to-end paths. Record
warm-up count, repetitions, median and p95 latency, throughput, host/device
bytes, graph compilations, synchronizations and peak memory. Synchronize at
measurement boundaries and use device traces for overlap. Repeat under
multiple queues, recording SDK, compiler flags, module IDs and thermal state.

Require correct outputs, no unexplained host transfers or recompilations in
a warmed fixed-shape device chain, bounded memory over repeated runs and no
lost errors. Agree on performance budgets with the ParaS team after recording
a baseline. Keep [upstream issues and prior verification](GAUDI_TEAM_NOTES.md)
separate from Gaudi release blockers. See [the migration plan](GAUDI_POST_IR.md)
for work that can follow introduction of ParaS IR.
