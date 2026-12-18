# Adapting the Gaudi backend after ParaS IR

This is a proposal for a future compiler path. The [v0.5 audit](GAUDI_AUDIT.md)
and all its immediate recommendations apply without ParaS IR. The IR schema,
TPC toolchain interface and supported SDK versions must be established before
committing to a new ABI or a delivery date.

## What to retain and what to move

| Current component | Future responsibility |
|---|---|
| `ParaSGaudi.cpp` | Retain as a compatibility path during migration. Move proof of access patterns and operation semantics into typed analysis once IR provides them. |
| `kem_gaudi/runtime.hpp` | Preserve public typed operations for Torch-ParaS and CLAP. Route both direct calls and compiler-generated calls through the same checked execution interface. |
| `kem_gaudi/graph.hpp` | Keep standard TPC and MME recipes. Separate graph construction from executable caching so a group of operations can share one recipe. |
| `kem_gaudi/device.hpp`, `stream.hpp` and USM hooks | Keep device selection, address translation, lifetimes, dependencies and error handling in the runtime. Keep shared registry ownership and migrate C++ layout dependencies to versioned opaque handles before expanding the ABI. |
| `tests/gaudi` | Reuse numeric and ordering checks across the legacy matcher, IR lowering and explicit APIs. Keep an independent CPU reference and hardware traces. |

### Migration checks from the second audit

Use the templated add, mixed float and double specializations, reversed GEMM
and signed-zero tests as migration examples. Typed IR should allow per-instance
decisions where one shared source edit currently forces all specializations
to agree. Verify cross-translation-unit consistency before retiring that guard.
Represent strides and byte offsets explicitly for view operations. Require
bounds, alias and copy-back checks when the runtime cannot prove contiguity.
Retain the gated worker and event tests for both lowering paths.

## Suggested milestones

### 1. Establish a semantic contract

Start with scaled addition. Preserve operand and accumulation types, scalar
conversion and precision, shape, strides, offsets, address space, read/write
effects, alias constraints, source span and floating-point policy. Keep
queue dependencies and observable host operations explicit. Validate ranks,
bounds, layout, target capabilities and conversions before choosing a kernel.
Generate runtime guards for facts known only at submission. On guard failure,
select a proven alternative or produce a source-located diagnostic.

**Exit test.** Compare the same valid and adversarial programs through both
compiler paths. Include nonunit alpha, non-contiguous views, aliases, a zero
extent, signed zero and unsupported index-dependent scaling. Confirm that a
failed proof cannot silently change the operation.

### 2. Lower recognized operations to existing Synapse recipes

Canonicalize contiguous maps, casts, reductions and contractions. Preserve
identities, initial values, axes, accumulation precision, transpose flags and
empty-product behavior. Prefer standard kernels when they satisfy the
contract. Use runtime bindings for addresses. Include target, SDK, layout,
dtype, constants and numerical policy in executable identity. Include only
shape specialization that affects the compiled program.

**Exit test.** Execute add, reduction, rectangular GEMM, batched GEMM and
linear on hardware. Compare selected paths, outputs, errors, cache reuse
and transfers with the direct API. Keep the old path selectable for rollback.

### 3. Optimize across operations where legal

Start with a scaled add followed by ReLU. Fuse only if intermediate storage
does not escape and no alias, event, host access, native interop, exceptional
behavior or numerical contract requires an observable boundary. Model
intermediate lifetimes, reuse workspace and retain externally visible output
bindings. Preserve an individual event wherever user code can observe it.
Set separate cold-compile and steady-state budgets before enabling fusion.

**Exit test.** Require equivalent outputs and event ordering for fused and
unfused programs. Check compile time, intermediate traffic, peak workspace,
latency and throughput. Include a host read or cross-queue dependency that
must prevent fusion.

### 4. Evaluate a restricted custom TPC path

Prototype a pure elementwise function that has no adequate standard kernel.
Verify the installed `tpc-clang` target, supported types, kernel ELF format,
registration or glue interface, index-space mapping and launch contract
against the selected SDK. Treat compiler output and runtime registration as
separate integration steps. Establish an artifact key covering compiler
version, device generation, SDK, ABI, source or normalized IR, specialization
and flags. Validate artifacts before reuse and isolate incompatible versions.

Defer barriers, local memory, atomics, divergent control flow and arbitrary
nd-range kernels until each has a defined execution model. Keep unsupported
operations explicit and preserve the host-accessibility rules for fallback.

**Exit test.** Exercise odd lengths, partial tiles, alignment, empty shapes,
invalid artifacts, cache invalidation and missing toolchain behavior. Compare
with CPU results and measure against a composition of standard operations.

### 5. Migrate framework users incrementally

Separate PyTorch dispatch, shape propagation and gradient contracts from
compiler optimization. Keep direct operations available to libraries that
already know their semantics. Validate one inference chain, then dynamic
shapes, training where supported, concurrent streams and repeated process
shutdown. Retire the source matcher only when the supported corpus has
equivalent diagnostics, correctness and measured performance under IR.

## Decisions for the ParaS team

- Which layer owns the stable operation schema and runtime ABI version?
- Which floating-point transformations are permitted by default and by opt-in?
- How are USM ownership, aliasing and event boundaries represented across
  translation units and native callbacks?
- Which SDK and compiler combinations are supported for standard recipes
  and independently for custom kernels?
- What hardware evidence and rollback procedure are required before a new
  lowering becomes the default?

Record decisions with reproductions and benchmark data alongside the
[engineering handoff](GAUDI_TEAM_NOTES.md). Runtime correctness, library
ownership and device validation remain necessary throughout migration.
