TE single-node benchmark infrastructure
=======================================

This experimental suite separates two levels (micro and macro) and two timing
targets (GPU device execution and CPU eager submission). ``COVERAGE.rst`` and
``coverage.json`` contain the source-grounded coverage plan, including variants
that still need adapters. A passing run covers its selected cases, not every
kernel in Transformer Engine. Single-node multi-GPU communication and JAX host
integration are separate planned extensions; world-size-one noops do not cover
communication.

Run inside the selected PyTorch container after building the target TE checkout.
The runner verifies that TE Python, its core library, and its PyTorch extension
all resolve to ``--te-root`` (default: ``TE_PATH`` or this repository).

::

    python benchmarks/infrastructure/run.py --list
    python benchmarks/infrastructure/run.py --check-coverage
    python benchmarks/infrastructure/run.py --coverage
    python benchmarks/infrastructure/run.py --case 'micro.gemm.*' \
        --target both --output /tmp/gemm.json --label candidate
    python benchmarks/infrastructure/run.py --level macro --target cpu \
        --output /tmp/module-host.json
    python benchmarks/infrastructure/run.py \
        --changed transformer_engine/common/gemm/cublaslt_gemm.cu \
        --target both --output /tmp/affected.json

Use ``--image`` and ``--image-digest`` (or ``TE_BENCHMARK_IMAGE`` and
``TE_BENCHMARK_IMAGE_DIGEST``) to record the actual running container. For a
custom cuDNN installation, ``--dependency-manifest`` accepts a reviewed JSON
object recording requested/resolved Frontend and runtime commits, source paths,
artifact identifiers and installation procedure. It is provenance data, never
an executable installer. The runner also records loaded cuDNN mappings, package
version, runtime version, driver, GPU UUID, CPU affinity, TE revision/dirty diff,
untracked source hashes, loaded binary hashes, and benchmark source hash.
Loaded cuDNN paths and version strings do not independently prove a custom
runtime commit; record verified artifact identifiers in the dependency manifest.

Measurement contracts
---------------------

Timing targets and workload shapes
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

By default, ``--target cpu`` uses minimal legal workloads to expose host
overhead, while ``--target gpu`` uses representative workloads. Override
the shape selection with ``--profile cpu|gpu`` without changing the timer.
For example, ``--target both --profile gpu`` measures eager submission and
synchronized completion alongside CUDA-graph device time at identical
representative shapes. These eager completion measurements are end-to-end
latencies, not isolated CPU overhead. Use the default CPU profile separately
for minimal-workload host-overhead comparisons. The chosen profile is recorded
in the artifact settings and workload metadata.

Compare the Python and C++ PyTorch frontends
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Build the feature once and run both APIs on that build. Set ``TE_PATH`` to the
feature checkout and provide the same image identity for both commands. From
the benchmark checkout, run

.. code-block:: bash

    NVTE_PYTORCH_CPP=0 python benchmarks/infrastructure/run.py --frontend python --te-root "$TE_PATH" \
        --target both --label python --output /tmp/python.json
    NVTE_PYTORCH_CPP=1 python benchmarks/infrastructure/run.py --frontend cpp --te-root "$TE_PATH" \
        --target both --label cpp --output /tmp/cpp.json
    python benchmarks/infrastructure/compare.py /tmp/python.json /tmp/cpp.json

Set the switch before importing TE in each process. Leaving
``NVTE_PYTORCH_CPP`` unset also selects Python. The runner rejects Python
measurements when C++ aliases are active. With ``--frontend cpp``, the runner
uses the public ``te`` API when both ``te.Linear`` and ``te.ops.Sequential``
alias their C++ counterparts. With aliases disabled, it uses ``te.cpp``
directly. The result records the selected API and checks each measured class.

The comparator reports the switch as informational when it is the only
environment variable changed and both runs used the public API with matching
frontend labels. All other environment checks still apply.

Either frontend flag restricts selection to matching BF16 cases. Add the same
``--case`` pattern to both runs to narrow the comparison, for example
``--case 'micro.op_gelu.*'`` or ``--case 'macro.sequential_mlp.*'``. Use
``--frontend cpp --list`` to see the full paired set without importing TE.
With aliases disabled, omitting the flag selects the full Python registry.

The C++ run enters ``te.cpp.require_native()`` once around the entire measurement
so Python fallback fails the run. The Python run also works on older TE builds
without ``te.cpp``. The artifact records frontend, module class and observed
Python fusions in implementation details. Both runs use the same reference
checks, gradient reset, shapes and case IDs. Compare ``host_submit_us`` to assess
eager CPU overhead. Inspect ``completion_us`` and ``gpu_graph_us`` separately,
since changing the frontend may also change device kernels. In particular,
DotProductAttention, MultiheadAttention and the TransformerLayer encoder use
ATen scaled dot product attention in C++. Leave TE attention backend overrides
unset for these cases and use ``--trace`` on a single case and target to inspect
the selected device kernels.

The paired set includes 46 eager workloads and 44 CUDA graph workloads.
Use ``--case 'macro.module_linear_split_autocast.*'`` with both commands for a
split Linear projection with FP32 inputs and parameters. Each measured forward
enters CUDA BF16 autocast and exits before backward.

``macro.sequential_grouped_swiglu_host.*`` takes preallocated CPU split tensors.
The Python implementation copies them to CUDA during each grouped operation,
which may block the caller. Its timing includes those transfers. Both frontends
measure this pair only on the CPU target. Use ``--target cpu`` or ``--target both``
to include it. The standalone GroupedLinear module can also run under graph
capture with host splits.

MXFP8 partial outer dimensions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``micro.quantize_allocating_partial.fwd.mxfp8``,
``micro.quantize_preallocated_partial.fwd.mxfp8`` and
``micro.dequantize_partial.fwd.mxfp8`` exercise default unswizzled scale
allocation at ``[32, 32]`` for CPU and ``[96, 7168]`` for GPU. No scale
compaction is performed by these adapters. Exactly representable signed inputs
permit independent decoding of both rowwise and columnwise E4M3 data and E8M0
scales, as well as exact dequantization checks. The allocating case includes
binding allocation in eager host timing; CUDA graphs retain the captured
device workload and do not time repeated host allocation.

``macro.module_linear_partial.fwd_bwd.mxfp8_primary`` and
``macro.sequential_weight_cache_linear_partial.fwd_bwd.mxfp8_primary`` cover
primary MXFP8 weights in Linear and Sequential BasicLinear across GA4.
CPU dimensions are M/K/N ``32/32/32``; GPU dimensions are ``96/7168/4160``.
Independent references check outputs and all accumulated gradients. Actual
scale shapes are implementation metadata so a padded baseline and compact
candidate remain comparable. Pair these cases with
``micro.weight_swizzle_compact.fwd.mxfp8`` for explicit compact-input swizzle
coverage. Distributed FSDP communication is outside these single-GPU cases.

Weight preparation cases
^^^^^^^^^^^^^^^^^^^^^^^^

``macro.sequential_weight_cache_*`` measures a complete four-microbatch
accumulation interval, not a reuse-only graph. It covers BasicLinear,
discrete/packed GroupedLinear, and actual fused ScaledSwiGLU grouped MLP,
ordinary/primary MXFP8 parameters, and forward/forward-backward. CPU profiles
retain the same dispatch with minimal dimensions; GPU profiles use DSv3-style
FC1 ``[4096, 7168]`` and FC2 ``[7168, 2048]`` weights. Fusion is asserted.
Independent native PyTorch references check outputs and all relevant gradients.
Signed power-of-two inputs/weights remove operand quantization error; nonlinear
MLP intermediates retain explicitly bounded FP8 error.

``micro.weight_swizzle_*`` covers single, compact, multi, grouped, and discrete
pointer-packed row/column preparation. Original compact metadata is preserved
between invocations so baseline calls cannot accidentally become noops. Both
levels discover APIs lazily and use equivalent uncached GA4 workloads on older
TE revisions. Implementation details record whether caching is available. Measurements are
per full interval, not per microbatch; optimizer execution is excluded.

``macro.module_grouped_linear_{discrete,packed}.*.mxfp8`` uses the same full
accumulation interval for module workspace caching. Checks also verify persistent
workspace buffer addresses across intervals. Packed BF16 module and Sequential
cases measure one invocation. ``micro.grouped_gemm_{discrete,packed}`` isolates
the grouped cuBLASLt TN/NN/NT dispatch for BF16/MXFP8, with weight packing and
quantization outside timing. These cases map the shared grouped-linear Python
implementation as well as its module and op callers.

``macro.module_grouped_linear_{discrete,packed}.fwd_bwd.nvfp4_{1d,2d}_primary``
covers primary NVFP4 scale caches with both weight scaling modes. RHT remains
enabled for grouped activations and gradients; stochastic rounding is disabled.
The independent reference reuses the PyTorch NVFP4 reference quantizer for RHT
weight-gradient operands instead of treating them as exactly representable.
Outputs and every accumulated gradient also match an uncached Module interval
at BF16 tolerance. Packed primary weights are populated per member, so 2D
weights do not require unsupported grouped 2D quantization. Older TE targets
without primary scale caching retain the equivalent uncached GA4 workload and
do not need persistent workspace storage. ``micro.weight_swizzle_grouped.fwd.nvfp4``
uses the tensor-layer cache helper when available, including device no-op reuse.

``gpu_graph_us`` measures CUDA events captured *inside* one graph containing
``--graph-calls`` invocations. This excludes Python replay submission and
initialization, while retaining the device scheduling and memory traffic of
the captured workload. A second graph with twice the calls provides a graph
length sensitivity check. Each sample is a batch average, not an individual-call
latency percentile. Graph-incompatible cases are explicit skips; capture errors
stop the process and preserve the error record, with no eager fallback.

CPU profiles use the smallest validated nonempty workload for that path. The
metrics are ``host_submit_us`` (eager call loop), ``process_cpu_us`` (process CPU
time), ``completion_us`` (call loop plus GPU drain), and ``drain_us``. Synchronize
before each bounded batch, stop the submit clock, then drain. Allocator/driver
blocking may still occur *inside* a call: host submission is not pure Python
time. ``--host-calls`` defaults to eight; a second batch size and CUDA-graph
measurement of the same tiny shape expose possible GPU contamination. Inspect
diagnostic warnings and reduce work/batch size before interpreting a CPU
regression. Identity controls have no device workload and are labeled separately.
``process_cpu_us`` includes all process threads. ``drain_us`` includes timer and
synchronization overhead, so it is not an isolated device-execution metric.

All preparations and independent numerical references are outside timing.
Warmup covers lazy initialization. Output and relevant gradient checks run before
timing and after repeated graph replay. Training macro cases include clearing
preallocated gradients inside each invocation, so the reset runs on every replay.
Backward uses a preallocated output gradient, with no extra loss reduction.
Quantization microcases document format error bounds; GEMM references use the
actual dequantized operands. Cases state allocation/reset costs in metadata.

Use the same machine, image, target workload, benchmark files, seed, settings and
dependency versions for baseline/candidate measurements. Only the intended
comparison variable should change. To run this suite against another TE ref,
stage the same benchmark files separately and pass ``--te-root``; switching the
tested TE checkout to this infrastructure branch would invalidate the comparison.

::

    python benchmarks/infrastructure/compare.py base.json candidate.json
    python benchmarks/infrastructure/compare.py base.json candidate.json \
        --allow-environment-change cudnn_frontend

The comparator reports absolute and relative differences and retains raw samples.
It rejects incompatible methods, hardware, shapes, settings, benchmark versions,
duplicate records, corrupt samples, and missing/skipped/error results. Explicit
software override fields are recorded; they cannot waive hardware or method
checks. Runs must be complete, with matching requested-result manifests and known
image and GPU identities. The runner permits exploratory collection without an
image identity, but such artifacts are not eligible for comparison.
Implementation details (such as API availability and an adapter's cache policy)
are reported separately from strict workload metadata. They may differ between
TE revisions; shapes, recipes, mathematical work, and correctness contracts must
remain in workload metadata and must match.
A zero baseline has no defined percentage change. There is no universal
regression threshold: microsecond kernels require thresholds appropriate to their
noise and absolute duration. Use repeated A/B ordering for performance conclusions.

For attribution, ``--trace /tmp/case.json`` with one selected case and one target
exports a separate PyTorch CPU/CUDA trace and observed kernel names after the
uninstrumented timings. This is diagnostic overhead, excluded from the samples.
Use the cluster's perf/FlameGraph workflow for native CPU stack attribution when
needed. Setup/JIT latency is excluded from this steady-state suite.

Extending coverage
------------------

Add a ``CaseSpec`` and preparation function to ``micro_cases.py`` or
``macro_cases.py``. Supply sources, correctness anchors, independent checks,
small legal CPU and representative GPU inputs, static buffers, state/reset
semantics, and explicit capability gates. ``UnsupportedCase`` is for demonstrated
capability limits, not numerical failures or arbitrary exceptions. Test forward
and backward and verify repeated capture replay where supported. Keep each micro
family canonical across public aliases; separate materially different fused,
layout, recipe or backend paths. Macro overlap is intentional.

Update the explicit file inventory and variant plan in ``coverage.json``.
``--check-coverage`` detects new/unmapped and removed files under the common
kernel source tree. It cannot detect a newly added dispatch in an existing file;
that requires reviewing the changed call path and extending the case matrix.
``--changed`` combines inventory family mappings with direct/transitive case
sources. An empty selection fails rather than claiming coverage.
Source selection identifies related workloads, not every dispatch in a mapped
family: a grouped-activation change can select ordinary activation cases without
exercising the grouped kernel. Review ``planned_variants`` and the changed call
path, adding a focused case when the selected workloads do not reach it.

::

    python -m pytest -q benchmarks/infrastructure/test_*.py

These tests verify timer boundaries, comparison validity and registry/inventory
behavior without a GPU. Real GPU runs remain required for adapters, capture and
numerical validation. Results are written atomically after every case. Save them
and new source files before leaving ephemeral dlcluster containers; the workspace
snapshot helper does not include untracked scripts.

Design provenance
-----------------

PR #3408, head ``b8ca84d70202ac57a223cfe0fab27f79cb1a60a2``, informed the
case lifecycle, raw result artifacts and compatibility-aware comparison. Its
eager wall-clock-plus-synchronization sampler is not used for either the GPU or
host metric here. Existing TE grouped quantization and scaled-SwiGLU graph
benchmarks, and the user's dlcluster ``benchmark_te`` module/empty-op scripts,
informed the workload split and timing design. Correctness remains separate from
headline timing and no unmerged PR infrastructure is a runtime dependency.
