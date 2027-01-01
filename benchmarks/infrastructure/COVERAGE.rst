Benchmark coverage plan
=======================

This catalog is grounded in Transformer Engine commit
``97fc814cb408d904bc23ec20d052b169aad9b026``. It separates a complete inventory
of source families from the representative workloads implemented initially.
``coverage.json`` is the machine-readable inventory; the live registry is the
authority for runnable case names. A mapped source file does not imply that
all its operations, specializations, or backends have benchmark cases.

The initial registry contains 65 micro cases and 23 macro cases. Capability
checks determine which low-precision cases can run on the selected GPU.
Numerical checks and successful repeated CUDA-graph replay are required before
accepting a GPU timing. An unavailable capability is different from a failure
to construct, validate, capture, or replay an otherwise supported workload.

Coverage units and deduplication
-------------------------------

A micro case measures a low-level callable. Some callables intentionally
include several device kernels, such as current-scaling quantization or a
library GEMM; their metadata must state that scope. A macro case measures a
module or ``ops.Sequential`` composition and its frontend work. Their shared
device-code coverage is intentional.

Canonicalize equivalent public/C API aliases. Keep separate variants when
the fusion, grouping, layout, precision, backend, or device algorithm differs.
For example, masked and unmasked scaled softmax share a backward kernel, while
causal softmax has a distinct dispatch. Count quantization separately from
prequantized GEMM, and measure their composition separately when needed.

The source inventory explicitly lists 284 ``.cu``, ``.cuh``, ``.cpp``, ``.cc``,
``.h``, ``.hpp`` and ``.py`` files under ``transformer_engine/common``. New or
removed paths require catalog reconciliation. Existing-file changes can add a kernel or dispatch variant
without adding a path, so source review and a deliberate variant update remain
necessary. Device implementations and dispatch are classified separately from
initialization and support files, which do not require standalone steady-state
kernel cases. Shared device templates, such as ``util/vectorized_pointwise.h``,
belong to a canonical operation family and are also dependencies of other
affected cases rather than duplicate standalone benchmarks.

Micro families
--------------

The following describes the exhaustive family plan. “Representative” identifies
the initial implementation; every item under “Extend” is still pending.

Activation and normalization
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* **Activation: representative.** GELU/GEGLU, quick GELU/QGEGLU, ReLU/ReGLU,
  squared ReLU/SReGLU, SiLU/SwiGLU and GLU forward/backward in BF16.
  Extend to FP16/FP32 and quantized outputs, grouped/scaled/clamped/SiTUGLU,
  scale gradients, interleaved gates, and CUDA/CuTeDSL backend variants.
  Sources: ``common/activation`` and ``common/CuTeDSL/activations.py``.
  References: ``tests/cpp/operator/test_act.cu`` and
  ``tests/pytorch/test_fusible_ops.py``.
* **Normalization: representative.** LayerNorm/RMSNorm forward/backward.
  Extend to RMSNorm backward+add, zero-centered gamma, quantized outputs,
  CUDA/NVRTC/cuDNN dispatch, MXFP8 special kernels and boundary widths.
  Sources: ``common/normalization``. References:
  ``tests/cpp/operator/test_normalization*.cu`` and MXFP8 RMSNorm tests.
* **Softmax: representative.** Scaled and upper-triangular causal softmax
  forward/backward. Extend to explicit-mask/aligned-causal forward, FP16,
  supported sequence-length boundaries and dispatch changes.
  Sources: ``common/fused_softmax``. References: common softmax operator tests.
* **Dropout: representative.** Packed-mask forward/backward in BF16.
  Extend to FP16/FP8 inputs and the bias+dropout+residual JIT fusion.
  Sources: ``common/dropout`` and ``pytorch/jit.py``.
* **JIT pointwise: pending.** Bias+GELU/derivative, L2 normalization and fused
  residual paths need separate micro cases. They are exercised by some macro
  compositions but are not counted as implemented micro benchmarks.

Quantization and data layout
~~~~~~~~~~~~~~~~~~~~~~~~~~~

* **Quantization: representative.** Quantize/dequantize for delayed/current
  FP8, FP8 block scaling, MXFP8 and NVFP4. Initial quantize cases use an
  already allocated output; dequantization uses the binding's allocation.
  MXFP8 partial-outer cases add allocating/preallocated quantize and dequantize
  with default unswizzled scales: CPU ``[32, 32]`` and GPU ``[96, 7168]``.
  Exact signed inputs support independent decoding of both scale orientations.
  Extend to row/column/both, compact/swizzled layouts, 1D/2D blocks,
  CUDA/CuTeDSL specialization, noop and allocating variants, plus NVFP4
  stochastic rounding/RHT/post-RHT-amax/4over6/UE5M3 variants.
  Sources: ``common/cast``, ``common/CuTeDSL/cast/mxfp8``, and blockwise
  ``common/transpose/quantize_transpose*``. References: exact quantization
  tests under ``tests/pytorch`` and ``tests/cpp/operator/test_cast*``.
* **Grouped quantization: pending.** Group/split/multi-tensor quantize and
  dequantize, requantize, grouped bias gradient and activation fusions.
  Cover device/list metadata, equal/uneven/empty experts, all supported
  recipes, compact/swizzled scales and graph-safe variants.
* **Quantization fusion: pending.** Bias-gradient+quantize,
  derivative+bias-gradient+quantize, cast-transpose and their combinations.
  Extend across activation, precision and grouped/single/multi-tensor paths.
* **Statistics: representative amax only.** Extend to grouped amax, delayed
  history updates, scale/inverse generation, partial-amax/partial-cast local
  kernels, NVFP4 block/global/fused scales and scale expansion. Include the
  Triton global-scale pair. Sources: ``common/recipe`` and
  ``common/triton/nvfp4_global_scale.py``. References: recipe/partial-cast tests.
* **Transpose: representative.** FP8 byte transpose and swap-first-dims.
  Extend to other dtypes, cast-transpose, multi-cast-transpose, FP4 packed
  data/scale transpose, static/NVRTC and boundary shapes.
* **Swizzle: representative weight preparation.** Single/multi/grouped MXFP8 and NVFP4
  swizzle and discrete grouped-MLP pointer packing, both orientations, with
  padded and compact scales. GA4 cases include one refresh and three reuses
  where the target TE exposes caching; older targets perform four preparations.
  Reuse dispatches with device no-op flags, including graph replay, rather than
  skipping Python calls. Independent reshape/permute references check scales
  after repeated replay. Linear GA4 macro cases also cover ordinary and primary
  NVFP4 weights, with deterministic quantization and exactly representable operands.
  Remaining: unswizzle,
  block-scaling conversion, batched MXFP8 packing, and BHSD scale swizzle.
  Sources: ``common/swizzle`` and ``common/triton/mxfp8_bhsd_swizzle.py``.
* **Hadamard/RHT: pending.** Standalone, amax, cast, row-cast+column-RHT+cast,
  grouped and graph-safe grouped versions, including fused swizzle.
  Supported NVFP4 discrete grouped-MLP macro cases exercise RHT-enabled fused
  forward/backward compositions; standalone micro coverage remains pending.
  Sources: ``common/hadamard_transform``. Use the NVFP4 exact/fusion tests.

GEMM and attention
~~~~~~~~~~~~~~~~~~

* **GEMM: representative.** Single prequantized TN/NN/NT GEMM, corresponding
  to forward, input-gradient and weight-gradient layouts, in BF16, delayed
  FP8 and MXFP8. Validate against FP32 matmul of the actual quantized operands.
  Grouped cuBLASLt TN/NN/NT cases cover BF16/MXFP8 with discrete or packed
  weights and weight-gradient destinations. Signed powers of two permit
  independent FP32 references with BF16 tolerances. CPU shapes retain two
  nonempty experts, using one BF16 row or 128 MXFP8 rows per expert.
  Extend to current/block FP8 and NVFP4, grouped multistream/CUTLASS/cuDNN,
  uneven/empty experts, strided-batched layouts, alpha/beta, accumulation, epilogues and
  quantize+GEMM. Sources: ``common/gemm`` and
  ``pytorch/cpp_extensions/gemm.py``. References: exact GEMM, strided-batched
  and grouped GEMM tests.
* **Attention kernels: pending; DPA macro implemented.** Fused-attention
  forward/backward with actual backend identity. Cover BF16/FP16/FP8, packed
  variable-length QKV layouts, causal/padding/sliding masks, score
  modifications, biases/dropout, GQA/MQA and head sizes. Main now uses the
  Python cuDNN binding under ``common/cudnn``; the former
  ``transformer_engine_torch.fused_attn_fwd/bwd`` entrypoints are not available
  at this base. References: ``tests/pytorch/attention``.
* **Attention support: pending.** FA QKV preparation, BHSD transpose,
  last-dimension padding, KV-cache copy, THD/BSHD conversion, RNG and
  cumulative-to-actual sequence lengths. Include local context-parallel
  split/LSE/output/gradient correction, ordering and copy kernels.
* **RoPE: representative.** Fused forward/backward in SBHD layout. Extend to
  BSHD/THD, start positions/interleaving/partial rotation, fused QKV, MLA
  KV+RoPE+MXFP8 and DSA/MLA Q/KV Triton variants. References: fused RoPE,
  fused MLA and DSV4 attention tests.

MoE, loss, optimizer and utilities
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* **Router: representative.** Pre-softmax top-k scores/routing forward and
  backward. Extend to sigmoid/sqrtsoftplus/group-limited scores,
  bytemap/bitmap/dense indices, QB histograms, scores-for-aux/aux-loss and
  fused top-k+aux scores, deterministic and graph-safe variants.
* **Permutation: representative.** Mask-map permutation/unpermutation with
  precomputed metadata. Extend to metadata creation, CUDA/CUB index-map,
  probabilities/dprob, padding/dropped tokens, chunk-sort and grouped
  dbias/dscales. Sources: ``common/permutation`` and ``common/triton``.
* **Cross-entropy: pending.** Local forward/backward, tensor-parallel pre/post
  kernels, argmax, label smoothing, ignore-index and overwrite-input.
* **mHC: pending.** Projection forward/dx/dphi, scale, Sinkhorn,
  aggregate, expand-combine forward/backward; recompute/split-K/TMA variants.
  References: ``tests/pytorch/test_mhc.py``.
* **Optimizer: pending.** Adam/AdamW/SGD, remainder/FP8/capturable/master
  variants, and local Newton-Schulz. Public optimizer steps are distinct
  macro workloads and need independent optimizer-state references.
* **Multi-tensor: representative.** Scale and L2 norm. Extend to unscale+L2,
  tensor-valued scale, scale/inverse/E8M0 generation, tensor counts, chunks,
  dtypes and noop flags. References: ``tests/pytorch/test_multi_tensor.py``.
* **Padding: representative.** Multi-row pad/unpad. Extend to scale padding,
  alternate dtypes and zero-length expert segments.
* **Metadata: representative split-offset scan.** Extend to 2D/multi scan,
  aligned splits, pointer packing/copy and memset. Standalone segmented top-k
  is a separately planned family.

Paired PyTorch frontend cases
-----------------------------

The ``--frontend python`` and ``--frontend cpp`` selections cover the same public
BF16 calls in inference and forward plus backward. Each ``micro.op_*`` case
measures one invocation of GELU, SwiGLU, Linear, BatchedLinear, LayerNorm or
RMSNorm, including all component kernels. The macro cases cover Linear,
GroupedLinear with preallocated CPU splits, LayerNorm, RMSNorm, LayerNormLinear,
LayerNormMLP, Fp8Padding, Fp8Unpadding, causal DotProductAttention,
MultiheadAttention and TransformerLayer. Sequential cases cover Linear alone,
Linear-GELU-Linear with or without LayerNorm and a grouped SwiGLU MLP.
Single-op dispatch and a one-layer Sequential exercise distinct frontend paths.

Default input shapes are ``[1, 32]`` for CPU and ``[1024, 1024]`` for GPU, per group
for four-group GroupedLinear and two-group BatchedLinear. BatchedLinear covers
batch dimensions 0 and -2. The latter uses two rows per group on CPU to keep a
nontrivial stride. MLP intermediate width is four times the hidden size.
SwiGLU applies SiLU to the first half and multiplies by the second half.
Padding and unpadding use 16-row alignment with unpadded splits ``[1, 2]``
on CPU and ``[255, 257, 511, 513]`` on GPU, with exact row and gradient checks.

The split Linear autocast cases use FP32 inputs and three named FP32 weight
and bias pairs. Query, key and value widths are ``[32, 16, 16]`` for CPU
and ``[1024, 512, 512]`` for GPU. Each forward includes entering and exiting
CUDA BF16 autocast. The reference concatenates the parameters in query, key,
value order, explicitly casts operands to BF16 and applies PyTorch Linear.
The training case runs backward outside autocast and checks the FP32 input
gradient and all six FP32 parameter gradients.

Causal attention uses separate SBHD tensors with shapes ``[2, 1, 1, 64]`` for
CPU and ``[512, 1, 8, 64]`` for GPU, with dropout disabled. MultiheadAttention
and the pre-LayerNorm encoder take the corresponding hidden states with the
last two dimensions merged. Both use fused, head-interleaved QKV parameters.
The encoder has a GELU MLP, two residual additions and zero hidden dropout.
The independent PyTorch reference computes causal scores and probabilities
in FP32 with BF16 stage boundaries. The C++ path uses ATen scaled dot product
attention, so GPU kernels can differ.

All cases check the output and every applicable input and parameter gradient
against PyTorch operations after eager execution. Graph-safe cases repeat the
checks after graph replay. Quantization, distributed execution and Python
fallback are outside this set.

The grouped Sequential passes a preallocated CPU split tensor to both
GroupedLinear ops, with SwiGLU between them. The first projection produces
two vectors of four times the hidden size per token. The Python ops copy
splits to CUDA on each call, which may synchronize the host. Both frontends
measure this case only in eager mode. The GroupedLinear module with host
splits remains available for graph capture.

Macro coverage
--------------

The initial macro cases compare native PyTorch references for outputs and all
input/parameter gradients. They cover forward inference and forward+backward
for Linear, GroupedLinear with host and graph-safe device splits, LayerNorm,
RMSNorm, LayerNormLinear, LayerNormMLP, DotProductAttention, MultiheadAttention
and TransformerLayer. Sequential cases include Linear, LayerNorm-Linear-GELU-Linear
and grouped MLPs with GELU or SwiGLU.
The 12-Identity Sequential control measures CPU frontend work only.

Primary MXFP8 Linear and Sequential BasicLinear partial-outer cases cover
forward/backward across a four-microbatch interval, with M/K/N ``32/32/32``
for CPU and ``96/7168/4160`` for GPU. These dimensions exercise default
scale allocation and GEMM preparation when activation and weight rows are
not multiples of 128. All outputs and accumulated gradients have independent
FP32 references at BF16 tolerances. FSDP communication remains separate.

GroupedLinear additionally covers packed BF16 module/Sequential parameters and
discrete/packed MXFP8 module parameters, including primary quantized parameters
in forward/backward. Primary NVFP4 Linear also covers forward/backward with
2D weight quantization and deterministic scales. Discrete and packed primary NVFP4
GroupedLinear cases cover 1D and 2D weight scales, with deterministic RHT activation
and gradient quantization. Their weight-gradient reference uses the independent
PyTorch NVFP4 reference quantizer, alongside cached-versus-uncached checks for all
outputs and gradients at BF16 tolerance. The grouped NVFP4 swizzle microcase
exercises the tensor-layer cache helper and device no-op reuse when available.
MXFP8 module cases measure a complete
four-microbatch interval with one workspace refresh and three reuses; checks
verify outputs, accumulated gradients and persistent workspace storage across
intervals and graph replay. Existing Sequential cases cover ordinary and primary
MXFP8 parameters. Discrete and packed Sequential GroupedLinear GA4 cases also
cover ordinary and primary row-scaled NVFP4 weights, for forward and
forward/backward. These cases use row-scaled activations and weights with RHT,
stochastic rounding and 2D quantization disabled. Signed powers-of-two operands
retain the independent FP32 reference and BF16 tolerances. Older TE versions
without row-scaled weight recipes report an unsupported capability; versions
without Sequential caching run an equivalent uncached interval. Source mappings
include native grouped casting, Hadamard and no-op utility dependencies; this
does not claim timed RHT coverage for the row-scaled cases. Cache mutation/refresh
semantics remain anchored in ``tests/pytorch/test_grouped_linear.py`` and
``tests/pytorch/test_grouped_mlp.py``.

NVFP4 fused grouped-MLP GA4 cases cover discrete ordinary and primary weights,
in forward and forward/backward, with RHT enabled and stochastic rounding/2D
quantization disabled. Packed NVFP4 fused grouped MLP remains unsupported and
is not substituted with an unfused path. The independent FP32 SiLU/autograd
reference uses a relative-L2 cap of 0.25 for E2M1/RHT/nonlinear intermediate
error, consistent with the existing grouped-MLP NVFP4 test relative tolerance.
A separately constructed uncached fused interval also checks outputs and every
accumulated gradient at BF16 tolerance (rtol 0.016, atol 1e-5), outside timing.
Existing MXFP8 and exact-linear tolerances remain unchanged. Both reference
paths require actual ``GroupedMLP_CuTeGEMMGLU`` fusion.

Primary MXFP8 Module table cases add Linear ``8192 -> 8192`` and eight-expert
GroupedLinear ``7168 -> 4096``, with 1024 and 8192 total tokens. The grouped
cases distinguish legacy split quantization, grouped-tensor per-expert weights,
and packed grouped parameters. Legacy splits are precomputed Python lists,
not GPU tensors copied to the host during capture. Explicit shape suffixes
select this GPU grid; CPU profiles retain the smaller legal dispatch shapes.
Use ``--profile gpu --target both`` to measure graph device time and eager
submission/completion for the same representative shapes, and the default
CPU profiles separately for host-overhead comparisons.

Module intervals use ordinary autograd weight-gradient accumulation, not
``fuse_wgrad_accumulation``. Eager calls use the host first-microbatch schedule;
graph capture uses a persistent device skip tensor with the schedule
``[0, 1, 1, 1]``. Its per-microbatch fill operations are included in graph
timing. Every graph invocation includes gradient zeroing and all four
microbatches, rather than measuring only cache reuse. The current dense and
grouped workspace helpers are detected independently, while older TE versions
keep their existing uncached swizzle compositions. Cache availability belongs
to implementation metadata, not to the comparable numerical workload.

Extend macro coverage with low-precision recipes, training-forward and
isolated-backward semantics, BatchedLinear, MultiheadAttention,
TransformerLayer, GDN/GDN2/GDP/KDA and fused MLA. Add norm-linear,
linear-bias-activation/add, linear-scale-add, backward activation+bias and
add+RMSNorm fusions, grouped GLU/scaled/router-probability paths, quantize
placement, dropout and L2 normalization. Include local
router-permute-grouped-MLP-unpermute, cross-entropy, mHC and optimizer steps.
Record actual fuser plans instead of assuming fusion from the input op list.

Single-node multi-GPU tier
-------------------------

NCCL EP prepare/dispatch/combine and backward, userbuffer AG/RS/GEMM overlap,
NVSHMEM, TP/SP/CP collectives and distributed Newton-Schulz require explicit
rank-count, topology and build-capability gates. They are planned, not run by
the initial single-GPU runner. A world-size-one communication noop does not
cover these paths. Local CP correction and TP cross-entropy pre/post kernels
can be benchmarked independently on one GPU.

Minimum-work CPU shapes
-----------------------

CPU submission cases retain real nonempty device dispatch with tiny inputs;
an empty-input fast path does not measure the same work. Initial BF16 norm
uses one row and 32 columns. Activation uses one row and 32 outputs; dropout
uses its 16-element kernel minimum. GEMM uses one row for BF16 and the legal
recipe-aligned dimensions for quantized operands. The initial low-precision
floors are 16 for per-tensor FP8, 32 for MXFP8, 128 for block FP8 and 32 for
NVFP4 quantization. These are per-case choices, not universal API minima.

Scaled softmax uses ``[1,1,8,32]``: 128 threads, four warps and two rows per
warp require eight query rows. Causal softmax uses ``[128,2,2]``: the smallest
nontrivial sequence is two; its two-lane warps require 128 attention batches.
Record these dispatch constraints with the result. Specialized grouped
scaled SwiGLU needs 128 rows per active expert and hidden width multiple 128.

Keep input creation, independent references, module construction, JIT,
autotuning and graph capture outside steady-state timing. Preallocate output
gradients and preserve repeatable state during graph replay. Quantizer
statistics, optimizer state and gradient reset policies are part of the case
contract. Host submission timing must use short drained blocks and separately
check queue backpressure. Profile representative CPU paths separately from
the headline timing. A graph replay's host cost is not the original module's
CPU overhead.

Extending and selecting the suite
--------------------------------

For a new kernel or dispatch, update the owning family, explicit source
inventory, specialization plan and runnable case. For a module change,
select both its macro workload and the relevant micro family. Add a case when
the new path is absent; do not treat a related representative as proof of
coverage. Run the relevant authoritative numerical test before accepting
performance claims. Preserve capability skips and failures distinctly.

Existing reusable inputs include the grouped current-scaling and scaled
SwiGLU graph timers, prequantized grouped-GEMM builders, GEMM model shapes,
attention benchmarks and graph-safe grouped-MLP builders under
``benchmarks``. Their existing eager/event/``torch.utils.benchmark`` timings
must retain their original metric meaning; they cannot be relabeled as CPU
submission or graph-device measurements.
