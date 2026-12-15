"""Low-level TE workloads with independent numerical checks and static inputs."""

from protocol import CaseSpec, PreparedCase, UnsupportedCase


_FAMILY_SOURCES = {
    "activation": (
        "transformer_engine/common/activation",
        "transformer_engine/common/util/math.h",
        "transformer_engine/common/util/vectorized_pointwise.h",
        "transformer_engine/common/cast/dispatch",
        "transformer_engine/common/CuTeDSL/activations.py",
        "transformer_engine/pytorch/csrc/extensions/activation.cpp",
    ),
    "normalization": (
        "transformer_engine/common/normalization",
        "transformer_engine/common/cudnn_utils.h",
        "transformer_engine/common/cudnn_utils.cpp",
        "transformer_engine/pytorch/csrc/extensions/normalization.cpp",
    ),
    "softmax": (
        "transformer_engine/common/fused_softmax",
        "transformer_engine/pytorch/csrc/extensions/softmax.cpp",
    ),
    "quantization": (
        "transformer_engine/common/cast",
        "transformer_engine/common/recipe",
        "transformer_engine/common/util/vectorized_pointwise.h",
        "transformer_engine/common/transpose",
        "transformer_engine/common/CuTeDSL/cast",
        "transformer_engine/pytorch/csrc/extensions/cast.cpp",
        "transformer_engine/pytorch/csrc/quantizer.cpp",
        "transformer_engine/pytorch/tensor",
    ),
    "gemm": (
        "transformer_engine/common/gemm",
        "transformer_engine/common/util/vectorized_pointwise.h",
        "transformer_engine/pytorch/csrc/extensions/gemm.cpp",
    ),
    "recipe_stats": (
        "transformer_engine/common/recipe",
        "transformer_engine/common/util/vectorized_pointwise.h",
        "transformer_engine/pytorch/csrc/extensions/recipe.cpp",
    ),
    "transpose": (
        "transformer_engine/common/transpose",
        "transformer_engine/pytorch/csrc/extensions/transpose.cpp",
    ),
    "dropout": (
        "transformer_engine/common/dropout",
        "transformer_engine/pytorch/csrc/extensions/dropout.cpp",
    ),
    "padding": (
        "transformer_engine/common/util/padding.cu",
        "transformer_engine/pytorch/csrc/extensions/padding.cpp",
    ),
    "metadata": (
        "transformer_engine/common/util/splits_to_offsets.cu",
        "transformer_engine/pytorch/csrc/extensions/misc.cpp",
    ),
    "multi_tensor": (
        "transformer_engine/common/multi_tensor",
        "transformer_engine/pytorch/csrc/extensions/multi_tensor",
    ),
    "rope": (
        "transformer_engine/common/fused_rope",
        "transformer_engine/pytorch/csrc/extensions/apply_rope.cpp",
    ),
    "router": (
        "transformer_engine/common/fused_router",
        "transformer_engine/pytorch/csrc/extensions/router.cpp",
    ),
    "permutation": (
        "transformer_engine/common/triton/permutation.py",
        "transformer_engine/pytorch/triton/permutation.py",
    ),
}


def _spec(operation, family, direction, precision, sources, correctness):
    return CaseSpec(
        name=f"micro.{operation}.{direction}.{precision}",
        level="micro",
        family=family,
        direction=direction,
        precision=precision,
        sources=tuple(
            dict.fromkeys(
                tuple(sources)
                + _FAMILY_SOURCES.get(family, ())
                + (
                    "transformer_engine/pytorch/csrc/extensions/pybind.cpp",
                    "transformer_engine/pytorch/csrc/common.h",
                    "transformer_engine/common/common.h",
                    "transformer_engine/common/utils.cuh",
                    "transformer_engine/common/include/transformer_engine/transformer_engine.h",
                )
            )
        ),
        correctness=tuple(correctness),
    )


def _specifications():
    specs = []
    for operation in (
        "gelu",
        "geglu",
        "qgelu",
        "qgeglu",
        "relu",
        "reglu",
        "srelu",
        "sreglu",
        "silu",
        "swiglu",
        "glu",
    ):
        source = (
            "glu"
            if operation == "glu"
            else (
                "swiglu"
                if operation in ("silu", "swiglu")
                else ("relu" if "relu" in operation or "reglu" in operation else "gelu")
            )
        )
        for direction in ("fwd", "bwd"):
            specs.append(
                _spec(
                    operation,
                    "activation",
                    direction,
                    "bf16",
                    [f"transformer_engine/common/activation/{source}.cu"],
                    ["tests/cpp/operator/test_act.cu", "tests/pytorch/test_fusible_ops.py"],
                )
            )
    for operation in ("layernorm", "rmsnorm"):
        for direction in ("fwd", "bwd"):
            specs.append(
                _spec(
                    operation,
                    "normalization",
                    direction,
                    "bf16",
                    [f"transformer_engine/common/normalization/{operation}"],
                    ["tests/cpp/operator/test_normalization.cu"],
                )
            )
    for operation in ("scaled_softmax", "causal_softmax"):
        for direction in ("fwd", "bwd"):
            source = (
                "scaled_masked_softmax"
                if operation == "scaled_softmax"
                else "scaled_upper_triang_masked_softmax"
            )
            specs.append(
                _spec(
                    operation,
                    "softmax",
                    direction,
                    "bf16",
                    [f"transformer_engine/common/fused_softmax/{source}.cu"],
                    [
                        "tests/cpp/operator/test_softmax.cu",
                        "tests/cpp/operator/test_causal_softmax.cu",
                    ],
                )
            )
    for precision in ("fp8_delayed", "fp8_current", "mxfp8", "fp8_block", "nvfp4"):
        for operation in ("quantize", "dequantize"):
            specs.append(
                _spec(
                    operation,
                    "quantization",
                    "fwd",
                    precision,
                    ["transformer_engine/common/cast/cast.cu"],
                    ["tests/pytorch/test_quantized_tensor.py", "tests/pytorch/test_recipe.py"],
                )
            )
    for operation in (
        "quantize_allocating_partial",
        "quantize_preallocated_partial",
        "dequantize_partial",
    ):
        specs.append(
            _spec(
                operation,
                "quantization",
                "fwd",
                "mxfp8",
                ["transformer_engine/common/cast/cast.cu"],
                ["tests/pytorch/test_quantized_tensor.py"],
            )
        )
    for precision in ("bf16", "fp8_delayed", "mxfp8"):
        for direction in ("fwd", "dgrad", "wgrad"):
            specs.append(
                _spec(
                    "gemm",
                    "gemm",
                    direction,
                    precision,
                    [
                        "transformer_engine/common/gemm/cublaslt_gemm.cu",
                        "transformer_engine/pytorch/cpp_extensions/gemm.py",
                    ],
                    ["tests/pytorch/test_numerics.py"],
                )
            )
    for precision in ("bf16", "mxfp8"):
        for direction in ("fwd", "dgrad", "wgrad"):
            for parameter_layout in ("discrete", "packed"):
                specs.append(
                    _spec(
                        f"grouped_gemm_{parameter_layout}",
                        "gemm",
                        direction,
                        precision,
                        [
                            "transformer_engine/pytorch/_grouped_linear.py",
                            "transformer_engine/pytorch/module/grouped_linear.py",
                            "transformer_engine/pytorch/ops/basic/grouped_linear.py",
                            "transformer_engine/pytorch/cpp_extensions/gemm.py",
                        ],
                        ["tests/pytorch/test_grouped_linear.py"],
                    )
                )
    simple = (
        ("amax", "recipe_stats", "fwd", "bf16", "recipe/current_scaling.cu", "test_recipe.py"),
        (
            "fp8_transpose",
            "transpose",
            "fwd",
            "fp8_storage",
            "transpose/transpose.cu",
            "test_quantized_tensor.py",
        ),
        (
            "swap_first_dims",
            "transpose",
            "fwd",
            "bf16",
            "transpose/swap_first_dims.cu",
            "test_quantized_tensor.py",
        ),
        ("padding", "padding", "fwd", "bf16", "util/padding.cu", "test_sanity.py"),
        ("unpadding", "padding", "fwd", "bf16", "util/padding.cu", "test_sanity.py"),
        (
            "splits_to_offsets",
            "metadata",
            "fwd",
            "int64",
            "util/splits_to_offsets.cu",
            "test_grouped_tensor.py",
        ),
        (
            "multi_tensor_scale",
            "multi_tensor",
            "fwd",
            "bf16",
            "multi_tensor/scale.cu",
            "test_multi_tensor.py",
        ),
        (
            "multi_tensor_l2norm",
            "multi_tensor",
            "fwd",
            "bf16",
            "multi_tensor/l2norm.cu",
            "test_multi_tensor.py",
        ),
        (
            "permute_mask",
            "permutation",
            "fwd",
            "bf16",
            "triton/permutation.py",
            "test_permutation.py",
        ),
        (
            "unpermute_mask",
            "permutation",
            "fwd",
            "bf16",
            "triton/permutation.py",
            "test_permutation.py",
        ),
    )
    for operation, family, direction, precision, source, correctness in simple:
        specs.append(
            _spec(
                operation,
                family,
                direction,
                precision,
                [f"transformer_engine/common/{source}"],
                [f"tests/pytorch/{correctness}"],
            )
        )
    for operation, family, source, correctness in (
        ("dropout", "dropout", "dropout/dropout.cu", "test_fusible_ops.py"),
        ("rope", "rope", "fused_rope/fused_rope.cu", "test_fused_rope.py"),
        (
            "router_topk",
            "router",
            "fused_router/fused_topk_with_score_function.cu",
            "test_fused_router.py",
        ),
    ):
        for direction in ("fwd", "bwd"):
            specs.append(
                _spec(
                    operation,
                    family,
                    direction,
                    "fp32" if family == "router" else "bf16",
                    [f"transformer_engine/common/{source}"],
                    [f"tests/pytorch/{correctness}"],
                )
            )
    return tuple(specs)


MICRO_CASES = _specifications()


def _imports():
    import transformer_engine.pytorch as te
    import transformer_engine_torch as tex
    import torch

    return torch, te, tex


def _checker(torch, expected, *, rtol=0.02, atol=0.02):
    def check(actual):
        if isinstance(expected, (tuple, list)):
            if len(actual) != len(expected):
                raise AssertionError("Output count differs from the independent reference")
            for value, reference in zip(actual, expected):
                torch.testing.assert_close(value.float(), reference.float(), rtol=rtol, atol=atol)
        else:
            torch.testing.assert_close(actual.float(), expected.float(), rtol=rtol, atol=atol)

    return check


def _metadata(profile, shape, **kwargs):
    return {
        "profile": profile,
        "shape": list(shape),
        "input_distribution": "uniform[-1,1]",
        "allocation": "binding-default",
        "state": "static inputs; outputs overwritten",
        **kwargs,
    }


def _random(torch, shape, dtype=None):
    if dtype is None:
        dtype = torch.bfloat16
    return torch.rand(shape, device="cuda", dtype=dtype).mul_(2).sub_(1)


def _activation(spec, profile):
    torch, _, tex = _imports()
    import torch.nn.functional as functional

    operation = spec.name.split(".")[1]
    gated = operation in ("glu", "geglu", "qgeglu", "reglu", "sreglu", "swiglu")
    rows, columns = (1, 32) if profile == "cpu" else (1024, 1024)
    input_tensor = _random(torch, (rows, columns * (2 if gated else 1)))
    reference_input = input_tensor.float().requires_grad_(True)
    gate, linear = reference_input.chunk(2, dim=-1) if gated else (reference_input, None)
    if operation in ("gelu", "geglu"):
        reference = functional.gelu(gate, approximate="tanh")
    elif operation in ("qgelu", "qgeglu"):
        reference = gate * torch.sigmoid(1.702 * gate)
    elif operation in ("relu", "reglu"):
        reference = functional.relu(gate)
    elif operation in ("srelu", "sreglu"):
        reference = functional.relu(gate).square()
    elif operation in ("silu", "swiglu"):
        reference = functional.silu(gate)
    else:
        reference = torch.sigmoid(gate)
    if gated:
        reference = reference * linear
    if spec.direction == "fwd":
        function = getattr(tex, operation)
        run = lambda: function(input_tensor, None)
        expected = reference.detach()
    else:
        gradient = _random(torch, reference.shape)
        expected = torch.autograd.grad(reference, reference_input, gradient.float())[0].detach()
        function = getattr(tex, f"d{operation}")
        run = lambda: function(gradient, input_tensor, None)
    return PreparedCase(
        run,
        _checker(torch, expected),
        _metadata(profile, input_tensor.shape, backend="TE CUDA", quantizer=None),
    )


def _normalization(spec, profile):
    torch, _, tex = _imports()
    operation = spec.name.split(".")[1]
    shape = (1, 32) if profile == "cpu" else (1024, 1024)
    input_tensor = _random(torch, shape)
    weight = torch.ones(shape[-1], device="cuda", dtype=torch.bfloat16)
    bias = torch.zeros_like(weight)
    output = torch.empty_like(input_tensor)
    epsilon = 1e-5
    if operation == "layernorm":
        forward = lambda: tex.layernorm_fwd(
            input_tensor, weight, bias, epsilon, output, None, tex.DType.kBFloat16, 0, False
        )
    else:
        forward = lambda: tex.rmsnorm_fwd(
            input_tensor, weight, epsilon, output, None, tex.DType.kBFloat16, 0, False
        )
    reference_input = input_tensor.float().requires_grad_(True)
    reference_weight = weight.float().requires_grad_(True)
    reference_bias = bias.float().requires_grad_(True)
    if operation == "layernorm":
        reference = torch.nn.functional.layer_norm(
            reference_input, (shape[-1],), reference_weight, reference_bias, epsilon
        )
        parameters = (reference_input, reference_weight, reference_bias)
    else:
        reference = reference_input * torch.rsqrt(
            reference_input.square().mean(-1, keepdim=True) + epsilon
        )
        reference = reference * reference_weight
        parameters = (reference_input, reference_weight)
    if spec.direction == "fwd":
        run = lambda: forward()[0]
        expected = reference.detach()
    else:
        _, mean, inverse_std = forward()
        gradient = _random(torch, shape)
        expected = tuple(
            value.detach() for value in torch.autograd.grad(reference, parameters, gradient.float())
        )
        if operation == "layernorm":
            run = lambda: tex.layernorm_bwd(
                gradient, input_tensor, mean, inverse_std, weight, 0, False
            )
        else:
            run = lambda: tex.rmsnorm_bwd(gradient, input_tensor, inverse_std, weight, 0, False)
    return PreparedCase(
        run,
        _checker(torch, expected, rtol=0.03, atol=0.05),
        _metadata(
            profile,
            shape,
            epsilon=epsilon,
            backend="TE normalization dispatch",
            zero_centered_gamma=False,
        ),
    )


def _softmax(spec, profile):
    torch, _, tex = _imports()
    causal = spec.name.split(".")[1] == "causal_softmax"
    shape = (
        ((128, 2, 2) if profile == "cpu" else (16, 512, 512))
        if causal
        else ((1, 1, 8, 32) if profile == "cpu" else (2, 8, 512, 512))
    )
    input_tensor = _random(torch, shape)
    scale = 0.5
    prefix = "scaled_upper_triang_masked_softmax" if causal else "scaled_softmax"
    function = getattr(tex, f"{prefix}_forward")
    reference = input_tensor.float() * scale
    if causal:
        mask = torch.ones(shape[-2:], dtype=torch.bool, device="cuda").triu(1)
        reference = reference.masked_fill(mask, float("-inf"))
    reference = reference.softmax(-1)
    if spec.direction == "fwd":
        run = lambda: function(input_tensor, scale)
        expected = reference
    else:
        saved_output = function(input_tensor, scale)
        gradient = _random(torch, shape)
        probabilities = saved_output.float()
        expected = (
            scale
            * probabilities
            * (gradient.float() - (gradient.float() * probabilities).sum(-1, keepdim=True))
        )
        backward = getattr(tex, f"{prefix}_backward")
        run = lambda: backward(gradient, saved_output, scale, False)
    return PreparedCase(
        run,
        _checker(torch, expected, rtol=0.02, atol=0.002),
        _metadata(
            profile,
            shape,
            scale=scale,
            causal=causal,
            backend="TE CUDA",
            shape_constraint=(
                "causal batch divisible by 128 at sequence 2; scaled queries divisible by 8 at key"
                " length 32"
            ),
        ),
    )


def _quantizer(torch, te, tex, precision):
    dtype = getattr(te, "DType", tex.DType)
    availability = {
        "fp8_delayed": te.is_fp8_available,
        "fp8_current": te.is_fp8_available,
        "mxfp8": te.is_mxfp8_available,
        "fp8_block": te.is_fp8_block_scaling_available,
        "nvfp4": te.is_nvfp4_available,
    }
    available, reason = availability[precision](return_reason=True)
    if not available:
        raise UnsupportedCase(reason)
    if precision == "fp8_delayed":
        return te.Float8Quantizer(
            torch.ones(1, device="cuda"),
            torch.zeros(1, device="cuda"),
            dtype.kFloat8E4M3,
            rowwise=True,
            columnwise=True,
        )
    if precision == "fp8_current":
        return te.Float8CurrentScalingQuantizer(
            dtype.kFloat8E4M3, torch.device("cuda"), rowwise=True, columnwise=True
        )
    if precision == "mxfp8":
        return te.MXFP8Quantizer(dtype.kFloat8E4M3, rowwise=True, columnwise=True)
    if precision == "fp8_block":
        return te.Float8BlockQuantizer(
            dtype.kFloat8E4M3, rowwise=True, columnwise=True, block_scaling_dim=2
        )
    return te.NVFP4Quantizer(
        rowwise=True, columnwise=True, with_rht=False, stochastic_rounding=False
    )


def _quantization(spec, profile):
    torch, te, tex = _imports()
    dtype = getattr(te, "DType", tex.DType)
    quantizer = _quantizer(torch, te, tex, spec.precision)
    operation = spec.name.split(".")[1]
    partial_outer = operation.endswith("_partial")
    allocating = operation == "quantize_allocating_partial"
    minimum = {"fp8_delayed": 16, "fp8_current": 16, "mxfp8": 32, "fp8_block": 128, "nvfp4": 32}[
        spec.precision
    ]
    shape = (minimum, minimum) if profile == "cpu" else (1024, 1024)
    if partial_outer:
        shape = (32, 32) if profile == "cpu" else (96, 7168)
        quantizer.optimize_for_gemm = False
        input_tensor = (
            torch.randint(0, 2, shape, device="cuda").to(torch.bfloat16) * 2 - 1
        ) * 0.125
    else:
        input_tensor = _random(torch, shape)
    quantized = tex.quantize(input_tensor, quantizer)
    quantize = operation.startswith("quantize")
    if allocating:
        run = lambda: tex.quantize(input_tensor, quantizer)
    elif quantize:
        run = lambda: tex.quantize(input_tensor, quantizer, quantized)
    elif spec.precision == "fp8_block":
        run = lambda: quantized.dequantize(dtype=torch.bfloat16)
    else:
        run = lambda: tex.dequantize(quantized, dtype.kBFloat16)
    tolerance = (0.3, 0.125) if spec.precision == "nvfp4" else (0.07, 0.01)
    if partial_outer:
        tolerance = (0, 0)
    compare = _checker(torch, input_tensor, rtol=tolerance[0], atol=tolerance[1])

    def check(actual):
        compare(actual.dequantize() if quantize else actual)
        if partial_outer:
            output = actual if quantize else quantized
            if output._with_gemm_swizzled_scales:
                raise AssertionError("Expected unswizzled MXFP8 scales")
            rows, columns = shape
            for orientation in ("rowwise", "columnwise"):
                data = getattr(output, f"_{orientation}_data")
                scales = getattr(output, f"_{orientation}_scale_inv")
                if orientation == "rowwise":
                    scales = scales[:rows, : columns // 32].repeat_interleave(32, dim=1)
                else:
                    scales = scales[: rows // 32, :columns].repeat_interleave(32, dim=0)
                decoded = data.view(torch.float8_e4m3fn).float() * torch.exp2(scales.float() - 127)
                compare(decoded)

    allocation = (
        "preallocated quantized output" if quantize and not allocating else "binding-default"
    )
    details = {}
    implementation = {}
    if partial_outer:
        details = {
            "input_distribution": "random signs times 0.125; exactly representable in MXFP8",
            "scale_layout": "default unswizzled allocation; no manual compaction",
        }
        implementation["scale_shapes"] = {
            orientation: list(getattr(quantized, f"_{orientation}_scale_inv").shape)
            for orientation in ("rowwise", "columnwise")
        }

    return PreparedCase(
        run,
        check,
        _metadata(
            profile,
            shape,
            backend=(
                "PyTorch blockwise dequantize composition"
                if not quantize and spec.precision == "fp8_block"
                else "TE quantizer dispatch"
            ),
            rowwise=True,
            columnwise=True,
            allocation=allocation,
            validation=(
                "exact input comparison and independent row/column E4M3 plus E8M0 decoding"
                if partial_outer
                else "quantize/dequantize against original input with format error bound"
            ),
            rtol=tolerance[0],
            atol=tolerance[1],
            **details,
        ),
        implementation=implementation,
    )


def _gemm(spec, profile):
    if "grouped_gemm_" in spec.name:
        return _grouped_gemm(spec, profile)
    torch, te, tex = _imports()
    from transformer_engine.pytorch.cpp_extensions import general_gemm

    minimum = 32 if spec.precision == "mxfp8" else 16
    rows, columns, inner = (
        ((1 if spec.precision == "bf16" else minimum), minimum, minimum)
        if profile == "cpu"
        else (1024, 1024, 1024)
    )
    layout = {"fwd": "TN", "dgrad": "NN", "wgrad": "NT"}[spec.direction]
    operand_a = _random(torch, (columns, inner) if layout == "TN" else (inner, columns))
    operand_b = _random(torch, (inner, rows) if layout == "NT" else (rows, inner))
    if spec.precision != "bf16":
        operand_a = tex.quantize(operand_a, _quantizer(torch, te, tex, spec.precision))
        operand_b = tex.quantize(operand_b, _quantizer(torch, te, tex, spec.precision))
        reference_a, reference_b = operand_a.dequantize().float(), operand_b.dequantize().float()
    else:
        reference_a, reference_b = operand_a.float(), operand_b.float()
    reference = (reference_b.T if layout == "NT" else reference_b) @ (
        reference_a.T if layout == "TN" else reference_a
    )
    output = torch.empty((rows, columns), dtype=torch.bfloat16, device="cuda")
    run = lambda: general_gemm(
        operand_a,
        operand_b,
        out_dtype=torch.bfloat16,
        layout=layout,
        out=output,
        use_split_accumulator=True,
    )[0]
    return PreparedCase(
        run,
        _checker(torch, reference, rtol=0.03, atol=0.08),
        _metadata(
            profile,
            (rows, columns, inner),
            layout=layout,
            backend="cuBLASLt",
            allocation="preallocated output",
            prequantized=True,
            validation="FP32 matmul of the actual quantized operands",
        ),
    )


def _grouped_gemm(spec, profile):
    """Isolate grouped GEMM with packed or discrete expert parameters."""
    torch, _, tex = _imports()
    from transformer_engine.common.recipe import MXFP8BlockScaling
    from transformer_engine.pytorch.cpp_extensions import general_grouped_gemm_for_grouped_tensor
    from transformer_engine.pytorch.module.grouped_linear import (
        is_module_grouped_tensor_path_supported,
    )
    from transformer_engine.pytorch.tensor import MXFP8Quantizer
    from transformer_engine.pytorch.tensor.grouped_tensor import GroupedTensorStorage

    quantized = spec.precision == "mxfp8"
    recipe = MXFP8BlockScaling() if quantized else None
    dtype = torch.bfloat16
    if not is_module_grouped_tensor_path_supported(recipe, dtype):
        raise UnsupportedCase("Requested grouped-tensor GEMM path is unavailable")
    groups = 2
    rows, columns, inner = (
        ((128, 128, 128) if quantized else (1, 32, 32)) if profile == "cpu" else (256, 4096, 7168)
    )
    layout = {"fwd": "TN", "dgrad": "NN", "wgrad": "NT"}[spec.direction]
    discrete = "grouped_gemm_discrete" in spec.name

    def signed_values(shape):
        return (torch.randint(0, 2, shape, device="cuda").to(dtype) * 2 - 1) / 8

    first_shape = (rows, inner) if layout == "NT" else (columns, inner)
    second_shape = (rows, inner if layout == "TN" else columns)
    first_values = [signed_values(first_shape) for _ in range(groups)]
    second_values = [signed_values(second_shape) for _ in range(groups)]
    references = [
        (second.float().T if layout == "NT" else second.float())
        @ (first.float().T if layout == "TN" else first.float())
        for first, second in zip(first_values, second_values, strict=True)
    ]

    def operand(values, rowwise, columnwise, as_discrete=False, varying=False):
        quantizer = None
        if quantized:
            quantizer = MXFP8Quantizer(
                tex.DType.kFloat8E4M3, rowwise=rowwise, columnwise=columnwise
            )
            quantizer.optimize_for_gemm = True
        if as_discrete:
            return [quantizer(value) for value in values] if quantized else values
        data = torch.cat(values, dim=0)
        first_dims = (
            torch.full((groups,), values[0].shape[0], dtype=torch.int64, device="cuda")
            if varying
            else None
        )
        if quantized:
            return tex.group_quantize(data, quantizer, groups, first_dims)
        return GroupedTensorStorage(
            shape=tuple(data.shape),
            dtype=dtype,
            num_tensors=groups,
            data=data,
            first_dims=first_dims,
            tensor_offsets=(
                torch.arange(groups + 1, dtype=torch.int64, device="cuda") * values[0].numel()
                if varying
                else None
            ),
        )

    first = operand(
        first_values,
        layout == "TN",
        layout != "TN",
        as_discrete=discrete and layout != "NT",
        varying=layout == "NT",
    )
    second = operand(second_values, layout != "NT", layout == "NT", varying=True)
    outputs = [torch.empty_like(reference, dtype=dtype) for reference in references]
    output = (
        outputs
        if discrete and layout == "NT"
        else GroupedTensorStorage(
            shape=(groups * outputs[0].shape[0], outputs[0].shape[1]),
            dtype=dtype,
            num_tensors=groups,
            data=torch.empty((groups, *outputs[0].shape), dtype=dtype, device="cuda"),
            first_dims=(
                torch.full((groups,), rows, dtype=torch.int64, device="cuda")
                if layout != "NT"
                else None
            ),
            tensor_offsets=(
                torch.arange(groups + 1, dtype=torch.int64, device="cuda") * outputs[0].numel()
                if layout != "NT"
                else None
            ),
        )
    )

    def run():
        general_grouped_gemm_for_grouped_tensor(first, second, output, layout=layout)
        return output

    def check(actual):
        actual_values = (
            actual
            if isinstance(actual, list)
            else actual.rowwise_data.reshape(groups, *outputs[0].shape)
        )
        tolerance = 2 * torch.finfo(dtype).eps
        for value, reference in zip(actual_values, references, strict=True):
            torch.testing.assert_close(
                value.float(),
                reference,
                rtol=tolerance,
                atol=tolerance * reference.square().mean().sqrt().item(),
            )

    return PreparedCase(
        run,
        check,
        _metadata(
            profile,
            (groups, rows, columns, inner),
            layout=layout,
            backend="cuBLASLt grouped GEMM",
            parameter_layout="discrete" if discrete else "packed",
            allocation="preallocated output; input quantization outside timing",
            input_distribution="signed powers of two, exactly representable in MXFP8",
            validation="independent FP32 per-expert matmul; two BF16 epsilons",
        ),
    )


def _dropout(spec, profile):
    torch, _, tex = _imports()
    shape = (1, 16) if profile == "cpu" else (1024, 1024)
    input_tensor = _random(torch, shape)
    output = torch.empty_like(input_tensor)
    probability = 0.25
    bit_positions = torch.arange(8, device="cuda", dtype=torch.int16)

    def mask_values(mask):
        return ((mask.reshape(-1, 1).to(torch.int16) >> bit_positions) & 1).reshape(shape)

    if spec.direction == "fwd":
        run = lambda: tex.dropout_fwd(input_tensor, probability, output)

        def check(actual):
            values, mask = actual
            expected = input_tensor.float() * mask_values(mask) / (1 - probability)
            _checker(torch, expected)(values)

    else:
        _, mask = tex.dropout_fwd(input_tensor, probability, output)
        expected = input_tensor.float() * mask_values(mask) / (1 - probability)
        run = lambda: tex.dropout_bwd(input_tensor, mask, probability, output)
        check = _checker(torch, expected)
    return PreparedCase(
        run,
        check,
        _metadata(
            profile,
            shape,
            dropout_probability=probability,
            backend="TE CUDA",
            allocation="preallocated data output; allocated mask/RNG",
        ),
    )


def _rope(spec, profile):
    torch, _, tex = _imports()
    from transformer_engine.pytorch.constants import QKVFormat

    shape = (2, 1, 1, 32) if profile == "cpu" else (1024, 2, 8, 64)
    input_tensor = _random(torch, shape)
    half_frequencies = _random(torch, (shape[0], 1, 1, shape[-1] // 2), torch.float32)
    frequencies = torch.cat((half_frequencies, half_frequencies), dim=-1)
    reference_input = input_tensor.float().requires_grad_(True)
    first, second = reference_input.chunk(2, dim=-1)
    rotated = torch.cat((-second, first), dim=-1)
    reference = reference_input * frequencies.cos() + rotated * frequencies.sin()
    if spec.direction == "fwd":
        run = lambda: tex.fused_rope_forward(
            input_tensor, frequencies, None, QKVFormat["sbhd"], False, None, 1, 0
        )
        expected = reference.detach()
    else:
        gradient = _random(torch, shape)
        expected = torch.autograd.grad(reference, reference_input, gradient.float())[0].detach()
        run = lambda: tex.fused_rope_backward(
            gradient, frequencies, None, QKVFormat["sbhd"], False, None, 1, 0
        )
    return PreparedCase(
        run,
        _checker(torch, expected),
        _metadata(profile, shape, backend="TE CUDA", tensor_format="sbhd", interleaved=False),
    )


def _router(spec, profile):
    torch, _, tex = _imports()
    shape = (1, 32) if profile == "cpu" else (2048, 128)
    logits = _random(torch, shape, torch.float32)
    topk = 2
    reference_logits = logits.detach().clone().requires_grad_(True)
    probabilities = reference_logits.softmax(-1)
    indices = probabilities.topk(topk, dim=-1).indices
    reference_map = torch.zeros_like(logits, dtype=torch.bool).scatter_(1, indices, True)
    reference_probs = probabilities * reference_map
    forward = lambda: tex.fused_topk_with_score_function_fwd(
        logits, topk, True, None, None, None, "softmax", None
    )
    if spec.direction == "fwd":
        run = forward

        def check(actual):
            _checker(torch, reference_probs.detach(), rtol=1e-5, atol=1e-6)(actual[0])
            torch.testing.assert_close(actual[1], reference_map)

    else:
        _, routing_map, intermediate = forward()
        gradient = _random(torch, shape, torch.float32)
        output = torch.empty_like(logits)
        expected = torch.autograd.grad(reference_probs, reference_logits, gradient)[0].detach()

        def run():
            tex.fused_topk_with_score_function_bwd(
                routing_map, intermediate, gradient, output, topk, True, None, "softmax"
            )
            return output

        check = _checker(torch, expected, rtol=1e-5, atol=1e-6)
    return PreparedCase(
        run,
        check,
        _metadata(
            profile,
            shape,
            topk=topk,
            use_pre_softmax=True,
            backend="TE CUDA",
            score_function="softmax",
        ),
    )


def _permutation(spec, profile):
    torch, _, _ = _imports()
    from transformer_engine.pytorch.triton.permutation import (
        make_row_id_map,
        permute_with_mask_map,
        unpermute_with_mask_map,
    )

    rows, hidden, experts = (2, 32, 2) if profile == "cpu" else (2048, 1024, 8)
    input_tensor = _random(torch, (rows, hidden))
    expert_indices = torch.arange(rows, device="cuda") % experts
    routing = torch.nn.functional.one_hot(expert_indices, experts).to(torch.bool)
    row_map = make_row_id_map(routing, rows, experts, rows)
    order = routing.T.nonzero(as_tuple=True)[1]
    permuted_reference = input_tensor[order].contiguous()
    if spec.name.split(".")[1] == "permute_mask":
        run = lambda: permute_with_mask_map(
            input_tensor, row_map, None, None, None, rows, experts, rows, hidden, 0
        )[0]
        expected = permuted_reference
    else:
        run = lambda: unpermute_with_mask_map(
            permuted_reference, row_map, None, None, None, rows, experts, hidden
        )[0]
        expected = input_tensor
    return PreparedCase(
        run,
        _checker(torch, expected, rtol=0, atol=0),
        _metadata(
            profile,
            input_tensor.shape,
            experts=experts,
            topk=1,
            backend="Triton",
            routing_map="mask",
            metadata_precomputed=True,
        ),
    )


def _utility(spec, profile):
    torch, _, tex = _imports()
    operation = spec.name.split(".")[1]
    shape = (1, 32) if profile == "cpu" else (1024, 1024)
    input_tensor = _random(torch, shape)
    metadata = _metadata(profile, shape, backend="TE CUDA")
    if operation == "amax":
        output = torch.zeros(1, device="cuda")

        def run():
            output.zero_()
            tex.compute_amax(input_tensor, output)
            return output

        expected = input_tensor.float().abs().amax().reshape(1)
        metadata["state"] = "amax cleared within each call, including graph replay"
    elif operation == "fp8_transpose":
        shape = (16, 16) if profile == "cpu" else (1024, 1024)
        data = torch.randint(0, 256, shape, dtype=torch.uint8, device="cuda")
        output = torch.empty((shape[1], shape[0]), dtype=torch.uint8, device="cuda")
        run = lambda: tex.fp8_transpose(data, tex.DType.kFloat8E4M3, out=output)
        expected = data.T.contiguous()
        metadata.update(
            shape=list(shape), input_distribution="uniform bytes", allocation="preallocated output"
        )
    elif operation == "swap_first_dims":
        shape = (2, 2, 16) if profile == "cpu" else (32, 64, 1024)
        input_tensor = _random(torch, shape)
        output = torch.empty(
            (shape[1], shape[0], shape[2]), dtype=input_tensor.dtype, device="cuda"
        )

        def run():
            tex.swap_first_dims(input_tensor, out=output)
            return output

        expected = input_tensor.transpose(0, 1).contiguous()
        metadata.update(shape=list(shape), allocation="preallocated output")
    elif operation in ("padding", "unpadding"):
        splits = [1, 3] if profile == "cpu" else [255, 513, 129, 1023]
        padded = [((value + 15) // 16) * 16 for value in splits]
        columns = 16 if profile == "cpu" else 1024
        input_tensor = _random(torch, (sum(splits), columns))
        reference = torch.cat(
            [
                torch.nn.functional.pad(piece, (0, 0, 0, target - original))
                for piece, original, target in zip(input_tensor.split(splits), splits, padded)
            ]
        )
        if operation == "padding":
            output = torch.empty_like(reference)

            def run():
                tex.fused_multi_row_padding(input_tensor, output, splits, padded)
                return output

            expected = reference
        else:
            output = torch.empty_like(input_tensor)

            def run():
                tex.fused_multi_row_unpadding(reference, output, padded, splits)
                return output

            expected = input_tensor
        metadata.update(
            shape=list(input_tensor.shape),
            splits=splits,
            padded_splits=padded,
            allocation="preallocated output",
        )
    elif operation == "splits_to_offsets":
        first_dims = torch.tensor(
            [1, 3] if profile == "cpu" else [32, 0, 64, 128] * 16, dtype=torch.int64, device="cuda"
        )
        run = lambda: tex.splits_to_offsets(first_dims, 32)
        expected = (
            torch.cat((torch.zeros(1, dtype=torch.int64, device="cuda"), first_dims.cumsum(0))) * 32
        )
        metadata.update(
            shape=list(first_dims.shape), logical_last_dim=32, input_distribution="fixed splits"
        )
    elif operation in ("multi_tensor_scale", "multi_tensor_l2norm"):
        inputs = [_random(torch, (16 if profile == "cpu" else 262144,)) for _ in range(2)]
        overflow = torch.zeros(1, dtype=torch.int32, device="cuda")
        metadata.update(shape=[2, inputs[0].numel()], chunk_size=65536, tensor_count=2)
        if operation == "multi_tensor_scale":
            outputs = [torch.empty_like(value) for value in inputs]

            def run():
                tex.multi_tensor_scale(65536, overflow, [inputs, outputs], 0.5)
                return outputs

            expected = [value.float() * 0.5 for value in inputs]
        else:
            run = lambda: tex.multi_tensor_l2norm(65536, overflow, [inputs], True)
            per_tensor = torch.stack([value.float().norm() for value in inputs])
            expected = (per_tensor.norm().reshape(1), per_tensor)
    else:
        raise ValueError(f"Unknown micro operation: {operation}")
    return PreparedCase(run, _checker(torch, expected, rtol=0.002, atol=0.002), metadata)


def prepare_micro_case(spec, profile):
    """Prepare the smallest legal CPU workload or a representative GPU workload."""
    if profile not in ("cpu", "gpu"):
        raise ValueError(f"Unknown shape profile: {profile}")
    builders = {
        "activation": _activation,
        "normalization": _normalization,
        "softmax": _softmax,
        "quantization": _quantization,
        "gemm": _gemm,
        "dropout": _dropout,
        "rope": _rope,
        "router": _router,
        "permutation": _permutation,
    }
    return builders.get(spec.family, _utility)(spec, profile)
