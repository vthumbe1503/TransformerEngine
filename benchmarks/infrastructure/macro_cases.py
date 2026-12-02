"""Module and Sequential workloads with independent numerical references."""

from __future__ import annotations

import math

from protocol import CaseSpec, PreparedCase, UnsupportedCase


_MODULE_SOURCES = {
    "linear": ("transformer_engine/pytorch/module/linear.py",),
    "grouped_linear": ("transformer_engine/pytorch/module/grouped_linear.py",),
    "grouped_linear_graph_safe": ("transformer_engine/pytorch/module/grouped_linear.py",),
    "layernorm": (
        "transformer_engine/pytorch/module/layernorm.py",
        "transformer_engine/pytorch/ops/basic/layer_norm.py",
    ),
    "rmsnorm": (
        "transformer_engine/pytorch/module/rmsnorm.py",
        "transformer_engine/pytorch/ops/basic/rmsnorm.py",
    ),
    "layernorm_linear": ("transformer_engine/pytorch/module/layernorm_linear.py",),
    "layernorm_mlp": ("transformer_engine/pytorch/module/layernorm_mlp.py",),
    "dot_product_attention": (
        "transformer_engine/pytorch/attention/dot_product_attention/dot_product_attention.py",
    ),
}
_SEQUENTIAL_SOURCES = {
    "linear": ("transformer_engine/pytorch/ops/linear.py",),
    "layernorm_mlp": (
        "transformer_engine/pytorch/ops/basic/layer_norm.py",
        "transformer_engine/pytorch/ops/linear.py",
        "transformer_engine/pytorch/ops/basic/activation.py",
    ),
    "grouped_mlp": (
        "transformer_engine/pytorch/ops/basic/grouped_linear.py",
        "transformer_engine/pytorch/ops/basic/activation.py",
    ),
}


def _dependencies(operation):
    sources = (
        "transformer_engine/pytorch/module/base.py",
        "transformer_engine/pytorch/quantization.py",
    )
    if "linear" in operation or "mlp" in operation:
        sources += (
            "transformer_engine/common/gemm/",
            "transformer_engine/common/include/transformer_engine/gemm.h",
            "transformer_engine/pytorch/cpp_extensions/gemm.py",
            "transformer_engine/pytorch/csrc/extensions/gemm.cpp",
        )
    if "norm" in operation:
        sources += (
            "transformer_engine/common/normalization/",
            "transformer_engine/pytorch/csrc/extensions/normalization.cpp",
        )
    if "mlp" in operation:
        sources += (
            "transformer_engine/common/activation/gelu.cu",
            "transformer_engine/common/activation/gelu_dbias.cu",
            "transformer_engine/common/activation/activation_template.h",
            "transformer_engine/pytorch/csrc/extensions/activation.cpp",
        )
    if "grouped" in operation:
        sources += (
            "transformer_engine/pytorch/_grouped_linear.py",
            "transformer_engine/pytorch/triton/grouped_dbias_dscales.py",
            "transformer_engine/pytorch/tensor/",
        )
    if "attention" in operation:
        sources += (
            "transformer_engine/common/fused_attn/",
            "transformer_engine/common/cudnn/",
            "transformer_engine/pytorch/attention/dot_product_attention/",
            "transformer_engine/pytorch/cpp_extensions/fused_attn.py",
            "transformer_engine/pytorch/cpp_extensions/cudnn_wrappers.py",
        )
    return sources


MACRO_CASES = (
    tuple(
        CaseSpec(
            name=f"macro.module_{operation}.{direction}.bf16",
            level="macro",
            family="macro_module",
            direction=direction,
            precision="bf16",
            sources=sources + _dependencies(operation),
            correctness=(
                (
                    "tests/pytorch/attention/test_attention.py"
                    if operation == "dot_product_attention"
                    else "tests/pytorch/test_numerics.py"
                ),
            ),
        )
        for operation, sources in _MODULE_SOURCES.items()
        for direction in ("fwd", "fwd_bwd")
    )
    + tuple(
        CaseSpec(
            name=f"macro.sequential_{operation}.{direction}.bf16",
            level="macro",
            family="macro_sequential",
            direction=direction,
            precision="bf16",
            sources=sources
            + _dependencies(operation)
            + (
                "transformer_engine/pytorch/ops/sequential.py",
                "transformer_engine/pytorch/ops/fuser.py",
                "transformer_engine/pytorch/ops/fused/",
            ),
            correctness=("tests/pytorch/test_fusible_ops.py",),
        )
        for operation, sources in _SEQUENTIAL_SOURCES.items()
        for direction in ("fwd", "fwd_bwd")
    )
    + (
        CaseSpec(
            name="macro.sequential_identity.fwd.bf16",
            level="macro",
            family="macro_control",
            direction="fwd",
            precision="bf16",
            sources=(
                "transformer_engine/pytorch/ops/basic/identity.py",
                "transformer_engine/pytorch/ops/sequential.py",
                "transformer_engine/pytorch/ops/fuser.py",
            ),
            correctness=("tests/pytorch/test_fusible_ops.py",),
        ),
    )
)


def _prepared(spec, model, operation, leaves, reference, metadata):
    import torch

    training = spec.direction == "fwd_bwd"
    model.train(training)
    parameters = {id(parameter) for parameter in model.parameters()}
    if not parameters.issubset({id(tensor) for tensor in leaves.values()}):
        raise RuntimeError("Every module parameter must have an independent gradient reference")
    for tensor in leaves.values():
        tensor.requires_grad_(training)
        if training:
            tensor.grad = torch.zeros_like(tensor)
    reference_leaves = {
        name: tensor.detach().clone().requires_grad_(training) for name, tensor in leaves.items()
    }
    with torch.set_grad_enabled(training):
        expected = reference(reference_leaves)
    gradient_scale = 1 / math.sqrt(expected.shape[-1])
    output_gradient = torch.randn_like(expected) * gradient_scale
    expected_gradients = {}
    if training:
        expected.backward(output_gradient)
        for name, tensor in reference_leaves.items():
            if tensor.grad is None:
                raise RuntimeError(f"Independent reference has no gradient for {name}")
            expected_gradients[name] = tensor.grad.detach().clone()
    expected = expected.detach()
    relative_tolerance = 2 * torch.finfo(torch.bfloat16).eps
    expected_values = {"output": expected, **expected_gradients}
    absolute_tolerances = {
        name: max(1e-5, relative_tolerance * value.float().square().mean().sqrt().item())
        for name, value in expected_values.items()
    }
    attention = "attention" in spec.name
    normwise_tolerance = None
    if attention:
        relative_tolerance = 2e-2
        absolute_tolerances = {
            name: 1e-2 * (1 if name == "output" else gradient_scale) for name in expected_values
        }
        normwise_tolerance = 2 * torch.finfo(torch.bfloat16).eps
        metadata["tolerance_source"] = (
            "tests/pytorch/attention/test_attention.py::test_fused_attn_bias_graph_cache"
        )
    metadata.update(
        {
            "training": training,
            "reference": (
                "independent FP32 attention math with BF16 inputs and output"
                if attention
                else "independent native PyTorch operations; BF16 stage boundaries"
            ),
            "correctness_rtol": relative_tolerance,
            "correctness_atol": absolute_tolerances,
            "correctness_normwise_rtol": normwise_tolerance,
            "upstream_gradient_scale": gradient_scale if training else None,
            "tolerance_basis": (
                "existing BF16 attention pointwise bounds, gradient absolute bound "
                "scaled with upstream gradient; additionally relative L2 error <= two BF16 epsilons"
                if attention
                else ("two BF16 epsilons relative and at reference RMS; absolute floor 1e-5")
            ),
            "gradient_reset": "preallocated grad.zero_ inside measured call" if training else None,
            "includes": (
                "module call and backward with preallocated output gradient"
                if training
                else "module call under torch.no_grad"
            ),
            "excludes": "construction, independent reference, loss reduction, optimizer",
        }
    )

    def run():
        with torch.set_grad_enabled(training):
            if training:
                for tensor in leaves.values():
                    tensor.grad.zero_()
            output = operation()
            if training:
                output.backward(output_gradient)
        return output

    def assert_value(name, actual, reference_value):
        torch.testing.assert_close(
            actual,
            reference_value,
            rtol=relative_tolerance,
            atol=absolute_tolerances[name],
            msg=lambda message: f"{name}: {message}",
        )
        if normwise_tolerance is not None:
            difference = torch.linalg.vector_norm(actual.float() - reference_value.float())
            reference_norm = torch.linalg.vector_norm(reference_value.float())
            if difference.item() > normwise_tolerance * reference_norm.item():
                raise AssertionError(
                    f"{name}: L2 error {difference.item()} exceeds "
                    f"{normwise_tolerance} times reference L2 norm {reference_norm.item()}"
                )

    def check(output):
        assert_value("output", output, expected)
        for name, expected_gradient in expected_gradients.items():
            actual_gradient = leaves[name].grad
            if actual_gradient is None:
                raise AssertionError(f"Missing actual gradient for {name}")
            assert_value(name, actual_gradient, expected_gradient)
        groups = getattr(model, "_module_groups", ()) or ()
        if groups:
            metadata["fused_operations"] = [
                {
                    direction: [
                        type(operation).__name__ for operation, _ in getattr(group, direction, ())
                    ]
                    for direction in ("_forward_ops", "_backward_ops")
                }
                for group in groups
            ]
        if "attention" in spec.name:
            from transformer_engine.pytorch.attention.dot_product_attention import (
                dot_product_attention,
            )

            metadata["attention_backend"] = {
                name: str(value)
                for name, value in dot_product_attention._attention_backends.items()
                if name.startswith("use_") or name.endswith("_backend")
            }

    return PreparedCase(
        run=run, check=check, metadata=metadata, graph_safe=spec.family != "macro_control"
    )


def _prepare_attention(spec, profile):
    import torch
    import transformer_engine.pytorch as te

    sequence, heads, head_size = (2, 1, 64) if profile == "cpu" else (512, 8, 64)
    shape = (sequence, 1, heads, head_size)
    leaves = {
        name: torch.randn(shape, device="cuda", dtype=torch.bfloat16)
        for name in ("query", "key", "value")
    }
    model = te.DotProductAttention(
        heads, head_size, attention_dropout=0.0, qkv_format="sbhd", attn_mask_type="causal"
    )

    def reference(tensors):
        query = tensors["query"].permute(1, 2, 0, 3).float()
        key = tensors["key"].permute(1, 2, 0, 3).float()
        value = tensors["value"].permute(1, 2, 0, 3).float()
        scores = query @ key.transpose(-1, -2) / math.sqrt(head_size)
        mask = torch.ones(sequence, sequence, device="cuda", dtype=torch.bool).triu(1)
        probabilities = scores.masked_fill(mask, -float("inf")).softmax(dim=-1)
        output = (probabilities @ value).permute(2, 0, 1, 3).contiguous()
        return output.reshape(sequence, 1, heads * head_size).to(torch.bfloat16)

    return _prepared(
        spec,
        model,
        lambda: model(leaves["query"], leaves["key"], leaves["value"]),
        leaves,
        reference,
        {
            "shape": list(shape),
            "layout": "sbhd",
            "mask": "causal",
            "dropout": 0.0,
            "profile": profile,
            "dispatch": "TE automatic attention backend, recorded after correctness gate",
        },
    )


def prepare_macro_case(spec: CaseSpec, profile: str) -> PreparedCase:
    """Prepare a BF16 module case for minimal-work host or representative GPU timing."""
    import torch
    import torch.nn.functional as functional
    import transformer_engine.pytorch as te
    import transformer_engine.pytorch.ops as ops

    if profile not in ("cpu", "gpu"):
        raise ValueError(f"Unknown shape profile {profile!r}")
    if spec not in MACRO_CASES:
        raise ValueError(f"Unknown macro case {spec.name!r}")
    if not torch.cuda.is_available():
        raise UnsupportedCase("Macro workloads require a CUDA device")
    if "dot_product_attention" in spec.name:
        return _prepare_attention(spec, profile)
    operation_name = spec.name.split(".")[1]
    rows, hidden = (1, 32) if profile == "cpu" else (1024, 1024)
    groups = 4 if "grouped" in operation_name else 1
    rows_per_group = rows
    rows *= groups
    expansion = 4 * hidden
    epsilon = 1e-5
    leaves = {"input": torch.randn(rows, hidden, device="cuda", dtype=torch.bfloat16)}
    module_options = {"device": "cuda", "params_dtype": torch.bfloat16, "bias": True}
    op_options = {"device": "cuda", "dtype": torch.bfloat16}
    metadata = {
        "shape": [rows, hidden],
        "profile": profile,
        "groups": groups,
        "rows_per_group": rows_per_group,
        "bias": True,
        "quantization": "disabled; BF16 inputs and parameters",
        "dispatch": "TE BF16 default module dispatch",
    }

    def register(prefix, layer, attributes):
        for attribute in attributes:
            leaves[f"{prefix}{attribute}"] = getattr(layer, attribute)

    def linear(tensor, tensors, prefix=""):
        return functional.linear(tensor, tensors[f"{prefix}weight"], tensors[f"{prefix}bias"])

    def norm(tensor, tensors, prefix=""):
        return functional.layer_norm(
            tensor, (hidden,), tensors[f"{prefix}weight"], tensors[f"{prefix}bias"], epsilon
        )

    def grouped(tensor, tensors, prefix=""):
        chunks = tensor.split(rows_per_group, dim=0)
        return torch.cat(
            [
                functional.linear(
                    chunk, tensors[f"{prefix}weight{index}"], tensors[f"{prefix}bias{index}"]
                )
                for index, chunk in enumerate(chunks)
            ],
            dim=0,
        )

    if operation_name == "module_linear":
        model = te.Linear(hidden, hidden, **module_options)
        register("", model, ("weight", "bias"))
        reference = lambda tensors: linear(tensors["input"], tensors)
        operation = lambda: model(leaves["input"])
    elif operation_name in ("module_grouped_linear", "module_grouped_linear_graph_safe"):
        graph_safe_path = operation_name.endswith("graph_safe")
        if graph_safe_path:
            from transformer_engine.pytorch.module.grouped_linear import (
                is_module_grouped_tensor_path_supported,
            )

            if not is_module_grouped_tensor_path_supported(None, torch.bfloat16):
                raise UnsupportedCase("BF16 grouped-tensor module path is unavailable")
        model = te.GroupedLinear(
            groups, hidden, hidden, use_grouped_tensor=graph_safe_path, **module_options
        )
        register(
            "",
            model,
            tuple(f"{kind}{index}" for index in range(groups) for kind in ("weight", "bias")),
        )
        splits = torch.full(
            (groups,),
            rows_per_group,
            dtype=torch.int64,
            device="cuda" if graph_safe_path else "cpu",
        )
        reference = lambda tensors: grouped(tensors["input"], tensors)
        operation = lambda: model(leaves["input"], splits)
        metadata["dispatch"] = "grouped tensor" if graph_safe_path else "split GEMMs"
        metadata["splits_device"] = str(splits.device)
    elif operation_name == "module_layernorm":
        model = te.LayerNorm(hidden, eps=epsilon, **op_options)
        register("", model, ("weight", "bias"))
        reference = lambda tensors: norm(tensors["input"], tensors)
        operation = lambda: model(leaves["input"])
    elif operation_name == "module_rmsnorm":
        model = te.RMSNorm(hidden, eps=epsilon, **op_options)
        register("", model, ("weight",))

        def reference(tensors):
            tensor = tensors["input"].float()
            normalized = tensor * (tensor.square().mean(dim=-1, keepdim=True) + epsilon).rsqrt()
            return (normalized * tensors["weight"].float()).to(torch.bfloat16)

        operation = lambda: model(leaves["input"])
        metadata["bias"] = False
    elif operation_name == "module_layernorm_linear":
        model = te.LayerNormLinear(hidden, hidden, eps=epsilon, **module_options)
        register("", model, ("weight", "bias", "layer_norm_weight", "layer_norm_bias"))
        reference = lambda tensors: linear(norm(tensors["input"], tensors, "layer_norm_"), tensors)
        operation = lambda: model(leaves["input"])
    elif operation_name == "module_layernorm_mlp":
        model = te.LayerNormMLP(hidden, expansion, eps=epsilon, **module_options)
        register(
            "",
            model,
            (
                "layer_norm_weight",
                "layer_norm_bias",
                "fc1_weight",
                "fc1_bias",
                "fc2_weight",
                "fc2_bias",
            ),
        )

        def reference(tensors):
            normalized = norm(tensors["input"], tensors, "layer_norm_")
            activated = functional.gelu(linear(normalized, tensors, "fc1_"), approximate="tanh")
            return linear(activated, tensors, "fc2_")

        operation = lambda: model(leaves["input"])
        metadata["ffn_hidden"] = expansion
    elif operation_name == "sequential_linear":
        layer = ops.Linear(hidden, hidden, bias=True, **op_options)
        model = ops.Sequential(layer)
        register("", layer, ("weight", "bias"))
        reference = lambda tensors: linear(tensors["input"], tensors)
        operation = lambda: model(leaves["input"])
    elif operation_name == "sequential_layernorm_mlp":
        normalization = ops.LayerNorm(hidden, eps=epsilon, **op_options)
        first = ops.Linear(hidden, expansion, bias=True, **op_options)
        second = ops.Linear(expansion, hidden, bias=True, **op_options)
        model = ops.Sequential(normalization, first, ops.GELU(), second)
        register("norm_", normalization, ("weight", "bias"))
        register("first_", first, ("weight", "bias"))
        register("second_", second, ("weight", "bias"))

        def reference(tensors):
            normalized = norm(tensors["input"], tensors, "norm_")
            activated = functional.gelu(linear(normalized, tensors, "first_"), approximate="tanh")
            return linear(activated, tensors, "second_")

        operation = lambda: model(leaves["input"])
        metadata["ffn_hidden"] = expansion
    elif operation_name == "sequential_grouped_mlp":
        from transformer_engine.pytorch.ops.basic.grouped_linear import (
            is_op_fuser_grouped_tensor_path_supported,
        )

        if not is_op_fuser_grouped_tensor_path_supported(None, torch.bfloat16, split_alignment=1):
            raise UnsupportedCase("BF16 graph-safe grouped Sequential path is unavailable")
        first = ops.GroupedLinear(groups, hidden, expansion, split_alignment=1, **op_options)
        second = ops.GroupedLinear(groups, expansion, hidden, split_alignment=1, **op_options)
        model = ops.Sequential(first, ops.GELU(), second)
        attributes = tuple(
            f"{kind}{index}" for index in range(groups) for kind in ("weight", "bias")
        )
        register("first_", first, attributes)
        register("second_", second, attributes)
        splits = torch.full((groups,), rows_per_group, dtype=torch.int64, device="cuda")

        def reference(tensors):
            first_output = grouped(tensors["input"], tensors, "first_")
            activated = functional.gelu(first_output, approximate="tanh")
            return grouped(activated, tensors, "second_")

        operation = lambda: model(leaves["input"], splits, splits)
        metadata.update(
            ffn_hidden=expansion, dispatch="grouped tensor Sequential", split_alignment=1
        )
    elif operation_name == "sequential_identity":
        if profile != "cpu":
            raise UnsupportedCase("Identity is a CPU control with no GPU kernels")
        model = ops.Sequential(*(ops.Identity() for _ in range(12)))
        reference = lambda tensors: tensors["input"]
        operation = lambda: model(leaves["input"])
        metadata.update(depth=12, bias=False, dispatch="zero-kernel Sequential identity control")
    else:
        raise ValueError(operation_name)
    return _prepared(spec, model, operation, leaves, reference, metadata)
