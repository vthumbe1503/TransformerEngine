"""PyTorch op, module and Sequential workloads with independent numerical references."""

from __future__ import annotations

import math

from protocol import CaseSpec, PreparedCase, UnsupportedCase


_OP_SOURCES = {
    "gelu": ("transformer_engine/pytorch/ops/basic/activation.py",),
    "swiglu": ("transformer_engine/pytorch/ops/basic/swiglu.py",),
    "linear": ("transformer_engine/pytorch/ops/linear.py",),
    "batched_linear": ("transformer_engine/pytorch/ops/basic/batched_linear.py",),
    "batched_linear_inner": ("transformer_engine/pytorch/ops/basic/batched_linear.py",),
    "layernorm": ("transformer_engine/pytorch/ops/basic/layer_norm.py",),
    "rmsnorm": ("transformer_engine/pytorch/ops/basic/rmsnorm.py",),
}
_MODULE_SOURCES = {
    "linear": ("transformer_engine/pytorch/module/linear.py",),
    "linear_split_autocast": (
        "transformer_engine/pytorch/module/linear.py",
        "transformer_engine/pytorch/module/_common.py",
    ),
    "fp8_padding": ("transformer_engine/pytorch/module/fp8_padding.py",),
    "fp8_unpadding": ("transformer_engine/pytorch/module/fp8_unpadding.py",),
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
    "multihead_attention": (
        "transformer_engine/pytorch/attention/multi_head_attention.py",
        "transformer_engine/pytorch/module/linear.py",
    ),
    "transformer_layer": (
        "transformer_engine/pytorch/transformer.py",
        "transformer_engine/pytorch/attention/multi_head_attention.py",
        "transformer_engine/pytorch/module/linear.py",
        "transformer_engine/pytorch/module/layernorm_linear.py",
        "transformer_engine/pytorch/module/layernorm_mlp.py",
        "transformer_engine/pytorch/jit.py",
    ),
    "dot_product_attention": (
        "transformer_engine/pytorch/attention/dot_product_attention/dot_product_attention.py",
    ),
}
_SEQUENTIAL_SOURCES = {
    "linear": _OP_SOURCES["linear"],
    "mlp": _OP_SOURCES["linear"] + _OP_SOURCES["gelu"],
    "layernorm_mlp": (
        "transformer_engine/pytorch/ops/basic/layer_norm.py",
        "transformer_engine/pytorch/ops/linear.py",
        "transformer_engine/pytorch/ops/basic/activation.py",
    ),
    "grouped_swiglu_host": (
        "transformer_engine/pytorch/ops/basic/grouped_linear.py",
        "transformer_engine/pytorch/ops/basic/swiglu.py",
    ),
    "grouped_mlp": (
        "transformer_engine/pytorch/ops/basic/grouped_linear.py",
        "transformer_engine/pytorch/ops/basic/activation.py",
    ),
}


# These public entry points have comparable, unquantized single-device implementations.
_FRONTEND_OPERATIONS = {
    *(f"op_{name}" for name in _OP_SOURCES),
    "module_linear",
    "module_linear_split_autocast",
    "module_grouped_linear",
    "module_fp8_padding",
    "module_fp8_unpadding",
    "module_dot_product_attention",
    "module_multihead_attention",
    "module_transformer_layer",
    "module_layernorm",
    "module_rmsnorm",
    "module_layernorm_linear",
    "module_layernorm_mlp",
    "sequential_linear",
    "sequential_mlp",
    "sequential_layernorm_mlp",
    "sequential_grouped_swiglu_host",
}

_ATTENTION_MODULES = {
    "dot_product_attention": "DotProductAttention",
    "multihead_attention": "MultiheadAttention",
    "transformer_layer": "TransformerLayer",
}


def _frontend_sources(kind, operation):
    if f"{kind}_{operation}" not in _FRONTEND_OPERATIONS:
        return ()
    sources = (
        "transformer_engine/pytorch/__init__.py",
        "transformer_engine/pytorch/cpp/__init__.py",
        "transformer_engine/pytorch/cpp/_common.py",
        "transformer_engine/pytorch/csrc/extensions.h",
        "transformer_engine/pytorch/csrc/extensions/pybind.cpp",
    )
    if operation == "transformer_layer":
        sources += ("transformer_engine/pytorch/cpp/transformer.py",)
    if operation in _ATTENTION_MODULES:
        sources += (
            "transformer_engine/pytorch/cpp/attention.py",
            "transformer_engine/pytorch/csrc/extensions/cpp_attention.cpp",
            "transformer_engine/pytorch/csrc/extensions/cpp_attention.h",
        )
        if operation == "dot_product_attention":
            return sources
    if "grouped" in operation or "batched" in operation or "padding" in operation:
        sources += (
            "transformer_engine/pytorch/cpp/_grouped.py",
            "transformer_engine/pytorch/csrc/extensions/cpp_grouped.cpp",
            "transformer_engine/pytorch/csrc/extensions/cpp_grouped.h",
        )
        if "padding" not in operation:
            sources += ("transformer_engine/pytorch/csrc/extensions/gemm_workspace.h",)
        if operation != "grouped_swiglu_host":
            return sources
    sources += ("transformer_engine/pytorch/csrc/extensions/cpp.cpp",)
    if (
        operation in ("gelu", "swiglu", "transformer_layer", "grouped_swiglu_host")
        or "norm" in operation
        or "mlp" in operation
    ):
        sources += (
            "transformer_engine/pytorch/csrc/extensions/cpp_kernels.h",
            "transformer_engine/pytorch/csrc/extensions/cpp_kernels.cpp",
        )
    if (
        "linear" in operation
        or "mlp" in operation
        or operation in ("multihead_attention", "transformer_layer")
    ):
        sources += (
            "transformer_engine/pytorch/csrc/extensions/gemm_workspace.h",
            "transformer_engine/pytorch/csrc/extensions/cpp_linear.cpp",
            "transformer_engine/pytorch/csrc/extensions/cpp_linear.h",
        )
    if kind == "module":
        sources += ("transformer_engine/pytorch/cpp/module.py",)
    else:
        sources += (
            "transformer_engine/pytorch/cpp/ops.py",
            "transformer_engine/pytorch/ops/op.py",
        )
        if kind == "op":
            sources += ("transformer_engine/pytorch/ops/fuser.py",)
        if "linear" in operation or "mlp" in operation:
            sources += (
                "transformer_engine/pytorch/ops/basic/basic_linear.py",
                "transformer_engine/pytorch/ops/basic/bias.py",
            )
    return sources


def _dependencies(operation):
    sources = (
        "transformer_engine/pytorch/module/base.py",
        "transformer_engine/pytorch/quantization.py",
    )
    if (
        "linear" in operation
        or "mlp" in operation
        or operation in ("multihead_attention", "transformer_layer", "grouped_swiglu_host")
    ):
        sources += (
            "transformer_engine/common/gemm/",
            "transformer_engine/common/include/transformer_engine/gemm.h",
            "transformer_engine/pytorch/cpp_extensions/gemm.py",
            "transformer_engine/pytorch/csrc/extensions/gemm.cpp",
        )
    if "padding" in operation:
        sources += (
            "transformer_engine/common/util/padding.cu",
            "transformer_engine/common/include/transformer_engine/padding.h",
            "transformer_engine/pytorch/csrc/extensions/padding.cpp",
        )
    if "norm" in operation or operation == "transformer_layer":
        sources += (
            "transformer_engine/common/normalization/",
            "transformer_engine/pytorch/csrc/extensions/normalization.cpp",
        )
    if operation in ("gelu", "swiglu", "grouped_swiglu_host"):
        sources += (
            "transformer_engine/common/activation/",
            "transformer_engine/pytorch/csrc/extensions/activation.cpp",
        )
    if "mlp" in operation or operation == "transformer_layer":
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
    if operation in _ATTENTION_MODULES:
        sources += (
            "transformer_engine/common/fused_attn/",
            "transformer_engine/common/cudnn/",
            "transformer_engine/pytorch/attention/dot_product_attention/",
            "transformer_engine/pytorch/cpp_extensions/fused_attn.py",
            "transformer_engine/pytorch/cpp_extensions/cudnn_wrappers.py",
        )
    return sources


OP_CASES = tuple(
    CaseSpec(
        name=f"micro.op_{operation}.{direction}.bf16",
        level="micro",
        family="pytorch_op",
        direction=direction,
        precision="bf16",
        sources=sources + _dependencies(operation) + _frontend_sources("op", operation),
        correctness=(
            ("tests/pytorch/test_batched_linear.py",)
            if "batched" in operation
            else ("tests/pytorch/test_fusible_ops.py",)
        ),
    )
    for operation, sources in _OP_SOURCES.items()
    for direction in ("fwd", "fwd_bwd")
)


MACRO_CASES = (
    tuple(
        CaseSpec(
            name=f"macro.module_{operation}.{direction}.bf16",
            level="macro",
            family="macro_module",
            direction=direction,
            precision="bf16",
            sources=sources + _dependencies(operation) + _frontend_sources("module", operation),
            correctness=(
                {
                    "dot_product_attention": "tests/pytorch/attention/test_attention.py",
                    "fp8_padding": "tests/pytorch/test_grouped_linear.py",
                    "fp8_unpadding": "tests/pytorch/test_grouped_linear.py",
                }.get(operation, "tests/pytorch/test_numerics.py"),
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
            + _frontend_sources("sequential", operation)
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


FRONTEND_CASES = tuple(
    case for case in OP_CASES + MACRO_CASES if case.name.split(".")[1] in _FRONTEND_OPERATIONS
)


# The Python control transfers its split tensor to CUDA inside each grouped
# op. This may synchronize and is unsuitable for CUDA graph capture.
HOST_SPLIT_CASES = frozenset(
    case for case in FRONTEND_CASES if "sequential_grouped_swiglu_host" in case.name
)


def _prepared(spec, model, operation, leaves, reference, metadata):
    import torch

    implementation = {}
    if spec in FRONTEND_CASES:
        implementation["module"] = f"{type(model).__module__}.{type(model).__qualname__}"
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
    expected_values = {"output": expected, **expected_gradients}
    bf16_bound = 2 * torch.finfo(torch.bfloat16).eps
    attention = spec.name.split(".")[1].removeprefix("module_") in _ATTENTION_MODULES
    normwise_tolerance = bf16_bound if attention else None
    if "padding" in spec.name:
        relative_tolerance = 0.0
        absolute_tolerances = dict.fromkeys(expected_values, 0.0)
        tolerance_basis = "exact BF16 row copies and zero fill"
    elif "dot_product_attention" in spec.name:
        relative_tolerance = 2e-2
        absolute_tolerances = {
            name: 1e-2 * (1 if name == "output" else gradient_scale) for name in expected_values
        }
        metadata["tolerance_source"] = (
            "tests/pytorch/attention/test_attention.py::test_fused_attn_bias_graph_cache"
        )
        tolerance_basis = (
            "BF16 attention pointwise bounds with the gradient absolute bound scaled by "
            "the upstream gradient and per-tensor relative L2 error <= two BF16 epsilons"
        )
    elif attention:
        # Projection gradients reduce over tokens as well as hidden dimensions.
        relative_tolerance = 1e-2
        absolute_tolerances = dict.fromkeys(expected_values, 5e-2)
        metadata["tolerance_source"] = "tests/pytorch/test_numerics.py::test_mha_accuracy"
        tolerance_basis = (
            "BF16 MHA pointwise bounds and per-tensor relative L2 error <= two BF16 epsilons"
        )
    else:
        relative_tolerance = bf16_bound
        absolute_tolerances = {
            name: max(1e-5, relative_tolerance * value.float().square().mean().sqrt().item())
            for name, value in expected_values.items()
        }
        tolerance_basis = "two BF16 epsilons relative and at reference RMS with absolute floor 1e-5"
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
            "tolerance_basis": tolerance_basis,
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
            details = implementation if spec in FRONTEND_CASES else metadata
            details["fused_operations"] = [
                {
                    direction: [
                        type(operation).__name__ for operation, _ in getattr(group, direction, ())
                    ]
                    for direction in ("_forward_ops", "_backward_ops")
                }
                for group in groups
            ]
        if attention and implementation.get("frontend") == "cpp":
            implementation["attention_backend"] = "ATen scaled_dot_product_attention"
        elif attention:
            from transformer_engine.pytorch.attention.dot_product_attention import (
                dot_product_attention,
            )

            implementation["attention_backend"] = {
                name: str(value)
                for name, value in dot_product_attention._attention_backends.items()
                if name.startswith("use_") or name.endswith("_backend")
            }

    return PreparedCase(
        run=run,
        check=check,
        metadata=metadata,
        graph_safe=spec.family != "macro_control" and spec not in HOST_SPLIT_CASES,
        implementation=implementation,
    )


def _prepare_attention(spec, profile, te):
    import torch
    import torch.nn.functional as functional

    name = _ATTENTION_MODULES[spec.name.split(".")[1].removeprefix("module_")]
    cls = getattr(te, name, None)
    if cls is None:
        raise UnsupportedCase(f"This revision does not expose {name}")
    sequence, heads, head_size = (2, 1, 64) if profile == "cpu" else (512, 8, 64)
    hidden = heads * head_size
    metadata = {
        "layout": "sbhd",
        "mask": "causal",
        "dropout": 0.0,
        "profile": profile,
        "dispatch": "automatic causal attention backend",
    }

    def attention(query, key, value):
        q, k, v = (tensor.permute(1, 2, 0, 3).float() for tensor in (query, key, value))
        scores = q @ k.transpose(-1, -2) / math.sqrt(head_size)
        mask = torch.ones(sequence, sequence, device=q.device, dtype=torch.bool).triu(1)
        probabilities = scores.masked_fill(mask, -float("inf")).softmax(dim=-1)
        output = (probabilities @ v).permute(2, 0, 1, 3).contiguous()
        return output.reshape(sequence, 1, hidden).to(torch.bfloat16)

    if name == "DotProductAttention":
        shape = (sequence, 1, heads, head_size)
        leaves = {
            key: torch.randn(shape, device="cuda", dtype=torch.bfloat16)
            for key in ("query", "key", "value")
        }
        model = cls(
            heads, head_size, attention_dropout=0.0, qkv_format="sbhd", attn_mask_type="causal"
        )
        metadata["shape"] = list(shape)
        return _prepared(
            spec,
            model,
            lambda: model(leaves["query"], leaves["key"], leaves["value"]),
            leaves,
            lambda tensors: attention(tensors["query"], tensors["key"], tensors["value"]),
            metadata,
        )

    encoder = name == "TransformerLayer"
    shape = [sequence, 1, hidden]
    options = dict(
        hidden_size=hidden,
        num_attention_heads=heads,
        attention_dropout=0.0,
        fuse_qkv_params=True,
        qkv_weight_interleaved=True,
        params_dtype=torch.bfloat16,
        bias=True,
        device="cuda",
    )
    metadata.update(
        shape=shape, heads=heads, head_size=head_size, qkv="fused interleaved", bias=True
    )
    epsilon = 1e-5
    if encoder:
        model = cls(
            ffn_hidden_size=4 * hidden,
            hidden_dropout=0.0,
            layer_type="encoder",
            layernorm_epsilon=epsilon,
            activation="gelu",
            self_attn_mask_type="causal",
            attn_input_format="sbhd",
            **options,
        )
        metadata.update(
            ffn_hidden=4 * hidden, activation="gelu", normalization="pre-LayerNorm", eps=epsilon
        )
    else:
        model = cls(qkv_format="sbhd", attn_mask_type="causal", input_layernorm=False, **options)
    leaves = {
        "input": torch.randn(shape, device="cuda", dtype=torch.bfloat16),
        **dict(model.named_parameters()),
    }

    def reference(tensors):
        def norm(x, prefix):
            return functional.layer_norm(
                x,
                (hidden,),
                tensors[prefix + "layer_norm_weight"],
                tensors[prefix + "layer_norm_bias"],
                epsilon,
            )

        x = tensors["input"]
        prefix = "self_attention." if encoder else ""
        qkv = prefix + ("layernorm_qkv." if encoder else "qkv.")
        h = norm(x, qkv) if encoder else x
        packed = functional.linear(h, tensors[qkv + "weight"], tensors[qkv + "bias"])
        context = attention(*packed.view(sequence, 1, heads, 3, head_size).unbind(-2))
        weight, bias = tensors[prefix + "proj.weight"], tensors[prefix + "proj.bias"]
        if not encoder:
            return functional.linear(context, weight, bias)
        # With return_bias=True TE rounds the projections before each residual add.
        residual = x + (functional.linear(context, weight) + bias)
        h = norm(residual, "layernorm_mlp.")
        h = functional.linear(
            h, tensors["layernorm_mlp.fc1_weight"], tensors["layernorm_mlp.fc1_bias"]
        )
        h = functional.gelu(h, approximate="tanh")
        return residual + (
            functional.linear(h, tensors["layernorm_mlp.fc2_weight"])
            + tensors["layernorm_mlp.fc2_bias"]
        )

    return _prepared(spec, model, lambda: model(leaves["input"]), leaves, reference, metadata)


def _prepare_padding(spec, profile, te):
    import torch
    import torch.nn.functional as functional

    pad = "fp8_padding" in spec.name
    cls = getattr(te, "Fp8Padding" if pad else "Fp8Unpadding", None)
    if cls is None:
        raise UnsupportedCase("This revision does not expose padding modules")
    splits, hidden = ([1, 2], 32) if profile == "cpu" else ([255, 257, 511, 513], 1024)
    padded = [math.ceil(size / 16) * 16 for size in splits]
    shape = [sum(splits if pad else padded), hidden]
    x = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    model = cls(len(splits), align_size=16)

    def reference(tensors):
        pieces = tensors["input"].split(splits if pad else padded)
        if pad:
            return torch.cat(
                [
                    functional.pad(piece, (0, 0, 0, size - len(piece)))
                    for piece, size in zip(pieces, padded)
                ]
            )
        return torch.cat([piece[:size] for piece, size in zip(pieces, splits)])

    if pad:
        with torch.no_grad():
            _, actual = model(x, splits)
        if actual != padded:
            raise AssertionError(f"Expected padded splits {padded}, got {actual}")
    return _prepared(
        spec,
        model,
        (lambda: model(x, splits)[0]) if pad else (lambda: model(x, splits)),
        {"input": x},
        reference,
        {"profile": profile, "shape": shape, "splits": splits, "padded": padded, "alignment": 16},
    )


def _prepare_split_autocast(spec, profile, te):
    """Measure one split QKV projection with FP32 leaves and BF16 computation."""
    import inspect
    import torch
    import torch.nn.functional as functional

    linear = getattr(te, "Linear", None)
    if linear is None or "parameters_split" not in inspect.signature(linear.__init__).parameters:
        raise UnsupportedCase("This revision lacks Linear with parameters_split")
    if not hasattr(torch, "autocast"):
        raise UnsupportedCase("This PyTorch version lacks torch.autocast")
    rows, hidden = (1, 32) if profile == "cpu" else (1024, 1024)
    splits = {"query": hidden, "key": hidden // 2, "value": hidden // 2}
    model = linear(
        hidden,
        sum(splits.values()),
        parameters_split=splits,
        bias=True,
        params_dtype=torch.float32,
        device="cuda",
    )
    leaves = {"input": torch.randn(rows, hidden, dtype=torch.float32, device="cuda")}
    with torch.no_grad():
        for index, name in enumerate(splits):
            leaves[name + "_weight"] = getattr(model, name + "_weight")
            bias = getattr(model, name + "_bias")
            # Distinct nonzero biases make omissions and split ordering observable.
            bias.fill_((index + 1) / 16)
            leaves[name + "_bias"] = bias

    def operation():
        # End autocast before _prepared invokes backward. Each forward has its own cache.
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return model(leaves["input"])

    def reference(tensors):
        # Do not use TE's shared-storage views or autocast policy in the reference.
        weight = torch.cat([tensors[name + "_weight"] for name in splits])
        bias = torch.cat([tensors[name + "_bias"] for name in splits])
        return functional.linear(tensors["input"].bfloat16(), weight.bfloat16(), bias.bfloat16())

    return _prepared(
        spec,
        model,
        operation,
        leaves,
        reference,
        {
            "profile": profile,
            "shape": [rows, hidden],
            "parameters_split": splits,
            "bias": True,
            "input_dtype": "float32",
            "params_dtype": "float32",
            "autocast": "CUDA BF16 for each forward, including context entry and exit",
            "dispatch": "split Linear with three named weight and bias pairs",
        },
    )


def prepare_macro_case(spec: CaseSpec, profile: str, frontend=None) -> PreparedCase:
    """Prepare a BF16 op, module or Sequential, including backward when requested."""
    import torch
    import torch.nn.functional as functional
    import transformer_engine.pytorch as te

    if frontend is not None:
        if spec not in FRONTEND_CASES:
            raise ValueError(f"{spec.name} has no paired frontend case")
        te = frontend
    ops = te.ops

    if profile not in ("cpu", "gpu"):
        raise ValueError(f"Unknown shape profile {profile!r}")
    if spec not in MACRO_CASES and spec not in OP_CASES:
        raise ValueError(f"Unknown op or macro case {spec.name!r}")
    if not torch.cuda.is_available():
        raise UnsupportedCase("PyTorch workloads require a CUDA device")
    if spec in FRONTEND_CASES and not torch.cuda.is_bf16_supported(including_emulation=False):
        raise UnsupportedCase("These cases require native BF16 support")
    operation_name = spec.name.split(".")[1]
    if operation_name == "module_linear_split_autocast":
        return _prepare_split_autocast(spec, profile, te)
    if operation_name.removeprefix("module_") in _ATTENTION_MODULES:
        return _prepare_attention(spec, profile, te)
    if "padding" in spec.name:
        return _prepare_padding(spec, profile, te)
    if spec in HOST_SPLIT_CASES:
        if not all(hasattr(ops, name) for name in ("GroupedLinear", "SwiGLU", "Sequential")):
            raise UnsupportedCase("This revision lacks grouped SwiGLU Sequential operations")
    rows, hidden = (1, 32) if profile == "cpu" else (1024, 1024)
    if "batched" in operation_name:
        batch_dim = -2 if operation_name.endswith("_inner") else 0
        groups = 2
        if batch_dim == -2:
            rows = max(rows, 2)  # Keep the transposed stride nontrivial.
        shape = [groups, rows, hidden] if batch_dim == 0 else [rows, groups, hidden]
    else:
        groups = 4 if "grouped" in operation_name else 1
        shape = [rows * groups, hidden]
    rows_per_group = rows
    expansion = 4 * hidden
    epsilon = 1e-5
    leaves = {"input": torch.randn(shape, device="cuda", dtype=torch.bfloat16)}
    module_options = {"device": "cuda", "params_dtype": torch.bfloat16, "bias": True}
    op_options = {"device": "cuda", "dtype": torch.bfloat16}
    metadata = {
        "shape": shape,
        "profile": profile,
        "groups": groups,
        "rows_per_group": rows_per_group,
        "bias": True,
        "quantization": "disabled; BF16 inputs and parameters",
        "dispatch": (
            "single public op with all component kernels"
            if spec.level == "micro"
            else "TE BF16 default module dispatch"
        ),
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

    api = ops if spec.level == "micro" else te
    if operation_name == "op_gelu":
        model = ops.GELU()
        reference = lambda tensors: functional.gelu(tensors["input"], approximate="tanh")
        operation = lambda: model(leaves["input"])
        metadata["bias"] = False
    elif operation_name == "op_swiglu":
        model = ops.SwiGLU()

        def reference(tensors):
            gate, value = tensors["input"].float().chunk(2, dim=-1)
            return (functional.silu(gate) * value).to(torch.bfloat16)

        operation = lambda: model(leaves["input"])
        metadata["bias"] = False
    elif operation_name in ("op_batched_linear", "op_batched_linear_inner"):
        if not hasattr(ops, "BatchedLinear"):
            raise UnsupportedCase("This revision does not expose ops.BatchedLinear")
        model = ops.BatchedLinear(
            groups, hidden, hidden, input_batch_dim=batch_dim, bias=True, **op_options
        )
        register("", model, ("weight", "bias"))

        def reference(tensors):
            return torch.stack(
                [
                    functional.linear(x, w, b)
                    for x, w, b in zip(
                        tensors["input"].unbind(batch_dim), tensors["weight"], tensors["bias"]
                    )
                ],
                dim=batch_dim,
            )

        operation = lambda: model(leaves["input"])
        metadata["input_batch_dim"] = batch_dim
    elif operation_name in ("op_linear", "module_linear"):
        options = {"bias": True, **op_options} if spec.level == "micro" else module_options
        model = api.Linear(hidden, hidden, **options)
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
    elif operation_name in ("module_layernorm", "op_layernorm"):
        model = api.LayerNorm(hidden, eps=epsilon, **op_options)
        register("", model, ("weight", "bias"))
        reference = lambda tensors: norm(tensors["input"], tensors)
        operation = lambda: model(leaves["input"])
    elif operation_name in ("module_rmsnorm", "op_rmsnorm"):
        model = api.RMSNorm(hidden, eps=epsilon, **op_options)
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
    elif operation_name in ("sequential_mlp", "sequential_layernorm_mlp"):
        layers = []
        if operation_name == "sequential_layernorm_mlp":
            normalization = ops.LayerNorm(hidden, eps=epsilon, **op_options)
            register("norm_", normalization, ("weight", "bias"))
            layers.append(normalization)
        first = ops.Linear(hidden, expansion, bias=True, **op_options)
        second = ops.Linear(expansion, hidden, bias=True, **op_options)
        model = ops.Sequential(*layers, first, ops.GELU(), second)
        register("first_", first, ("weight", "bias"))
        register("second_", second, ("weight", "bias"))

        def reference(tensors):
            value = tensors["input"]
            if layers:
                value = norm(value, tensors, "norm_")
            activated = functional.gelu(linear(value, tensors, "first_"), approximate="tanh")
            return linear(activated, tensors, "second_")

        operation = lambda: model(leaves["input"])
        metadata["ffn_hidden"] = expansion
    elif spec in HOST_SPLIT_CASES:
        first = ops.GroupedLinear(groups, hidden, 2 * expansion, bias=True, **op_options)
        second = ops.GroupedLinear(groups, expansion, hidden, bias=True, **op_options)
        model = ops.Sequential(first, ops.SwiGLU(), second)
        attributes = tuple(
            f"{kind}{index}" for index in range(groups) for kind in ("weight", "bias")
        )
        register("first_", first, attributes)
        register("second_", second, attributes)
        splits = torch.full((groups,), rows_per_group, dtype=torch.int64, device="cpu")

        def reference(tensors):
            projected = grouped(tensors["input"], tensors, "first_")
            gate, value = projected.float().chunk(2, dim=-1)
            activated = (functional.silu(gate) * value).to(projected.dtype)
            return grouped(activated, tensors, "second_")

        operation = lambda: model(leaves["input"], splits, splits)
        metadata.update(
            ffn_hidden=expansion,
            splits_device="cpu",
            dispatch="GroupedLinear-SwiGLU-GroupedLinear with preallocated CPU splits",
            timing_scope=(
                "Eager only. Python copies CPU splits to CUDA inside each op and may block."
            ),
        )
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
