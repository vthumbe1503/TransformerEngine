"""Accumulation-interval weight preparation, including real grouped MLP fusion."""

from __future__ import annotations

import inspect
import math

from protocol import CaseSpec, PreparedCase, UnsupportedCase

_SOURCES = (
    "transformer_engine/pytorch/ops/op.py",
    "transformer_engine/pytorch/ops/sequential.py",
    "transformer_engine/pytorch/ops/fuser.py",
    "transformer_engine/pytorch/graph.py",
    "transformer_engine/pytorch/ops/basic/basic_linear.py",
    "transformer_engine/pytorch/ops/basic/grouped_linear.py",
    "transformer_engine/pytorch/_grouped_linear.py",
    "transformer_engine/pytorch/module/grouped_linear.py",
    "transformer_engine/pytorch/ops/fused/",
    "transformer_engine/pytorch/module/base.py",
    "transformer_engine/pytorch/tensor/utils.py",
    "transformer_engine/pytorch/csrc/extensions/cast.cpp",
    "transformer_engine/pytorch/csrc/extensions/swizzle.cpp",
    "transformer_engine/pytorch/csrc/extensions/grouped_mlp_experimental.cpp",
    "transformer_engine/common/cast/cast_grouped.cu",
    "transformer_engine/common/cast/nvfp4/",
    "transformer_engine/common/hadamard_transform/",
    "transformer_engine/common/include/transformer_engine/hadamard_transform.h",
    "transformer_engine/common/swizzle/",
    "transformer_engine/common/include/transformer_engine/swizzle.h",
    "transformer_engine/common/include/transformer_engine/utils.h",
    "transformer_engine/common/util/utils.cu",
)
_OPERATIONS = ("linear", "grouped_discrete", "grouped_packed", "mlp_discrete", "mlp_packed")
_MODULE_TABLE_SHAPES = {
    **{
        f"macro.module_linear.fwd_bwd.mxfp8_primary.m{tokens}_k8192_n8192": (
            tokens,
            8192,
            8192,
            1,
        )
        for tokens in (1024, 8192)
    },
    **{
        f"macro.module_grouped_linear_{layout}.fwd_bwd.mxfp8_primary."
        f"g8_m{tokens}_k7168_n4096": (tokens, 7168, 4096, 8)
        for layout in ("split", "discrete", "packed")
        for tokens in (1024, 8192)
    },
}
WEIGHT_CACHE_CASES = (
    tuple(
        CaseSpec(
            name=f"macro.sequential_weight_cache_{operation}.{direction}.{precision}",
            level="macro",
            family="macro_sequential",
            direction=direction,
            precision=precision,
            sources=_SOURCES,
            correctness=(
                "tests/pytorch/test_fusible_ops.py",
                "tests/pytorch/test_grouped_mlp.py",
            ),
        )
        for operation in _OPERATIONS
        for direction in ("fwd", "fwd_bwd")
        for precision in ("mxfp8", "mxfp8_primary")
    )
    + tuple(
        CaseSpec(
            name=f"macro.sequential_weight_cache_linear.{direction}.{precision}",
            level="macro",
            family="macro_sequential",
            direction=direction,
            precision=precision,
            sources=_SOURCES,
            correctness=("tests/pytorch/test_fusible_ops.py",),
        )
        for direction in ("fwd", "fwd_bwd")
        for precision in ("nvfp4", "nvfp4_primary")
    )
    + tuple(
        CaseSpec(
            name=f"macro.sequential_weight_cache_{operation}.{direction}.{precision}",
            level="macro",
            family="macro_sequential",
            direction=direction,
            precision=precision,
            sources=_SOURCES,
            correctness=("tests/pytorch/test_grouped_mlp.py",),
        )
        for operation in ("grouped_discrete", "grouped_packed")
        for direction in ("fwd", "fwd_bwd")
        for precision in ("nvfp4_row", "nvfp4_row_primary")
    )
    + tuple(
        CaseSpec(
            name=f"macro.sequential_weight_cache_mlp_discrete.{direction}.{precision}",
            level="macro",
            family="macro_sequential",
            direction=direction,
            precision=precision,
            sources=_SOURCES,
            correctness=("tests/pytorch/test_grouped_mlp.py",),
        )
        for direction in ("fwd", "fwd_bwd")
        for precision in ("nvfp4_rht", "nvfp4_rht_primary")
    )
    + tuple(
        CaseSpec(
            name=f"macro.{operation}.{direction}.{precision}",
            level="macro",
            family="macro_module" if operation.startswith("module_") else "macro_sequential",
            direction=direction,
            precision=precision,
            sources=_SOURCES,
            correctness=(
                "tests/pytorch/test_grouped_linear.py",
                "tests/pytorch/test_fusible_ops.py",
            ),
        )
        for operation, precision in (
            ("module_grouped_linear_packed", "bf16"),
            ("module_grouped_linear_discrete", "mxfp8"),
            ("module_grouped_linear_packed", "mxfp8"),
            ("sequential_weight_cache_grouped_packed", "bf16"),
        )
        for direction in ("fwd", "fwd_bwd")
    )
    + tuple(
        CaseSpec(
            name=f"macro.{operation}.fwd_bwd.mxfp8_primary",
            level="macro",
            family="macro_module" if operation.startswith("module_") else "macro_sequential",
            direction="fwd_bwd",
            precision="mxfp8_primary",
            sources=_SOURCES
            + (
                "transformer_engine/pytorch/module/linear.py",
                "transformer_engine/pytorch/tensor/mxfp8_tensor.py",
                "transformer_engine/pytorch/csrc/quantizer.cpp",
            ),
            correctness=(
                "tests/pytorch/test_numerics.py",
                "tests/pytorch/test_fusible_ops.py",
            ),
        )
        for operation in ("module_linear_partial", "sequential_weight_cache_linear_partial")
    )
    + tuple(
        CaseSpec(
            name=f"macro.{operation}.fwd_bwd.{precision}",
            level="macro",
            family="macro_module",
            direction="fwd_bwd",
            precision=precision,
            sources=_SOURCES + ("transformer_engine/pytorch/module/linear.py",),
            correctness=("tests/pytorch/test_weight_swizzle_in_layers.py",),
        )
        for operation, precision in (
            ("module_linear", "mxfp8_primary"),
            ("module_grouped_linear_split", "mxfp8_primary"),
            ("module_grouped_linear_discrete", "mxfp8_primary"),
            ("module_grouped_linear_packed", "mxfp8_primary"),
            ("module_linear", "nvfp4_primary"),
            ("module_grouped_linear_discrete", "nvfp4_1d_primary"),
            ("module_grouped_linear_discrete", "nvfp4_2d_primary"),
            ("module_grouped_linear_packed", "nvfp4_1d_primary"),
            ("module_grouped_linear_packed", "nvfp4_2d_primary"),
        )
    )
    + tuple(
        CaseSpec(
            name=name,
            level="macro",
            family="macro_module",
            direction="fwd_bwd",
            precision="mxfp8_primary",
            sources=_SOURCES + ("transformer_engine/pytorch/module/linear.py",),
            correctness=("tests/pytorch/test_weight_swizzle_in_layers.py",),
        )
        for name in _MODULE_TABLE_SHAPES
    )
    + tuple(
        CaseSpec(
            name=f"micro.weight_swizzle_{layout}.fwd.{precision}",
            level="micro",
            family="swizzle",
            direction="fwd",
            precision=precision,
            sources=_SOURCES,
            correctness=("tests/pytorch/test_weight_swizzle_in_layers.py",),
        )
        for layout in ("single", "compact", "multi", "grouped", "discrete_ptrs")
        for precision in ("mxfp8", "nvfp4")
        if precision == "mxfp8" or layout in ("single", "multi", "grouped")
    )
)


def prepare_weight_cache_case(spec, profile):
    """Import feature APIs only when preparing a selected case."""
    import torch
    from transformer_engine.pytorch.quantization import FP8GlobalStateManager

    if spec.precision.startswith("mxfp8"):
        supported, reason = FP8GlobalStateManager.is_mxfp8_available()
        if not supported:
            raise UnsupportedCase(reason)
    elif spec.precision.startswith("nvfp4"):
        supported, reason = FP8GlobalStateManager.is_nvfp4_available()
        if not supported:
            raise UnsupportedCase(reason)
    if spec.level == "micro":
        return _prepare_swizzle(spec, profile)
    if spec.precision.startswith("mxfp8") and torch.cuda.get_device_capability()[0] < 10:
        raise UnsupportedCase("Weight cache workloads require Blackwell MXFP8 GEMMs")
    return _prepare_linear_interval(spec, profile)


def _prepare_linear_interval(spec, profile):
    """Prepare module or Sequential intervals with independent parameter gradients."""
    import torch
    import transformer_engine.pytorch as te
    from transformer_engine.common.recipe import MXFP8BlockScaling, NVFP4BlockScaling
    from transformer_engine.pytorch.module import base
    from transformer_engine.pytorch.quantization import FP8GlobalStateManager
    from transformer_engine.pytorch.tensor import GroupedTensor
    from transformer_engine.pytorch.tensor import utils as tensor_utils

    operation = spec.name.split(".")[1].removeprefix("sequential_weight_cache_")
    partial_outer = operation.endswith("_partial")
    operation = operation.removesuffix("_partial")
    module = operation.startswith("module_")
    if module:
        operation = operation.replace("module_grouped_linear_", "grouped_").removeprefix("module_")
    grouped = operation != "linear"
    legacy_split = module and operation == "grouped_split"
    mlp = operation.startswith("mlp_")
    packed = operation.endswith("_packed")
    primary = spec.precision.endswith("_primary")
    training = spec.direction == "fwd_bwd"
    groups = 2 if grouped else 1
    quantized = spec.precision.startswith(("mxfp8", "nvfp4"))
    nvfp4 = spec.precision.startswith("nvfp4")
    hidden = (128 if quantized else 32) if profile == "cpu" else 7168
    intermediate = (128 if quantized else 16) if profile == "cpu" else 2048
    rows_per_group = 256 if grouped else (32 if profile == "cpu" else 256)
    if profile == "cpu" and (module or not quantized):
        rows_per_group = 128 if quantized else 1
    if partial_outer:
        rows_per_group, hidden, intermediate = (
            (32, 32, 16) if profile == "cpu" else (96, 7168, 2080)
        )
    if spec.name in _MODULE_TABLE_SHAPES and profile == "gpu":
        rows, hidden, output_features, groups = _MODULE_TABLE_SHAPES[spec.name]
        rows_per_group = rows // groups
        intermediate = output_features // 2
    rows = groups * rows_per_group
    accumulation_steps = 4 if quantized else 1
    dtype = torch.bfloat16
    row_scaled_nvfp4 = spec.precision.startswith("nvfp4_row")
    rht_nvfp4 = spec.precision.startswith("nvfp4_rht")
    module_nvfp4 = module and grouped and nvfp4
    if nvfp4:
        recipe_options = dict(
            disable_rht=not (rht_nvfp4 or module_nvfp4), disable_stochastic_rounding=True
        )
        if rht_nvfp4 or spec.precision == "nvfp4_1d_primary":
            recipe_options["disable_2d_quantization"] = True
        if module_nvfp4:
            recipe_options["disable_2d_quantization"] = spec.precision == "nvfp4_1d_primary"
        if row_scaled_nvfp4:
            if "row_scaled_weight" not in inspect.signature(NVFP4BlockScaling).parameters:
                raise UnsupportedCase("This TE version does not support row-scaled NVFP4 weights")
            recipe_options.update(
                disable_2d_quantization=True,
                row_scaled_activation=True,
                row_scaled_weight=True,
            )
        recipe = NVFP4BlockScaling(**recipe_options)
    else:
        recipe = MXFP8BlockScaling() if quantized else None
    supports_cache = quantized and (
        module or "is_first_microbatch" in inspect.signature(te.ops.Sequential.forward).parameters
    )
    supports_primary_cache = any(
        hasattr(tensor_utils, name)
        for name in (
            "get_quantized_weight_workspaces",
            "get_group_quantized_weight_workspace",
            "_prepare_quantized_tensors_for_gemm",
        )
    ) or any(hasattr(base, name) for name in ("_get_gemm_views", "_get_gemm_swizzled_scales_views"))
    if mlp:
        fused_type = getattr(te.ops.fused, "GroupedMLP_CuTeGEMMGLU", None)
        if fused_type is None or not fused_type.is_supported():
            raise UnsupportedCase("The fused CuTe grouped MLP is unavailable")
    split_alignment = 256 if quantized else 1
    if grouped and not mlp and not legacy_split:
        from transformer_engine.pytorch.module.grouped_linear import (
            is_module_grouped_tensor_path_supported,
        )
        from transformer_engine.pytorch.ops.basic.grouped_linear import (
            is_op_fuser_grouped_tensor_path_supported,
        )

        supported = (
            is_module_grouped_tensor_path_supported(recipe, dtype)
            if module
            else is_op_fuser_grouped_tensor_path_supported(
                recipe, dtype, split_alignment=split_alignment
            )
        )
        if not supported:
            raise UnsupportedCase("Requested grouped-tensor linear path is unavailable")
    options = dict(device="cuda", dtype=dtype)

    def make_model():
        with te.quantized_model_init(enabled=primary, recipe=recipe):
            if module and not grouped:
                first = te.Linear(
                    hidden, 2 * intermediate, bias=False, device="cuda", params_dtype=dtype
                )
            elif module:
                first = te.GroupedLinear(
                    groups,
                    hidden,
                    2 * intermediate,
                    bias=False,
                    single_grouped_weight=packed,
                    use_grouped_tensor=not legacy_split,
                    device="cuda",
                    params_dtype=dtype,
                )
            elif grouped:
                first = te.ops.GroupedLinear(
                    groups,
                    hidden,
                    2 * intermediate,
                    bias=False,
                    single_grouped_weight=packed,
                    split_alignment=split_alignment,
                    **options,
                )
            else:
                first = te.ops.BasicLinear(hidden, 2 * intermediate, **options)
            operations = [first]
            if mlp:
                second = te.ops.GroupedLinear(
                    groups,
                    intermediate,
                    hidden,
                    bias=False,
                    single_grouped_weight=packed,
                    split_alignment=256,
                    **options,
                )
                operations.extend((te.ops.ScaledSwiGLU(glu_interleave_size=32), second))
            return first if module else te.ops.Sequential(*operations)

    model = make_model()

    def signed_values(shape, exponent):
        return (torch.randint(0, 2, shape, device="cuda").to(dtype) * 2 - 1) * (2.0**exponent)

    references = {}
    parameters = dict(model.named_parameters())
    with torch.no_grad():
        for name, parameter in parameters.items():
            value = signed_values(tuple(parameter.shape), -math.ceil(math.log2(hidden)) // 2)
            if isinstance(parameter, GroupedTensor):
                parts = parameter.split_into_quantized_tensors()
                for part, source in zip(parts, value.reshape(groups, *parts[0].shape), strict=True):
                    part.copy_(source)
            else:
                parameter.copy_(value)
            references[name] = value.float().requires_grad_(training)
            parameter.requires_grad_(training)
            if training:
                parameter.grad = torch.zeros(parameter.shape, dtype=dtype, device="cuda")
    inputs = signed_values((rows, hidden), -3).requires_grad_(training)
    probabilities = torch.full((rows,), 0.5, dtype=dtype, device="cuda", requires_grad=training)
    splits = (
        [rows_per_group] * groups
        if legacy_split
        else torch.full((groups,), rows_per_group, dtype=torch.int64, device="cuda")
    )
    graph_skip_flag = (
        torch.zeros(1, dtype=torch.float32, device="cuda") if module and quantized else None
    )
    reference_input = inputs.detach().float().requires_grad_(training)
    reference_probs = probabilities.detach().float().requires_grad_(training)
    leaves = {**parameters, "input": inputs}
    reference_leaves = {**references, "input": reference_input}
    if mlp:
        leaves["probabilities"] = probabilities
        reference_leaves["probabilities"] = reference_probs
    if training:
        inputs.grad = torch.zeros_like(inputs)
        if mlp:
            probabilities.grad = torch.zeros_like(probabilities)

    def weight(layer_index, group_index):
        prefix = "" if module else f"{layer_index}."
        if not grouped:
            return references[f"{prefix}weight"]
        if packed:
            return references[f"{prefix}weight"].reshape(
                groups, -1, hidden if layer_index == 0 else intermediate
            )[group_index]
        return references[f"{prefix}weight{group_index}"]

    with torch.set_grad_enabled(training):
        expected_parts = []
        for group_index, input_part in enumerate(reference_input.chunk(groups)):
            first_output = torch.nn.functional.linear(input_part, weight(0, group_index))
            if mlp:
                interleaved = first_output.reshape(rows_per_group, -1, 2, 32)
                gate = interleaved[:, :, 0].reshape(rows_per_group, intermediate)
                value = interleaved[:, :, 1].reshape(rows_per_group, intermediate)
                activated = torch.nn.functional.silu(gate) * value
                activated = activated * reference_probs.chunk(groups)[group_index].unsqueeze(-1)
                expected_parts.append(torch.nn.functional.linear(activated, weight(2, group_index)))
            else:
                expected_parts.append(first_output)
        expected = torch.cat(expected_parts).to(dtype)
    output_gradient = signed_values(tuple(expected.shape), -3)
    expected_gradients = {}
    if training:
        (expected.float() * accumulation_steps).backward(output_gradient.float())
        expected_gradients = {
            name: leaf.grad.detach().clone() for name, leaf in reference_leaves.items()
        }
        if module_nvfp4:
            from transformer_engine.pytorch.custom_recipes.reference_nvfp4 import (
                NVFP4QuantizerRef,
                cast_from_fp4x2,
            )
            from transformer_engine.pytorch.custom_recipes.reference_utils import Fp4Formats

            reference_quantizer = NVFP4QuantizerRef(
                dtype=Fp4Formats.E2M1, rowwise=False, columnwise=True, with_rht=True
            )

            def reference_columnwise(value):
                quantized_value = reference_quantizer.quantize(value)
                data = cast_from_fp4x2(quantized_value.data_t, torch.float32)
                scales = quantized_value.scale_t.float().repeat_interleave(16, dim=1)
                return data * scales * (quantized_value.global_amax_col / (448 * 6))

            weight_gradients = [
                reference_columnwise(gradient_part)
                @ reference_columnwise(input_part).T
                * accumulation_steps
                for input_part, gradient_part in zip(
                    inputs.detach().chunk(groups), output_gradient.chunk(groups), strict=True
                )
            ]
            if packed:
                expected_gradients["weight"] = torch.stack(weight_gradients).reshape(
                    parameters["weight"].shape
                )
            else:
                for group_index, gradient in enumerate(weight_gradients):
                    expected_gradients[f"weight{group_index}"] = gradient
    expected = expected.detach()
    uncached_output, uncached_gradients = None, {}
    if rht_nvfp4 or module_nvfp4:
        uncached_model = make_model()
        uncached_parameters = dict(uncached_model.named_parameters())
        with torch.no_grad():
            for name, parameter in uncached_parameters.items():
                parameter.copy_(parameters[name])
                parameter.requires_grad_(training)
        uncached_input = inputs.detach().clone().requires_grad_(training)
        uncached_probs = probabilities.detach().clone().requires_grad_(training)
        uncached_leaves = {
            **uncached_parameters,
            "input": uncached_input,
        }
        if mlp:
            uncached_leaves["probabilities"] = uncached_probs
        if training:
            for leaf in uncached_leaves.values():
                leaf.grad = torch.zeros(leaf.shape, dtype=dtype, device="cuda")
        with torch.set_grad_enabled(training):
            for _ in range(accumulation_steps):
                with te.autocast(recipe=recipe):
                    uncached_output = (
                        uncached_model(uncached_input, splits, uncached_probs, splits)
                        if mlp
                        else uncached_model(uncached_input, splits)
                    )
                if training:
                    uncached_output.backward(output_gradient)
        uncached_output = uncached_output.detach().clone()
        if mlp:
            uncached_operations = [
                type(operation).__name__
                for operation, _ in uncached_model._module_groups[0]._forward_ops
            ]
            if uncached_operations != ["GroupedMLP_CuTeGEMMGLU"]:
                raise AssertionError(
                    f"Expected uncached CuTe grouped MLP fusion, got {uncached_operations}"
                )
        if training:
            uncached_gradients = {
                name: leaf.grad.detach().clone() for name, leaf in uncached_leaves.items()
            }
    metadata = {
        "profile": profile,
        "shape": [rows, hidden],
        "weight_shape": [2 * intermediate, hidden],
        "groups": groups,
        "single_grouped_weight": packed,
        "legacy_split_quantization": legacy_split,
        "fuse_wgrad_accumulation": False,
        "primary_parameters": primary,
        "recipe": type(recipe).__name__ if quantized else None,
        "row_scaled_nvfp4": row_scaled_nvfp4,
        "rht_nvfp4": rht_nvfp4,
        "module_rht_nvfp4": module_nvfp4,
        "nvfp4_weight_2d": nvfp4 and not recipe.disable_2d_quantization,
        "accumulation_steps": accumulation_steps,
        "cache_control": (
            {
                "eager": "host is_first_microbatch schedule; no device flag",
                "graph": "device flag filled before each microbatch; fill cost included",
            }
            if module and quantized
            else None
        ),
        "comparison": (
            "cached GA4 versus equivalent uncached GA4 on older TE"
            if quantized
            else "one BF16 grouped-tensor linear invocation"
        ),
        "input_distribution": (
            "random signed powers of two before deterministic RHT/FP4 quantization; nonlinear"
            " intermediates are not exactly representable"
            if rht_nvfp4
            else (
                "random signed powers of two; independently quantized RHT wgrad operands"
                if module_nvfp4
                else (
                    "random signed powers of two; exactly representable in both quantized"
                    " orientations"
                )
            )
        ),
        "reference": (
            "independent FP32 PyTorch linear/autograd and NVFP4QuantizerRef RHT wgrad; BF16 output"
            if module_nvfp4
            else "independent FP32 PyTorch linear/SiLU/autograd; BF16 output"
        ),
        "tolerance_basis": (
            "RHT and nonlinear E2M1 intermediate quantization: relative L2 <= 0.25, matching"
            " the E2M1 epsilon and grouped-MLP NVFP4 test relative tolerance; additional"
            " uncached fused output/gradient checks use BF16 rtol=0.016, atol=1e-5"
            if rht_nvfp4
            else (
                "FP8 quantization of nonlinear intermediate values: relative L2 <= 0.08 output,"
                " 0.12 gradients"
                if mlp
                else (
                    "two BF16 epsilons for exact quantized operands and their accumulated gradients"
                )
            )
        ),
        "includes": (
            "full four-microbatch interval, one refresh, three reuses; preallocated gradient"
            " zeroing"
            if quantized
            else "one grouped-tensor forward/backward; preallocated gradient zeroing"
        ),
        "excludes": "optimizer, construction, correctness references, JIT compilation",
    }

    def run():
        previous_skip_flag = FP8GlobalStateManager.get_skip_fp8_weight_update_tensor()
        graph_control = graph_skip_flag is not None and FP8GlobalStateManager.fp8_graph_capturing()
        if module and quantized:
            FP8GlobalStateManager.quantization_state.skip_fp8_weight_update_tensor = (
                graph_skip_flag if graph_control else None
            )
        try:
            with torch.set_grad_enabled(training):
                if training:
                    for leaf in leaves.values():
                        leaf.grad.zero_()
                for microbatch_index in range(accumulation_steps):
                    if graph_control:
                        FP8GlobalStateManager.set_skip_fp8_weight_update_tensor(
                            microbatch_index != 0
                        )
                    kwargs = (
                        {"is_first_microbatch": microbatch_index == 0} if supports_cache else {}
                    )
                    with te.autocast(enabled=quantized, recipe=recipe):
                        if mlp:
                            output = model(inputs, splits, probabilities, splits, **kwargs)
                        elif grouped:
                            output = model(inputs, splits, **kwargs)
                        else:
                            output = model(inputs, **kwargs)
                    if training:
                        output.backward(output_gradient)
        finally:
            if module and quantized:
                FP8GlobalStateManager.quantization_state.skip_fp8_weight_update_tensor = (
                    previous_skip_flag
                )
        return output

    def assert_value(name, actual, reference):
        actual = actual.float()
        reference = reference.float()
        if mlp:
            relative_error = torch.linalg.vector_norm(
                actual - reference
            ) / torch.linalg.vector_norm(reference).clamp_min(1e-12)
            limit = 0.25 if rht_nvfp4 else (0.08 if name == "output" else 0.12)
            metadata.setdefault("reference_relative_l2", {})[name] = relative_error.item()
            if not torch.isfinite(relative_error) or relative_error.item() > limit:
                raise AssertionError(f"{name}: relative L2 error {relative_error.item()} > {limit}")
        else:
            tolerance = 2 * torch.finfo(dtype).eps
            torch.testing.assert_close(
                actual,
                reference,
                rtol=tolerance,
                atol=tolerance * reference.square().mean().sqrt().item(),
            )

    workspace_pointers = None

    def check(output):
        nonlocal workspace_pointers
        assert_value("output", output, expected)
        for name, gradient in expected_gradients.items():
            assert_value(name, leaves[name].grad, gradient)
        if uncached_output is not None:
            torch.testing.assert_close(output, uncached_output, rtol=0.016, atol=1e-5)
            for name, gradient in uncached_gradients.items():
                torch.testing.assert_close(leaves[name].grad, gradient, rtol=0.016, atol=1e-5)
        if module:
            metadata["dispatch"] = (
                "module split-quantize grouped GEMM"
                if legacy_split
                else ("module grouped tensor" if grouped else "module Linear")
            )
            if quantized and (not primary or supports_primary_cache):
                current_pointers = tuple(
                    buffer.data_ptr()
                    for workspace in model._fp8_workspaces.values()
                    for attribute in (
                        "rowwise_data",
                        "columnwise_data",
                        "scale_inv",
                        "columnwise_scale_inv",
                        "_rowwise_data",
                        "_columnwise_data",
                        "_rowwise_scale_inv",
                        "_columnwise_scale_inv",
                    )
                    if (buffer := getattr(workspace, attribute, None)) is not None
                )
                if not current_pointers:
                    raise AssertionError("Expected persistent module weight workspaces")
                if workspace_pointers is not None and current_pointers != workspace_pointers:
                    raise AssertionError(
                        "Module weight workspace storage changed between intervals"
                    )
                workspace_pointers = current_pointers
            return
        operations = [
            type(operation).__name__ for operation, _ in model._module_groups[0]._forward_ops
        ]
        metadata["fused_operations"] = operations
        if mlp and operations != ["GroupedMLP_CuTeGEMMGLU"]:
            raise AssertionError(f"Expected real CuTe grouped MLP fusion, got {operations}")

    return PreparedCase(
        run=run,
        check=check,
        metadata=metadata,
        implementation={
            "cache_api_available": supports_cache,
            "primary_scale_cache_available": supports_primary_cache if primary else None,
            "cache_schedule": (
                [True, False, False, False] if supports_cache else [None] * accumulation_steps
            ),
            "device_noop_schedule": [0, 1, 1, 1] if module and quantized else None,
            **(
                {
                    "primary_scale_shapes": {
                        name: {
                            orientation: (
                                list(buffer.shape)
                                if (buffer := getattr(parameter, f"_{orientation}_scale_inv"))
                                is not None
                                else None
                            )
                            for orientation in ("rowwise", "columnwise")
                        }
                        for name, parameter in parameters.items()
                    }
                }
                if partial_outer
                else {}
            ),
        },
    )


def _prepare_swizzle(spec, profile):
    import torch
    import transformer_engine_torch as tex
    from transformer_engine.pytorch.constants import DType
    from transformer_engine.pytorch.tensor import MXFP8Quantizer, NVFP4Quantizer
    from transformer_engine.pytorch.module import base
    from transformer_engine.pytorch.tensor import utils as tensor_utils

    layout = spec.name.split(".")[1].removeprefix("weight_swizzle_")
    shape = (96, 160) if layout == "compact" else ((128, 128) if profile == "cpu" else (4096, 7168))
    groups = 1 if layout in ("single", "compact") else 2
    nvfp4 = spec.precision == "nvfp4"
    quantizer = (
        NVFP4Quantizer(
            rowwise=True,
            columnwise=True,
            with_rht=layout == "grouped",
            with_post_rht_amax=layout == "grouped",
            with_2d_quantization=False,
        )
        if nvfp4
        else MXFP8Quantizer(DType.kFloat8E4M3, rowwise=True, columnwise=True)
    )
    quantizer.internal = False
    quantizer.optimize_for_gemm = False
    weights = [
        quantizer(torch.randn(shape, dtype=torch.bfloat16, device="cuda")) for _ in range(groups)
    ]
    if layout == "compact":
        for weight in weights:
            weight._rowwise_scale_inv = weight._rowwise_scale_inv[: shape[0], :].contiguous()
            weight._columnwise_scale_inv = weight._columnwise_scale_inv[
                : shape[0] // 32, :
            ].contiguous()
    views = None
    supports_split_cache = hasattr(base, "_get_gemm_swizzled_scales_views") and not (
        layout == "grouped" and nvfp4
    )
    prepare_operands = getattr(tensor_utils, "_prepare_quantized_tensors_for_gemm", None)
    prepare_weights = getattr(tensor_utils, "get_quantized_weight_workspaces", None)
    prepare_grouped_weight = getattr(tensor_utils, "get_group_quantized_weight_workspace", None)
    supports_tensor_cache = prepare_operands is not None
    supports_weight_cache = (
        prepare_grouped_weight is not None if layout == "grouped" else prepare_weights is not None
    )
    supports_cache = hasattr(base, "_get_gemm_views") or (
        layout != "discrete_ptrs"
        and (supports_split_cache or supports_tensor_cache or supports_weight_cache)
    )
    grouped_weight = None
    if layout == "grouped":
        dense = torch.randn((groups, *shape), dtype=torch.bfloat16, device="cuda")
        grouped_weight = tex.group_quantize(
            dense.reshape(groups * shape[0], shape[1]),
            quantizer,
            groups,
            torch.full((groups,), shape[0], dtype=torch.int64, device="cuda") if nvfp4 else None,
        )
    pointer_outputs = [None, None]
    accumulation_steps = 4
    skip_flags = [
        torch.tensor([float(index != 0)], dtype=torch.float32, device="cuda")
        for index in range(accumulation_steps)
    ]

    def swizzle_reference(scales, columnwise):
        scales = scales.view(torch.uint8)
        source = scales.T if columnwise and not nvfp4 else scales
        source = source[
            : shape[1] if columnwise else shape[0],
            : math.ceil((shape[0] if columnwise else shape[1]) / (16 if nvfp4 else 32)),
        ]
        padded_rows = math.ceil(source.shape[0] / 128) * 128
        padded_columns = math.ceil(source.shape[1] / 4) * 4
        padded = torch.zeros(
            (padded_rows, padded_columns), dtype=source.dtype, device=source.device
        )
        padded[: source.shape[0], : source.shape[1]] = source
        return (
            padded.reshape(padded_rows // 128, 4, 32, padded_columns // 4, 4)
            .permute(0, 3, 2, 1, 4)
            .contiguous()
            .flatten()
        )

    expected = [
        (
            swizzle_reference(weight._rowwise_scale_inv, False),
            swizzle_reference(weight._columnwise_scale_inv, True),
        )
        for weight in weights
    ]

    def run():
        nonlocal views
        for microbatch_index in range(accumulation_steps):
            if layout == "discrete_ptrs":
                for orientation, (data_name, scale_name) in enumerate(
                    (
                        ("_rowwise_data", "_rowwise_scale_inv"),
                        ("_columnwise_data", "_columnwise_scale_inv"),
                    )
                ):
                    kwargs = (
                        {
                            "output": pointer_outputs[orientation],
                            "noop_flag": skip_flags[microbatch_index],
                        }
                        if supports_cache
                        else {}
                    )
                    pointer_outputs[orientation] = (
                        tex.grouped_mlp_experimental.swizzle_scales_and_pack_ptrs_for_discrete_weights(
                            [getattr(weight, data_name) for weight in weights],
                            [getattr(weight, scale_name) for weight in weights],
                            "mxfp8_rowwise" if orientation == 0 else "mxfp8_columnwise",
                            weights[0].device,
                            **kwargs,
                        )
                    )
                views = pointer_outputs
            elif supports_weight_cache:
                if grouped_weight is not None:
                    view, _ = prepare_grouped_weight(
                        grouped_weight,
                        views[0] if views is not None else None,
                        True,
                        skip_flags[microbatch_index],
                    )
                    views = [view]
                else:
                    views, _ = prepare_weights(
                        weights,
                        views if views is not None else [None] * len(weights),
                        True,
                        skip_flags[microbatch_index],
                    )
            elif supports_tensor_cache:
                operands = [grouped_weight] if grouped_weight is not None else weights
                views, _ = prepare_operands(
                    operands,
                    views if views is not None else [None] * len(operands),
                    True,
                    skip_flags[microbatch_index],
                )
            elif supports_split_cache:
                if grouped_weight is not None:
                    view, _ = base._get_grouped_tensor_gemm_swizzled_scales_view(
                        grouped_weight,
                        views[0] if views is not None else None,
                        True,
                        skip_flags[microbatch_index],
                    )
                    views = [view]
                else:
                    views, _ = base._get_gemm_swizzled_scales_views(
                        weights,
                        views if views is not None else [None] * len(weights),
                        True,
                        skip_flags[microbatch_index],
                    )
            elif supports_cache:
                views, _ = base._get_gemm_views(
                    [grouped_weight] if grouped_weight is not None else weights,
                    views,
                    True,
                    skip_flags[microbatch_index],
                )
            elif grouped_weight is not None:
                view = grouped_weight.copy()
                tex.grouped_swizzle_for_gemm(view, True, True)
                views = [view]
            else:
                views = [type(weight).make_like(weight) for weight in weights]
                if layout == "compact":
                    tex.multi_tensor_swizzle_scales_for_gemm_unchecked_(views, True, False)
                    tex.multi_tensor_swizzle_scales_for_gemm_unchecked_(views, False, True)
                elif groups == 1:
                    tex.swizzle_scales_for_gemm_(views[0])
                else:
                    tex.multi_tensor_swizzle_scales_for_gemm_(views, True, False)
                    tex.multi_tensor_swizzle_scales_for_gemm_(views, False, True)
        return views

    def check(output):
        if layout == "discrete_ptrs":
            for orientation, result in enumerate(output):
                expected_scales = torch.cat([pair[orientation] for pair in expected])
                torch.testing.assert_close(result[2].flatten(), expected_scales, rtol=0, atol=0)
                data_name = "_rowwise_data" if orientation == 0 else "_columnwise_data"
                assert result[0].tolist() == [
                    getattr(weight, data_name).data_ptr() for weight in weights
                ]
        elif grouped_weight is not None:
            for actual, original in zip(
                output[0].split_into_quantized_tensors(),
                grouped_weight.split_into_quantized_tensors(),
                strict=True,
            ):
                for columnwise in (False, True):
                    name = "_columnwise_scale_inv" if columnwise else "_rowwise_scale_inv"
                    torch.testing.assert_close(
                        getattr(actual, name).view(torch.uint8).flatten(),
                        swizzle_reference(getattr(original, name), columnwise),
                        rtol=0,
                        atol=0,
                    )
        else:
            for actual, (rowwise, columnwise) in zip(output, expected, strict=True):
                torch.testing.assert_close(
                    actual._rowwise_scale_inv.flatten(), rowwise, rtol=0, atol=0
                )
                torch.testing.assert_close(
                    actual._columnwise_scale_inv.flatten(), columnwise, rtol=0, atol=0
                )

    return PreparedCase(
        run=run,
        check=check,
        metadata={
            "profile": profile,
            "shape": list(shape),
            "groups": groups,
            "layout": layout,
            "accumulation_steps": accumulation_steps,
            "reference": (
                "independent tensor reshape/permute swizzle and exact source data pointer checks"
            ),
            "includes": "rowwise and columnwise scale preparation across a full GA4 interval",
            "excludes": "weight quantization and construction",
        },
        implementation={
            "cache_api_available": supports_cache,
            "device_noop_schedule": [0, 1, 1, 1] if supports_cache else None,
        },
    )
