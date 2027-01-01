"""Catch ambiguous benchmark IDs and source selection that hides coverage gaps."""

import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from cases import CASES, case_targets, prepare_case, select_cases
from protocol import UnsupportedCase
from micro_cases import _quantizer
from run import check_coverage
from weight_cache_cases import _MODULE_TABLE_SHAPES

DIRECTORY = Path(__file__).resolve().parent
ROOT = DIRECTORY.parents[1]


def test_unique_cases_and_existing_correctness_anchors():
    assert len({case.name for case in CASES}) == len(CASES)
    for case in CASES:
        assert case.correctness
        for path in case.correctness:
            assert (ROOT / path).is_file(), (case.name, path)


def test_selection_rejects_partially_unmapped_changes():
    with pytest.raises(ValueError, match="missing_kernel"):
        select_cases(
            changed=(
                "transformer_engine/common/activation/gelu.cu",
                "transformer_engine/common/missing_kernel.cu",
            )
        )


def test_source_inventory_selects_actual_quantization_family():
    selected = select_cases(
        level="micro", changed=("transformer_engine/common/cast/mxfp8/quantize_mxfp8.cuh",)
    )
    assert any(case.name == "micro.quantize.fwd.mxfp8" for case in selected)
    assert all(case.level == "micro" for case in selected)


@pytest.mark.parametrize(
    "source",
    (
        "transformer_engine/pytorch/tensor/mxfp8_tensor.py",
        "transformer_engine/pytorch/csrc/quantizer.cpp",
    ),
)
def test_mxfp8_allocation_selects_partial_outer_micro_and_macro_cases(source):
    names = {case.name for case in select_cases(changed=(source,))}
    assert {
        "micro.quantize_allocating_partial.fwd.mxfp8",
        "micro.quantize_preallocated_partial.fwd.mxfp8",
        "micro.dequantize_partial.fwd.mxfp8",
        "macro.module_linear_partial.fwd_bwd.mxfp8_primary",
        "macro.sequential_weight_cache_linear_partial.fwd_bwd.mxfp8_primary",
    }.issubset(names)


@pytest.mark.parametrize("modern_dtype", (False, True))
def test_mxfp8_quantizer_supports_public_and_legacy_dtype_exports(modern_dtype):
    dtype = SimpleNamespace(kFloat8E4M3=object())
    te = SimpleNamespace(
        is_fp8_available=lambda **kwargs: (True, ""),
        is_mxfp8_available=lambda **kwargs: (True, ""),
        is_fp8_block_scaling_available=lambda **kwargs: (True, ""),
        is_nvfp4_available=lambda **kwargs: (True, ""),
        MXFP8Quantizer=lambda fp8_dtype, **kwargs: (fp8_dtype, kwargs),
    )
    tex = SimpleNamespace(DType=object() if modern_dtype else dtype)
    if modern_dtype:
        te.DType = dtype
    actual_dtype, options = _quantizer(None, te, tex, "mxfp8")
    assert actual_dtype is dtype.kFloat8E4M3
    assert options == {"rowwise": True, "columnwise": True}


def test_inventory_detects_new_kernel_file(tmp_path):
    source = tmp_path / "transformer_engine/common/new/kernel.cu"
    source.parent.mkdir(parents=True)
    source.write_text("kernel")
    catalog = {
        "source_inventory": [],
        "source_inventory_paths": {"roots": ["transformer_engine/common"], "suffixes": [".cu"]},
    }
    assert check_coverage(tmp_path, catalog)["unmapped"] == [
        "transformer_engine/common/new/kernel.cu"
    ]


def test_catalog_and_registry_agree():
    catalog = json.loads((DIRECTORY / "coverage.json").read_text())
    registered = {case.name: case.family for case in CASES}
    declared = {entry["name"]: entry["family"] for entry in catalog["implemented_cases"]}
    assert registered == declared
    checked = check_coverage(ROOT, catalog)
    assert not checked["unmapped"]
    assert not checked["stale"]


def test_discovery_does_not_import_gpu_libraries():
    script = "import cases, sys; assert 'torch' not in sys.modules; assert cases.CASES"
    subprocess.run([sys.executable, "-c", script], cwd=DIRECTORY, check=True)


@pytest.mark.parametrize(
    "source",
    (
        "transformer_engine/pytorch/ops/op.py",
        "transformer_engine/pytorch/tensor/utils.py",
    ),
)
def test_weight_caching_selects_fused_grouped_and_swizzle_paths(source):
    selected = select_cases(changed=(source,))
    names = {case.name for case in selected}
    assert "macro.sequential_weight_cache_mlp_discrete.fwd_bwd.mxfp8" in names
    assert "macro.sequential_weight_cache_mlp_packed.fwd_bwd.mxfp8_primary" in names
    assert "micro.weight_swizzle_discrete_ptrs.fwd.mxfp8" in names
    assert "micro.weight_swizzle_compact.fwd.mxfp8" in names
    assert "micro.weight_swizzle_grouped.fwd.nvfp4" in names
    assert "macro.sequential_weight_cache_linear.fwd_bwd.nvfp4_primary" in names
    assert "macro.module_linear.fwd_bwd.nvfp4_primary" in names
    assert "macro.module_linear.fwd_bwd.mxfp8_primary" in names
    assert "macro.module_grouped_linear_split.fwd_bwd.mxfp8_primary" in names
    for layout in ("discrete", "packed"):
        assert f"macro.module_grouped_linear_{layout}.fwd_bwd.mxfp8_primary" in names
        for scaling in ("1d", "2d"):
            assert f"macro.module_grouped_linear_{layout}.fwd_bwd.nvfp4_{scaling}_primary" in names


def test_module_primary_cache_table_covers_large_linear_and_all_grouped_layouts():
    selected = select_cases(patterns=("macro.module_*.fwd_bwd.mxfp8_primary.*",))
    assert {case.name for case in selected} == set(_MODULE_TABLE_SHAPES)
    assert len(selected) == 8
    for tokens in (1024, 8192):
        assert _MODULE_TABLE_SHAPES[
            f"macro.module_linear.fwd_bwd.mxfp8_primary.m{tokens}_k8192_n8192"
        ] == (tokens, 8192, 8192, 1)
        for layout in ("split", "discrete", "packed"):
            assert _MODULE_TABLE_SHAPES[
                f"macro.module_grouped_linear_{layout}.fwd_bwd.mxfp8_primary."
                f"g8_m{tokens}_k7168_n4096"
            ] == (tokens, 7168, 4096, 8)


@pytest.mark.parametrize("direction", ("fwd", "fwd_bwd"))
@pytest.mark.parametrize("precision", ("nvfp4_rht", "nvfp4_rht_primary"))
def test_nvfp4_rht_cache_covers_only_supported_discrete_grouped_mlp(direction, precision):
    selected = select_cases(
        level="macro",
        changed=(
            "transformer_engine/common/hadamard_transform/graph_safe_group_hadamard_transform.cu",
        ),
    )
    names = {case.name for case in selected}
    assert f"macro.sequential_weight_cache_mlp_discrete.{direction}.{precision}" in names
    assert f"macro.sequential_weight_cache_mlp_packed.{direction}.{precision}" not in names


@pytest.mark.parametrize(
    "source",
    (
        "transformer_engine/pytorch/csrc/extensions/cast.cpp",
        "transformer_engine/common/cast/nvfp4/group_quantize_transpose_nvfp4.cuh",
        "transformer_engine/common/hadamard_transform/graph_safe_group_hadamard_transform.cu",
        (
            "transformer_engine/common/hadamard_transform/"
            "graph_safe_group_row_cast_col_hadamard_transform_cast_fusion.cu"
        ),
        "transformer_engine/common/include/transformer_engine/hadamard_transform.h",
        "transformer_engine/common/include/transformer_engine/utils.h",
        "transformer_engine/common/util/utils.cu",
    ),
)
def test_native_weight_preparation_selects_row_scaled_nvfp4_grouped_cache(source):
    selected = select_cases(level="macro", changed=(source,))
    names = {case.name for case in selected}
    for parameter_layout in ("discrete", "packed"):
        for direction in ("fwd", "fwd_bwd"):
            for precision in ("nvfp4_row", "nvfp4_row_primary"):
                assert (
                    f"macro.sequential_weight_cache_grouped_{parameter_layout}."
                    f"{direction}.{precision}"
                    in names
                )


def test_grouped_linear_shared_path_selects_module_op_and_native_dispatch():
    selected = select_cases(changed=("transformer_engine/pytorch/_grouped_linear.py",))
    names = {case.name for case in selected}
    assert "macro.module_grouped_linear_graph_safe.fwd_bwd.bf16" in names
    assert "macro.module_grouped_linear_packed.fwd_bwd.bf16" in names
    assert "macro.sequential_weight_cache_grouped_packed.fwd_bwd.bf16" in names
    for parameter_layout in ("discrete", "packed"):
        assert f"macro.module_grouped_linear_{parameter_layout}.fwd_bwd.mxfp8" in names
        assert f"macro.sequential_weight_cache_grouped_{parameter_layout}.fwd_bwd.mxfp8" in names
        for precision in ("bf16", "mxfp8"):
            for direction in ("fwd", "dgrad", "wgrad"):
                assert f"micro.grouped_gemm_{parameter_layout}.{direction}.{precision}" in names


def test_paired_frontends_select_the_same_dense_calls():
    python_cases = select_cases(frontend="python")
    assert python_cases == select_cases(frontend="cpp")
    assert {case.name for case in python_cases} == {
        f"{operation}.{direction}.bf16"
        for operation in (
            "micro.op_gelu",
            "micro.op_swiglu",
            "micro.op_linear",
            "micro.op_batched_linear",
            "micro.op_batched_linear_inner",
            "micro.op_layernorm",
            "micro.op_rmsnorm",
            "macro.module_linear",
            "macro.module_linear_split_autocast",
            "macro.module_grouped_linear",
            "macro.module_fp8_padding",
            "macro.module_fp8_unpadding",
            "macro.module_dot_product_attention",
            "macro.module_multihead_attention",
            "macro.module_transformer_layer",
            "macro.sequential_grouped_swiglu_host",
            "macro.module_layernorm",
            "macro.module_rmsnorm",
            "macro.module_layernorm_linear",
            "macro.module_layernorm_mlp",
            "macro.sequential_linear",
            "macro.sequential_mlp",
            "macro.sequential_layernorm_mlp",
        )
        for direction in ("fwd", "fwd_bwd")
    }
    with pytest.raises(ValueError, match="No cases matched"):
        select_cases(frontend="cpp", patterns=("macro.module_grouped_linear_graph_safe.*",))


def test_native_sources_select_matching_ops_and_modules():
    grouped = select_cases(changed=("transformer_engine/pytorch/csrc/extensions/cpp_grouped.cpp",))
    assert {case.name.split(".")[1] for case in grouped} == {
        "module_grouped_linear",
        "sequential_grouped_swiglu_host",
        "module_fp8_padding",
        "module_fp8_unpadding",
        "op_batched_linear",
        "op_batched_linear_inner",
    }
    ops = select_cases(changed=("transformer_engine/pytorch/cpp/ops.py",))
    assert {case.family for case in ops} == {"pytorch_op", "macro_sequential"}
    assert select_cases(changed=("transformer_engine/pytorch/cpp/_common.py",)) == select_cases(
        frontend="cpp"
    )


@pytest.mark.parametrize("frontend,aliases", (("python", False), ("cpp", False), ("cpp", True)))
def test_frontend_guard_spans_entire_measurement(monkeypatch, tmp_path, frontend, aliases):
    from contextlib import contextmanager

    import run

    events = []

    @contextmanager
    def require_native():
        events.append("enter")
        try:
            yield
        finally:
            events.append("exit")

    def measure_cases(args, selected, targets, payload, torch, api=None):
        events.append(api)
        return 0

    torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: True),
        set_num_threads=lambda _: None,
        set_num_interop_threads=lambda _: None,
    )
    cpp = SimpleNamespace(
        require_native=require_native, Linear=object(), ops=SimpleNamespace(Sequential=object())
    )
    te = SimpleNamespace(
        cpp=cpp,
        Linear=cpp.Linear if aliases else object(),
        ops=cpp.ops if aliases else SimpleNamespace(Sequential=object()),
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformer_engine", SimpleNamespace(pytorch=te))
    monkeypatch.setitem(sys.modules, "transformer_engine.pytorch", te)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(
        sys, "argv", ["run.py", "--frontend", frontend, "--output", str(tmp_path / "result.json")]
    )
    monkeypatch.setattr(run, "environment", lambda *args: {})
    monkeypatch.setattr(run, "measure_cases", measure_cases)
    assert run.main() == 0
    expected = te if aliases else cpp
    assert len(events) == (3 if frontend == "cpp" else 1)
    if frontend == "cpp":
        assert events[0] == "enter" and events[1] is expected and events[2] == "exit"
    else:
        assert events == [None]


@pytest.mark.parametrize("frontend", ("python", None))
def test_active_aliases_cannot_be_labeled_python(frontend):
    from run import _resolve_frontend

    cpp = SimpleNamespace(Linear=object(), ops=SimpleNamespace(Sequential=object()))
    te = SimpleNamespace(Linear=cpp.Linear, ops=cpp.ops, cpp=cpp)
    with pytest.raises(ValueError, match="NVTE_PYTORCH_CPP"):
        _resolve_frontend(te, frontend)
    assert _resolve_frontend(SimpleNamespace(), frontend) is None


@pytest.mark.parametrize("frontend", ("python", "cpp"))
def test_inconsistent_aliases_are_rejected(frontend):
    from run import _resolve_frontend

    cpp = SimpleNamespace(
        Linear=object(), ops=SimpleNamespace(Sequential=object()), require_native=object()
    )
    te = SimpleNamespace(Linear=cpp.Linear, ops=SimpleNamespace(Sequential=object()), cpp=cpp)
    with pytest.raises(ValueError, match="Inconsistent"):
        _resolve_frontend(te, frontend)


@pytest.mark.parametrize("frontend", ("python", "cpp"))
def test_host_splits_exclude_only_grouped_sequential_graphs(frontend):
    selected = select_cases(frontend=frontend)
    targets = ("cpu", "gpu")
    assert len(selected) == 46
    assert sum("gpu" in case_targets(case, targets) for case in selected) == 44
    host_only = {case.name for case in selected if case_targets(case, targets) == ("cpu",)}
    assert host_only == {
        f"macro.sequential_grouped_swiglu_host.{direction}.bf16" for direction in ("fwd", "fwd_bwd")
    }
    for case in selected:
        assert case_targets(case, ("cpu",)) == ("cpu",)
        assert case_targets(case, ("gpu",)) == (() if case.name in host_only else ("gpu",))


def test_dense_attention_source_mapping():
    def select(source):
        return {case.name.split(".")[1] for case in select_cases(frontend="cpp", changed=(source,))}

    dense = {"module_multihead_attention", "module_transformer_layer"}
    assert select("transformer_engine/pytorch/cpp/transformer.py") == {"module_transformer_layer"}
    assert select("transformer_engine/pytorch/attention/multi_head_attention.py") == dense
    for suffix in ("cpp", "h"):
        assert select(
            f"transformer_engine/pytorch/csrc/extensions/cpp_attention.{suffix}"
        ) == dense | {"module_dot_product_attention"}
    assert dense <= select("transformer_engine/pytorch/csrc/extensions/cpp_linear.cpp")


@pytest.mark.parametrize(
    "case",
    (
        "module_multihead_attention",
        "module_transformer_layer",
        "sequential_grouped_swiglu_host",
        "module_linear_split_autocast",
    ),
)
def test_new_paired_cases_skip_missing_api_without_allocating(monkeypatch, case):
    api = SimpleNamespace(ops=SimpleNamespace())
    cuda = SimpleNamespace(is_available=lambda: True, is_bf16_supported=lambda **_: True)
    nn = SimpleNamespace(functional=SimpleNamespace())
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda, nn=nn))
    monkeypatch.setitem(sys.modules, "torch.nn", nn)
    monkeypatch.setitem(sys.modules, "torch.nn.functional", nn.functional)
    monkeypatch.setitem(sys.modules, "transformer_engine", SimpleNamespace(pytorch=api))
    monkeypatch.setitem(sys.modules, "transformer_engine.pytorch", api)
    (spec,) = select_cases(frontend="cpp", patterns=(f"macro.{case}.fwd.bf16",))
    with pytest.raises(UnsupportedCase, match="revision"):
        prepare_case(spec, "cpu", api)


@pytest.mark.parametrize("frontend", ("python", "cpp"))
def test_split_autocast_maps_shared_parameters_and_native_gemm(frontend):
    for path in (
        "transformer_engine/pytorch/module/_common.py",
        "transformer_engine/pytorch/module/linear.py",
        "transformer_engine/pytorch/csrc/extensions/cpp_linear.cpp",
    ):
        selected = select_cases(
            patterns=("macro.module_linear_split_autocast.*",),
            changed=(path,),
            frontend=frontend,
        )
        assert {case.direction for case in selected} == {"fwd", "fwd_bwd"}
        assert all(case_targets(case, ("cpu", "gpu")) == ("cpu", "gpu") for case in selected)
