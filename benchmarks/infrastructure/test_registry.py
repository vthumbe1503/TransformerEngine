"""Catch ambiguous benchmark IDs and source selection that hides coverage gaps."""

import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from cases import CASES, select_cases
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
                    f"{direction}.{precision}" in names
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
