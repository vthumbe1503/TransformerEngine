"""Catch ambiguous benchmark IDs and source selection that hides coverage gaps."""

import json
from pathlib import Path
import subprocess
import sys

import pytest

from cases import CASES, select_cases
from run import check_coverage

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


def test_weight_caching_selects_fused_grouped_and_swizzle_paths():
    selected = select_cases(changed=("transformer_engine/pytorch/ops/op.py",))
    names = {case.name for case in selected}
    assert "macro.sequential_weight_cache_mlp_discrete.fwd_bwd.mxfp8" in names
    assert "macro.sequential_weight_cache_mlp_packed.fwd_bwd.mxfp8_primary" in names
    assert "micro.weight_swizzle_discrete_ptrs.fwd.mxfp8" in names
    assert "micro.weight_swizzle_compact.fwd.mxfp8" in names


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
