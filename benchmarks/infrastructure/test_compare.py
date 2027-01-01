"""Evidence integrity and compatibility checks for benchmark comparisons."""

from copy import deepcopy
import json
import math
import statistics

import pytest

from compare import MEASUREMENT_CONTRACT, compare_artifacts, main


def metric(samples):
    """Create summaries from independent sample data for comparison fixtures."""
    median = statistics.median(samples)
    return {
        "samples_us": samples,
        "median_us": median,
        "mad_us": statistics.median(abs(value - median) for value in samples),
        "min_us": min(samples),
        "max_us": max(samples),
    }


@pytest.fixture
def artifact():
    """A complete artifact with distinct host and GPU measurement contracts."""
    return {
        "schema_version": 1,
        "measurement_contract": deepcopy(MEASUREMENT_CONTRACT),
        "run_status": "complete",
        "requested_results": [
            {"case": "micro.activation", "target": "gpu"},
            {"case": "macro.linear", "target": "cpu"},
        ],
        "environment": {
            "hostname": "node-1",
            "cpu_model": "Grace",
            "cpu_arch": "aarch64",
            "affinity": [0, 1],
            "python": "3.14.0",
            "torch": "2.10",
            "cuda": "13.0",
            "cudnn_runtime": "9.15",
            "cudnn_frontend": "1.31",
            "gpu": {"name": "GB200", "uuid": "GPU-1", "capability": [10, 0]},
            "gpu_configuration": "GPU-1, 580.0, 1000 W",
            "image": "pytorch:test",
            "image_digest": "sha256:image",
            "relevant_env": {"CUDA_DEVICE_MAX_CONNECTIONS": "1"},
            "benchmark_sha256": "benchmark-source",
            "te_revision": "baseline-sha",
        },
        "settings": {
            "samples": 3,
            "warmup": 3,
            "graph_calls": 32,
            "host_calls": 4,
            "seed": 0,
            "threads": 1,
        },
        "results": [
            {
                "case": {"name": "micro.activation", "level": "micro", "precision": "bf16"},
                "target": "gpu",
                "status": "ok",
                "metadata": {"shapes": [[16, 32]], "backend": "te"},
                "metrics": {"gpu_graph_us": metric([8.0, 10.0, 12.0])},
            },
            {
                "case": {"name": "macro.linear", "level": "macro", "precision": "bf16"},
                "target": "cpu",
                "status": "ok",
                "metadata": {"shapes": [[1, 16]], "backward": False},
                "metrics": {
                    name: metric([8.0, 10.0, 12.0])
                    for name in ("host_submit_us", "process_cpu_us", "completion_us", "drain_us")
                },
            },
        ],
    }


def test_compares_matching_metrics_and_allows_te_revision_change(artifact):
    candidate = deepcopy(artifact)
    candidate["environment"]["te_revision"] = "candidate-sha"
    candidate["environment"]["te_root"] = "/tmp/candidate"
    candidate["environment"]["binary_sha256"] = {"core": "new-core-hash"}
    candidate["environment"]["gpu_state"] = "new sampled clocks and temperature"
    candidate["results"][0]["metrics"]["gpu_graph_us"] = metric([4.0, 5.0, 6.0])
    candidate["results"][0]["diagnostics"] = {"profile": "different trace"}
    report = compare_artifacts(artifact, candidate)
    assert report["ok"]
    assert len(report["comparisons"]) == 5
    comparison = next(row for row in report["comparisons"] if row["metric"] == "gpu_graph_us")
    assert comparison["base_us"] == 10.0
    assert comparison["candidate_us"] == 5.0
    assert comparison["delta_us"] == -5.0
    assert comparison["change_percent"] == -50.0
    assert {entry["field"] for entry in report["informational_changes"]} == {
        "te_revision",
        "te_root",
        "binary_sha256",
        "gpu_state",
    }


@pytest.mark.parametrize("invalid", [math.nan, math.inf, -1.0, True, "1", 10**1000])
def test_rejects_corrupted_raw_samples(artifact, invalid):
    candidate = deepcopy(artifact)
    candidate["results"][0]["metrics"]["gpu_graph_us"]["samples_us"][0] = invalid
    report = compare_artifacts(artifact, candidate)
    assert not report["ok"]
    assert not report["comparisons"]
    assert any("samples_us" in problem for problem in report["incompatibilities"])


@pytest.mark.parametrize("field", ["median_us", "mad_us", "min_us", "max_us"])
def test_rejects_summaries_that_disagree_with_samples(artifact, field):
    candidate = deepcopy(artifact)
    candidate["results"][0]["metrics"]["gpu_graph_us"][field] = 99.0
    report = compare_artifacts(artifact, candidate)
    assert not report["ok"]
    assert any(field in problem for problem in report["incompatibilities"])


def test_rejects_duplicate_rows(artifact):
    candidate = deepcopy(artifact)
    candidate["results"].append(deepcopy(candidate["results"][0]))
    report = compare_artifacts(artifact, candidate)
    assert not report["ok"]
    assert any("duplicate result" in problem for problem in report["incompatibilities"])


def test_does_not_compare_gpu_metric_as_cpu_time(artifact):
    candidate = deepcopy(artifact)
    candidate["results"][0]["target"] = "cpu"
    report = compare_artifacts(artifact, candidate)
    assert not report["ok"]
    assert any("measurement method" in problem for problem in report["incompatibilities"])


def test_dependency_difference_requires_explicit_recorded_override(artifact):
    candidate = deepcopy(artifact)
    candidate["environment"]["cudnn_frontend"] = "custom-commit"
    rejected = compare_artifacts(artifact, candidate)
    assert not rejected["ok"]
    assert not rejected["comparisons"]
    allowed = compare_artifacts(artifact, candidate, ["cudnn_frontend"])
    assert allowed["ok"]
    assert allowed["environment_changes"] == [
        {
            "field": "cudnn_frontend",
            "baseline": "1.31",
            "candidate": "custom-commit",
            "allowed": True,
        }
    ]


def test_implementation_changes_preserve_strict_workload_checks(artifact):
    candidate = deepcopy(artifact)
    artifact["results"][0]["implementation"] = {"cache_api_available": False}
    candidate["results"][0]["implementation"] = {"cache_api_available": True}
    report = compare_artifacts(artifact, candidate)
    assert report["ok"]
    assert report["implementation_changes"] == [
        {
            "case": "micro.activation",
            "target": "gpu",
            "baseline": {"cache_api_available": False},
            "candidate": {"cache_api_available": True},
        }
    ]
    candidate["results"][0]["metadata"]["shapes"] = [[32, 32]]
    assert not compare_artifacts(artifact, candidate)["ok"]


def test_rejects_invalid_implementation_details(artifact):
    candidate = deepcopy(artifact)
    candidate["results"][0]["implementation"] = True
    assert not compare_artifacts(artifact, candidate)["ok"]


@pytest.mark.parametrize(
    "field", ["gpu", "cpu_model", "affinity", "benchmark_sha256", "gpu_configuration"]
)
def test_hardware_and_method_cannot_be_overridden(artifact, field):
    candidate = deepcopy(artifact)
    candidate["environment"][field] = "different"
    report = compare_artifacts(artifact, candidate, [field])
    assert not report["ok"]
    assert not report["comparisons"]


def test_zero_baseline_does_not_create_infinite_percentage(artifact):
    baseline = deepcopy(artifact)
    baseline["results"][0]["metrics"]["gpu_graph_us"] = metric([0.0, 0.0, 0.0])
    report = compare_artifacts(baseline, artifact)
    assert report["ok"]
    comparison = next(row for row in report["comparisons"] if row["target"] == "gpu")
    assert comparison["change_percent"] is None
    assert comparison["delta_us"] == 10.0
    json.dumps(report, allow_nan=False)


def test_extreme_finite_samples_do_not_create_infinite_percentage(artifact):
    baseline = deepcopy(artifact)
    candidate = deepcopy(artifact)
    baseline["results"][0]["metrics"]["gpu_graph_us"] = metric([1e-308] * 3)
    candidate["results"][0]["metrics"]["gpu_graph_us"] = metric([1e308] * 3)
    report = compare_artifacts(baseline, candidate)
    assert report["ok"]
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("status", ["missing", "skipped", "error"])
def test_missing_or_failed_measurements_cannot_pass(artifact, status):
    candidate = deepcopy(artifact)
    if status == "missing":
        candidate["results"].pop(0)
    else:
        candidate["results"][0]["status"] = status
        candidate["results"][0]["reason"] = "unavailable hardware"
        candidate["results"][0].pop("metrics")
    report = compare_artifacts(artifact, candidate)
    assert not report["ok"]
    if status == "missing":
        assert any("requested result missing" in problem for problem in report["incompatibilities"])
    else:
        assert report["unavailable"][0]["candidate_status"] == status


def test_changed_shapes_cannot_be_waived_by_dependency_override(artifact):
    candidate = deepcopy(artifact)
    candidate["results"][0]["metadata"]["shapes"] = [[32, 32]]
    report = compare_artifacts(artifact, candidate, ["cudnn_frontend"])
    assert not report["ok"]
    assert any("workload metadata" in problem for problem in report["incompatibilities"])


def test_changed_measurement_settings_fail(artifact):
    candidate = deepcopy(artifact)
    candidate["settings"]["host_calls"] = 16
    report = compare_artifacts(artifact, candidate)
    assert not report["ok"]
    assert not report["comparisons"]


def test_measurement_contract_cannot_be_missing_or_changed(artifact):
    candidate = deepcopy(artifact)
    candidate.pop("measurement_contract")
    assert not compare_artifacts(artifact, candidate)["ok"]
    candidate["measurement_contract"] = {"gpu": "host wall time"}
    report = compare_artifacts(artifact, candidate)
    assert not report["ok"]
    assert not report["comparisons"]


def test_optional_dependency_manifest_addition_requires_override(artifact):
    candidate = deepcopy(artifact)
    candidate["environment"]["dependency_manifest"] = {"runtime_commit": "custom"}
    assert not compare_artifacts(artifact, candidate)["ok"]
    report = compare_artifacts(artifact, candidate, ["dependency_manifest"])
    assert report["ok"]
    assert report["environment_changes"][0]["allowed"]


@pytest.mark.parametrize("status", [None, "running", "error"])
def test_identical_interrupted_prefixes_cannot_pass(artifact, status):
    incomplete = deepcopy(artifact)
    incomplete["results"].pop()
    incomplete["requested_results"].pop()
    incomplete["run_status"] = status
    report = compare_artifacts(incomplete, deepcopy(incomplete))
    assert not report["ok"]
    assert not report["comparisons"]
    assert any("run_status" in problem for problem in report["incompatibilities"])


@pytest.mark.parametrize("mode", ["empty", "duplicate", "additional", "missing"])
def test_requested_manifest_must_match_exactly(artifact, mode):
    candidate = deepcopy(artifact)
    if mode == "empty":
        candidate["requested_results"] = []
    elif mode == "duplicate":
        candidate["requested_results"].append(deepcopy(candidate["requested_results"][0]))
    elif mode == "additional":
        candidate["requested_results"].append({"case": "new.case", "target": "gpu"})
    else:
        candidate.pop("requested_results")
    report = compare_artifacts(artifact, candidate)
    assert not report["ok"]
    assert not report["comparisons"]


@pytest.mark.parametrize(
    "field", ["hostname", "cpu_model", "image", "image_digest", "gpu_configuration"]
)
@pytest.mark.parametrize("value", [None, "", "unrecorded", "unavailable"])
def test_unknown_matching_environment_identity_cannot_pass(artifact, field, value):
    artifact["environment"][field] = value
    report = compare_artifacts(artifact, deepcopy(artifact))
    assert not report["ok"]
    assert any("identity is unknown" in problem for problem in report["incompatibilities"])


def test_unknown_gpu_uuid_cannot_pass(artifact):
    artifact["environment"]["gpu"]["uuid"] = "unavailable"
    report = compare_artifacts(artifact, deepcopy(artifact))
    assert not report["ok"]
    assert not report["comparisons"]


def test_cli_fails_incomplete_evidence_and_emits_json(artifact, tmp_path, capsys):
    baseline_path = tmp_path / "baseline.json"
    candidate_path = tmp_path / "candidate.json"
    baseline_path.write_text(json.dumps(artifact), encoding="utf-8")
    candidate = deepcopy(artifact)
    candidate["results"].pop()
    candidate_path.write_text(json.dumps(candidate), encoding="utf-8")
    assert main([str(baseline_path), str(candidate_path)]) == 1
    assert not json.loads(capsys.readouterr().out)["ok"]


@pytest.mark.parametrize("text", ['{"schema_version": NaN}', '{"results": [], "results": []}'])
def test_cli_rejects_nonfinite_json_and_duplicate_keys(text, tmp_path, capsys):
    path = tmp_path / "corrupted.json"
    path.write_text(text, encoding="utf-8")
    assert main([str(path), str(path)]) == 2
    assert "error" in json.loads(capsys.readouterr().out)


@pytest.mark.parametrize("disabled", (None, "0"))
def test_public_frontend_switch_preserves_other_environment_checks(artifact, disabled):
    key = "NVTE_PYTORCH_CPP"
    candidate = deepcopy(artifact)
    if disabled is not None:
        artifact["environment"]["relevant_env"][key] = disabled
    candidate["environment"]["relevant_env"][key] = "1"
    for payload, frontend in ((artifact, "python"), (candidate, "cpp")):
        for row in payload["results"]:
            row["implementation"] = {"frontend": frontend, "api": "transformer_engine.pytorch"}
    report = compare_artifacts(artifact, candidate)
    assert report["ok"]
    assert report["informational_changes"] == [
        {"field": f"relevant_env.{key}", "baseline": disabled, "candidate": "1"}
    ]
    assert compare_artifacts(candidate, artifact)["ok"]
    row = candidate["results"][0]["implementation"]
    row["frontend"] = "python"
    assert not compare_artifacts(artifact, candidate)["ok"]
    row["frontend"] = "cpp"
    row["api"] = "transformer_engine.pytorch.cpp"
    assert not compare_artifacts(artifact, candidate)["ok"]
    row["api"] = "transformer_engine.pytorch"
    candidate["environment"]["relevant_env"]["OMP_NUM_THREADS"] = "2"
    assert not compare_artifacts(artifact, candidate)["ok"]
