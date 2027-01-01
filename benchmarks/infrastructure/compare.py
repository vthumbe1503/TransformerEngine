"""Compare compatible benchmark artifacts without treating missing evidence as a pass."""

import argparse
import json
import math
from pathlib import Path
import statistics
import sys

ENVIRONMENT_FIELDS = {
    "hostname",
    "cpu_model",
    "cpu_arch",
    "affinity",
    "python",
    "torch",
    "cuda",
    "cudnn_runtime",
    "cudnn_frontend",
    "gpu",
    "gpu_configuration",
    "image",
    "image_digest",
    "relevant_env",
    "benchmark_sha256",
}
OVERRIDABLE_ENVIRONMENT_FIELDS = {
    "python",
    "torch",
    "cuda",
    "cudnn_runtime",
    "cudnn_frontend",
    "image",
    "image_digest",
    "relevant_env",
    "dependency_manifest",
    "loaded_cudnn_libraries",
}
INFORMATIONAL_ENVIRONMENT_FIELDS = {
    "te",
    "te_revision",
    "te_sha",
    "te_build_sha256",
    "te_source_sha256",
    "te_root",
    "te_status",
    "te_diff_sha256",
    "untracked_source_sha256",
    "imports",
    "binary_sha256",
    "benchmark_git_sha",
    "scheduler",
    "gpu_state",
}
SETTING_FIELDS = {"samples", "warmup", "graph_calls", "host_calls", "seed", "threads"}
MEASUREMENT_CONTRACT = {
    "gpu": "cuda_graph_external_events_inside_capture_v1",
    "cpu": "eager_bounded_submit_and_separate_completion_v1",
    "statistics": "distribution of batch means; microseconds per invocation",
}
TARGET_METRICS = {
    "gpu": {"gpu_graph_us"},
    "cpu": {"host_submit_us", "process_cpu_us", "completion_us", "drain_us"},
}
UNKNOWN_IDENTITIES = {"", "unknown", "unavailable", "unrecorded", "none", "null", "n/a"}


def _known_identity(value):
    return isinstance(value, str) and value.strip().lower() not in UNKNOWN_IDENTITIES


def _finite_nonnegative(value):
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value) and value >= 0
    except OverflowError:
        return False


def _validate_metric(metric, expected_samples, label, problems):
    if not isinstance(metric, dict):
        problems.append(f"{label}: metric must be an object")
        return
    samples = metric.get("samples_us")
    if (
        not isinstance(samples, list)
        or not samples
        or any(not _finite_nonnegative(value) for value in samples)
    ):
        problems.append(f"{label}: samples_us must contain finite nonnegative numbers")
        return
    if len(samples) != expected_samples:
        problems.append(f"{label}: sample count differs from settings.samples")
    median = statistics.median(samples)
    summaries = {
        "median_us": median,
        "mad_us": statistics.median(abs(value - median) for value in samples),
        "min_us": min(samples),
        "max_us": max(samples),
    }
    for field, expected in summaries.items():
        value = metric.get(field)
        if not _finite_nonnegative(value):
            problems.append(f"{label}: {field} must be finite and nonnegative")
        elif not math.isclose(value, expected, rel_tol=1e-9, abs_tol=1e-12):
            problems.append(f"{label}: {field} does not match samples_us")


def _validate_artifact(artifact, label):
    problems = []
    rows = {}
    if not isinstance(artifact, dict):
        return rows, [f"{label}: artifact must be an object"]
    if type(artifact.get("schema_version")) is not int or artifact["schema_version"] != 1:
        problems.append(f"{label}: unsupported schema_version (expected 1)")
    if artifact.get("measurement_contract") != MEASUREMENT_CONTRACT:
        problems.append(f"{label}: missing or unsupported measurement_contract")
    if artifact.get("run_status") != "complete":
        problems.append(f"{label}: run_status must be complete")
    requested_results = artifact.get("requested_results")
    requested = set()
    if not isinstance(requested_results, list) or not requested_results:
        problems.append(f"{label}: requested_results must be a nonempty list")
    else:
        for index, request in enumerate(requested_results):
            location = f"{label}: requested_results[{index}]"
            if not isinstance(request, dict):
                problems.append(f"{location}: request must be an object")
                continue
            name, target = request.get("case"), request.get("target")
            if not isinstance(name, str) or not name:
                problems.append(f"{location}: case must be a nonempty name")
                continue
            if not isinstance(target, str) or target not in TARGET_METRICS:
                problems.append(f"{location}: target must be cpu or gpu")
                continue
            key = (name, target)
            if key in requested:
                problems.append(f"{location}: duplicate request for {name} / {target}")
            requested.add(key)
    environment = artifact.get("environment")
    if not isinstance(environment, dict):
        problems.append(f"{label}: environment must be an object")
    else:
        for field in sorted(ENVIRONMENT_FIELDS - environment.keys()):
            problems.append(f"{label}: missing environment.{field}")
        if not environment.get("benchmark_sha256"):
            problems.append(f"{label}: benchmark_sha256 must identify the benchmark source")
        for field in ("hostname", "cpu_model", "image", "image_digest", "gpu_configuration"):
            if not _known_identity(environment.get(field)):
                problems.append(f"{label}: environment.{field} identity is unknown")
        gpu = environment.get("gpu")
        if not isinstance(gpu, dict) or not {"name", "uuid", "capability"} <= gpu.keys():
            problems.append(f"{label}: gpu identity requires name, uuid, and capability")
        elif not _known_identity(gpu["name"]) or not _known_identity(gpu["uuid"]):
            problems.append(f"{label}: GPU name and uuid identities must be known")
    settings = artifact.get("settings")
    if not isinstance(settings, dict):
        problems.append(f"{label}: settings must be an object")
        settings = {}
    for field in sorted(SETTING_FIELDS):
        value = settings.get(field)
        minimum = 0 if field in {"warmup", "seed"} else 1
        if type(value) is not int or value < minimum:
            problems.append(f"{label}: settings.{field} must be an integer >= {minimum}")
    results = artifact.get("results")
    if not isinstance(results, list) or not results:
        problems.append(f"{label}: results must be a nonempty list")
        return rows, problems
    for index, row in enumerate(results):
        location = f"{label}: results[{index}]"
        if not isinstance(row, dict):
            problems.append(f"{location}: result must be an object")
            continue
        case = row.get("case")
        if not isinstance(case, dict) or not isinstance(case.get("name"), str) or not case["name"]:
            problems.append(f"{location}: case.name must be a nonempty string")
            continue
        target = row.get("target")
        if not isinstance(target, str) or target not in TARGET_METRICS:
            problems.append(f"{location}: target must be cpu or gpu")
            continue
        key = (case["name"], target)
        if key in rows:
            problems.append(f"{location}: duplicate result for {key[0]} / {target}")
            continue
        rows[key] = row
        status = row.get("status")
        if not isinstance(status, str) or status not in {"ok", "skipped", "error"}:
            problems.append(f"{location}: status must be ok, skipped, or error")
            continue
        if status != "ok":
            continue
        if not isinstance(row.get("metadata"), dict):
            problems.append(f"{location}: successful results require workload metadata")
        if not isinstance(row.get("implementation", {}), dict):
            problems.append(f"{location}: implementation details must be an object")
        metrics = row.get("metrics")
        if not isinstance(metrics, dict) or set(metrics) != TARGET_METRICS[target]:
            problems.append(f"{location}: metrics do not match the {target} measurement method")
            continue
        for metric_name, metric in metrics.items():
            _validate_metric(metric, settings.get("samples"), f"{location}.{metric_name}", problems)
    for name, target in sorted(requested - rows.keys()):
        problems.append(f"{label}: requested result missing for {name} / {target}")
    for name, target in sorted(rows.keys() - requested):
        problems.append(f"{label}: result was not requested for {name} / {target}")
    return rows, problems


def _paired_frontend_switch(left_env, right_env, left_rows, right_rows):
    """Only the frontend selector may differ in otherwise identical environments."""
    if not isinstance(left_env, dict) or not isinstance(right_env, dict):
        return False
    key = "NVTE_PYTORCH_CPP"
    if {k: v for k, v in left_env.items() if k != key} != {
        k: v for k, v in right_env.items() if k != key
    }:
        return False
    for env, rows in ((left_env, left_rows), (right_env, right_rows)):
        if env.get(key, "0") not in ("0", "1"):
            return False
        expected = "cpp" if env.get(key) == "1" else "python"
        for row in rows.values():
            actual = row.get("implementation", {})
            if (
                row["status"] != "ok"
                or actual.get("frontend") != expected
                or actual.get("api") != "transformer_engine.pytorch"
            ):
                return False
    return left_env.get(key, "0") != right_env.get(key, "0")


def compare_artifacts(baseline, candidate, allow_environment_changes=()):
    """Return JSON-ready comparisons, retaining every compatibility or evidence failure."""
    allowed = set(allow_environment_changes)
    baseline_rows, baseline_problems = _validate_artifact(baseline, "baseline")
    candidate_rows, candidate_problems = _validate_artifact(candidate, "candidate")
    report = {
        "schema_version": 1,
        "ok": False,
        "allowed_environment_changes": sorted(allowed),
        "environment_changes": [],
        "informational_changes": [],
        "implementation_changes": [],
        "incompatibilities": baseline_problems + candidate_problems,
        "unavailable": [],
        "comparisons": [],
    }
    problems = report["incompatibilities"]
    for field in sorted(allowed - OVERRIDABLE_ENVIRONMENT_FIELDS):
        problems.append(f"environment.{field} cannot be overridden")
    if baseline_problems or candidate_problems:
        return report
    baseline_environment = baseline["environment"]
    candidate_environment = candidate["environment"]
    for field in sorted(allowed):
        if field not in baseline_environment and field not in candidate_environment:
            problems.append(f"environment.{field} override does not identify a field in either run")
    for field in sorted(baseline_environment.keys() | candidate_environment.keys()):
        baseline_value = baseline_environment.get(field)
        candidate_value = candidate_environment.get(field)
        if (
            field in baseline_environment
            and field in candidate_environment
            and baseline_value == candidate_value
        ):
            continue
        if field == "relevant_env" and _paired_frontend_switch(
            baseline_value, candidate_value, baseline_rows, candidate_rows
        ):
            report["informational_changes"].append(
                {
                    "field": "relevant_env.NVTE_PYTORCH_CPP",
                    "baseline": baseline_value.get("NVTE_PYTORCH_CPP"),
                    "candidate": candidate_value.get("NVTE_PYTORCH_CPP"),
                }
            )
            continue
        if field in INFORMATIONAL_ENVIRONMENT_FIELDS:
            report["informational_changes"].append(
                {"field": field, "baseline": baseline_value, "candidate": candidate_value}
            )
            continue
        is_allowed = field in allowed and field in OVERRIDABLE_ENVIRONMENT_FIELDS
        report["environment_changes"].append(
            {
                "field": field,
                "baseline": baseline_value,
                "candidate": candidate_value,
                "allowed": is_allowed,
            }
        )
        if not is_allowed:
            problems.append(f"environment.{field} differs")
    if baseline["settings"] != candidate["settings"]:
        problems.append("measurement settings differ")
    global_compatible = not problems
    for key in sorted(baseline_rows.keys() | candidate_rows.keys()):
        baseline_row = baseline_rows.get(key)
        candidate_row = candidate_rows.get(key)
        baseline_status = baseline_row["status"] if baseline_row else "missing"
        candidate_status = candidate_row["status"] if candidate_row else "missing"
        if baseline_status != "ok" or candidate_status != "ok":
            report["unavailable"].append(
                {
                    "case": key[0],
                    "target": key[1],
                    "baseline_status": baseline_status,
                    "candidate_status": candidate_status,
                    "baseline_reason": baseline_row.get("reason") if baseline_row else None,
                    "candidate_reason": candidate_row.get("reason") if candidate_row else None,
                }
            )
            continue
        if baseline_row["case"] != candidate_row["case"]:
            problems.append(f"{key[0]} / {key[1]}: case definition differs")
            continue
        if baseline_row["metadata"] != candidate_row["metadata"]:
            problems.append(f"{key[0]} / {key[1]}: workload metadata differs")
            continue
        if baseline_row.get("implementation", {}) != candidate_row.get("implementation", {}):
            report["implementation_changes"].append(
                {
                    "case": key[0],
                    "target": key[1],
                    "baseline": baseline_row.get("implementation", {}),
                    "candidate": candidate_row.get("implementation", {}),
                }
            )
        if not global_compatible:
            continue
        for metric in sorted(TARGET_METRICS[key[1]]):
            baseline_us = baseline_row["metrics"][metric]["median_us"]
            candidate_us = candidate_row["metrics"][metric]["median_us"]
            delta_us = candidate_us - baseline_us
            change_percent = delta_us / baseline_us * 100.0 if baseline_us else None
            if change_percent is not None and not math.isfinite(change_percent):
                change_percent = None
            report["comparisons"].append(
                {
                    "case": key[0],
                    "target": key[1],
                    "metric": metric,
                    "base_us": baseline_us,
                    "candidate_us": candidate_us,
                    "delta_us": delta_us,
                    "change_percent": change_percent,
                }
            )
    report["ok"] = not problems and not report["unavailable"] and bool(report["comparisons"])
    return report


def _reject_nonfinite(value):
    raise ValueError(f"Nonfinite JSON number: {value}")


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def main(argv=None):
    """Emit JSON to stdout and fail for incompatible or incomplete evidence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument(
        "--allow-environment-change",
        action="append",
        default=[],
        choices=sorted(OVERRIDABLE_ENVIRONMENT_FIELDS),
        metavar="FIELD",
        help="Record an intentional software/image/environment difference; hardware stays strict",
    )
    args = parser.parse_args(argv)
    try:
        artifacts = []
        for path in (args.baseline, args.candidate):
            with path.open(encoding="utf-8") as handle:
                artifacts.append(
                    json.load(
                        handle,
                        parse_constant=_reject_nonfinite,
                        object_pairs_hook=_unique_object,
                    )
                )
        report = compare_artifacts(*artifacts, args.allow_environment_change)
        print(json.dumps(report, indent=2, allow_nan=False))
    except (OSError, ValueError, TypeError) as error:
        print(json.dumps({"schema_version": 1, "ok": False, "error": str(error)}))
        return 2
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
