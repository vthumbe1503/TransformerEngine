"""Run TE micro/macro device and host benchmarks with explicit measurement contracts."""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import traceback

from artifacts import environment, loaded_cudnn_libraries, write_result
from cases import CASES, case_targets, prepare_case, select_cases
from protocol import UnsupportedCase
from timing import host_diagnostics, measure_graph, measure_host, warmup


def positive(value):
    """Reject empty timing batches at argument parsing time."""
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--list", action="store_true", help="List selected cases without CUDA imports"
    )
    parser.add_argument(
        "--coverage", action="store_true", help="Print the source/variant coverage plan"
    )
    parser.add_argument(
        "--check-coverage", action="store_true", help="Detect unmapped or stale sources"
    )
    parser.add_argument(
        "--case", action="append", default=[], help="Case name glob; repeat for a union"
    )
    parser.add_argument(
        "--changed", action="append", default=[], help="Changed repository source path"
    )
    parser.add_argument(
        "--frontend",
        choices=("python", "cpp"),
        help="Select paired BF16 PyTorch cases and run them with the specified implementation",
    )
    parser.add_argument("--level", choices=("micro", "macro", "all"), default="all")
    parser.add_argument("--target", choices=("cpu", "gpu", "both"), default="both")
    parser.add_argument(
        "--profile",
        choices=("cpu", "gpu"),
        help="Override workload shapes independently of timing target; defaults to each target",
    )
    parser.add_argument("--output", type=Path, help="Required JSON result path for measurements")
    parser.add_argument("--label", default="experiment")
    parser.add_argument("--warmup", type=positive, default=25)
    parser.add_argument("--samples", type=positive, default=9)
    parser.add_argument("--graph-calls", type=positive, default=32)
    parser.add_argument("--host-calls", type=positive, default=8)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--threads", type=positive, default=1)
    parser.add_argument("--te-root", type=Path, default=os.environ.get("TE_PATH"))
    parser.add_argument("--image", default=os.environ.get("TE_BENCHMARK_IMAGE", "unrecorded"))
    parser.add_argument(
        "--image-digest", default=os.environ.get("TE_BENCHMARK_IMAGE_DIGEST", "unrecorded")
    )
    parser.add_argument(
        "--dependency-manifest", type=Path, help="Reviewed JSON dependency provenance"
    )
    parser.add_argument(
        "--trace", type=Path, help="Separate diagnostic CPU/CUDA trace; select one case"
    )
    return parser, parser.parse_args()


def check_coverage(root, catalog):
    """Detect new files independently of broad family globs; variants still require review."""
    inventory = catalog["source_inventory"]
    expected = {entry["path"] for entry in inventory}
    scope = catalog["source_inventory_paths"]
    actual = {
        path.relative_to(root).as_posix()
        for source_root in scope["roots"]
        for path in (root / source_root).rglob("*")
        if path.suffix in scope["suffixes"] and "__pycache__" not in path.parts
    }
    return {
        "unmapped": sorted(actual - expected),
        "stale": sorted(path for path in expected if not (root / path).is_file()),
        "note": (
            "File mapping is not proof of kernel/dispatch coverage; review new variants in existing"
            " files"
        ),
    }


def record_trace(case, torch, destination):
    """Profile separately after uninstrumented timing, preserving its diagnostic status."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    case.reset()
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
        with_stack=True,
        record_shapes=True,
    ) as profiler:
        for _ in range(8):
            case.run()
        torch.cuda.synchronize()
    profiler.export_chrome_trace(str(destination))
    return sorted({event.name for event in profiler.events() if "CUDA" in str(event.device_type)})


def _resolve_frontend(te, requested):
    """Use the process-wide public aliases when both modules and ops have switched."""
    cpp = getattr(te, "cpp", None)
    if requested == "cpp" and not hasattr(cpp, "require_native"):
        raise ValueError("The selected TE revision lacks the native PyTorch frontend")
    if cpp is None:
        return None
    modules = te.Linear is cpp.Linear
    ops = te.ops.Sequential is cpp.ops.Sequential
    if modules != ops:
        raise ValueError("Inconsistent C++ aliases for te.Linear and te.ops.Sequential")
    if requested == "cpp":
        return te if modules else cpp
    if modules:
        raise ValueError(
            "C++ aliases are enabled. Use --frontend cpp or unset NVTE_PYTORCH_CPP "
            "before launching the Python benchmark"
        )
    return None


def main():
    parser, args = parse_arguments()
    if not 0 <= args.seed < 2**64:
        parser.error("--seed must be between 0 and 2**64 - 1")
    directory = Path(__file__).resolve().parent
    root = (args.te_root or directory.parents[1]).resolve()
    if args.coverage or args.check_coverage:
        catalog = json.loads((directory / "coverage.json").read_text())
        if args.coverage:
            print(json.dumps(catalog, indent=2))
        if args.check_coverage:
            checked = check_coverage(root, catalog)
            print(json.dumps(checked, indent=2))
            return int(bool(checked["unmapped"] or checked["stale"]))
        return 0
    if len({case.name for case in CASES}) != len(CASES):
        raise ValueError("Duplicate canonical case names")
    try:
        selected = select_cases(args.case, args.level, args.changed, args.frontend)
    except ValueError as error:
        parser.error(str(error))
    selection_note = (
        "Source/family mappings select related workloads, not every changed dispatch. "
        "Review coverage.json planned_variants and add a case for uncovered functionality."
    )
    if args.changed:
        print(selection_note, file=sys.stderr)
    targets = ("cpu", "gpu") if args.target == "both" else (args.target,)
    selected = [case for case in selected if case_targets(case, targets)]
    if not selected:
        parser.error(
            "The selected grouped Sequential with host splits requires --target cpu or both"
        )
    if args.list:
        print(json.dumps([asdict(case) for case in selected], indent=2))
        return 0
    if args.output is None:
        parser.error("--output is required for measurements")
    if args.trace and (len(selected) != 1 or args.target == "both"):
        parser.error("--trace requires exactly one case and one target")
    sys.path.insert(0, str(root))
    import torch

    if not torch.cuda.is_available():
        parser.error("CUDA is required, including for CPU overhead of real GPU operations")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(args.threads)
    payload = {
        "schema_version": 1,
        "run_status": "running",
        "requested_results": [
            {"case": spec.name, "target": target}
            for spec in selected
            for target in case_targets(spec, targets)
        ],
        "selection": {"changed_paths": args.changed, "coverage_note": selection_note},
        "label": args.label,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "environment": environment(root, directory, torch, args.image, args.image_digest),
        "settings": {
            name: getattr(args, name)
            for name in (
                "warmup",
                "samples",
                "graph_calls",
                "host_calls",
                "seed",
                "threads",
                "profile",
            )
        },
        "measurement_contract": {
            "gpu": "cuda_graph_external_events_inside_capture_v1",
            "cpu": "eager_bounded_submit_and_separate_completion_v1",
            "statistics": "distribution of batch means; microseconds per invocation",
        },
        "results": [],
    }
    if args.dependency_manifest:
        payload["environment"]["dependency_manifest"] = json.loads(
            args.dependency_manifest.read_text()
        )
    import transformer_engine.pytorch as te

    try:
        api = _resolve_frontend(te, args.frontend)
    except ValueError as error:
        parser.error(str(error))
    if api is not None:
        # Enter once so no context-manager overhead is added to the eager timing loop.
        with te.cpp.require_native():
            return measure_cases(args, selected, targets, payload, torch, api)
    return measure_cases(args, selected, targets, payload, torch)


def measure_cases(args, selected, targets, payload, torch, frontend=None):
    """Run, validate and save each selected case under the chosen frontend."""
    write_result(args.output, payload)
    errors = 0
    for spec in selected:
        for target in case_targets(spec, targets):
            row = {"case": asdict(spec), "target": target}
            print(f"START {spec.name} {target}", flush=True)
            prepared = None
            try:
                if torch.cuda.device_count() < spec.min_gpus:
                    raise UnsupportedCase(f"Requires {spec.min_gpus} GPUs")
                torch.manual_seed(args.seed)
                prepared = prepare_case(spec, args.profile or target, frontend)
                row["metadata"] = prepared.metadata
                row["implementation"] = prepared.implementation
                if args.frontend:
                    implementation = prepared.implementation
                    implementation["api"] = (
                        "transformer_engine.pytorch" if frontend is None else frontend.__name__
                    )
                    native = implementation["module"].startswith("transformer_engine.pytorch.cpp.")
                    if native != (args.frontend == "cpp"):
                        raise RuntimeError(
                            f"{spec.name} resolved to {implementation['module']} "
                            f"under --frontend {args.frontend}"
                        )
                warmup(prepared, torch, args.warmup)
                if target == "gpu":
                    row["metrics"] = measure_graph(prepared, torch, args.samples, args.graph_calls)
                    row["diagnostics"] = {
                        "double_graph_calls": args.graph_calls * 2,
                        "double_graph": measure_graph(
                            prepared, torch, args.samples, args.graph_calls * 2
                        )["gpu_graph_us"],
                    }
                else:
                    row["metrics"] = measure_host(
                        prepared, torch.cuda.synchronize, args.samples, args.host_calls
                    )
                    row["diagnostics"] = host_diagnostics(
                        prepared,
                        torch,
                        args.samples,
                        args.host_calls,
                        row["metrics"],
                        args.graph_calls,
                    )
                row["status"] = "ok"
                row["correctness"] = (
                    "independent eager reference and repeated graph replay checks"
                    if prepared.graph_safe
                    else "independent eager reference; host timing only"
                )
                if args.trace:
                    row["kernel_names"] = record_trace(prepared, torch, args.trace)
                    row["trace"] = str(args.trace)
                metric = "gpu_graph_us" if target == "gpu" else "host_submit_us"
                print(
                    f"RESULT {spec.name} {target} {row['metrics'][metric]['median_us']:.4f} us",
                    flush=True,
                )
            except UnsupportedCase as error:
                row.update(status="skipped", reason=str(error))
                print(f"SKIP {spec.name} {target}: {error}", flush=True)
            except Exception as error:
                row.update(status="error", reason=f"{type(error).__name__}: {error}")
                payload["run_status"] = "error"
                traceback.print_exc()
                errors += 1
            finally:
                payload["results"].append(row)
                payload["environment"]["loaded_cudnn_libraries"] = loaded_cudnn_libraries()
                write_result(args.output, payload)
            if errors:
                print(
                    "Stopped after an error; CUDA capture failures may invalidate the process",
                    flush=True,
                )
                return 1
            del prepared
            torch.cuda.empty_cache()
    counts = {
        status: sum(row["status"] == status for row in payload["results"])
        for status in ("ok", "skipped", "error")
    }
    payload["run_status"] = "complete"
    write_result(args.output, payload)
    print(json.dumps(counts), flush=True)
    return 0 if counts["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
