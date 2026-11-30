"""Separate CUDA-graph device timing from bounded eager host submission timing."""

import gc
import math
import statistics
import time
from contextlib import contextmanager

from protocol import UnsupportedCase


def summarize(samples):
    """Summarize batch means, retaining raw microsecond samples."""
    if not samples or any(not math.isfinite(value) or value < 0 for value in samples):
        raise ValueError("Timing samples must be nonempty, finite, and nonnegative")
    median = statistics.median(samples)
    return {
        "samples_us": list(samples),
        "median_us": median,
        "mad_us": statistics.median(abs(value - median) for value in samples),
        "min_us": min(samples),
        "max_us": max(samples),
    }


@contextmanager
def without_gc():
    """Exclude cyclic collection while preserving the caller's GC policy."""
    enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if enabled:
            gc.enable()


def warmup(case, torch, iterations):
    """Finish initialization on a side stream before measurement or capture."""
    case.reset()
    output = case.run()
    torch.cuda.synchronize()
    case.check(output)
    del output
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(iterations):
            output = case.run()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    case.check(output)
    case.reset()
    torch.cuda.synchronize()


def measure_graph(case, torch, samples, calls):
    """Time events captured inside one graph, excluding the host replay launch."""
    if not case.graph_safe:
        raise UnsupportedCase("Case has no supported CUDA graph workload")
    graph = torch.cuda.CUDAGraph()
    start = torch.cuda.Event(enable_timing=True, external=True)
    end = torch.cuda.Event(enable_timing=True, external=True)
    case.reset()
    torch.cuda.synchronize()
    with torch.cuda.graph(graph):
        start.record()
        for _ in range(calls):
            output = case.run()
        end.record()
    for _ in range(3):
        graph.replay()
        torch.cuda.synchronize()
        case.check(output)
    durations = []
    with without_gc():
        for _ in range(samples):
            case.reset()
            torch.cuda.synchronize()
            graph.replay()
            end.synchronize()
            durations.append(start.elapsed_time(end) * 1000.0 / calls)
    case.check(output)
    return {"gpu_graph_us": summarize(durations)}


def measure_host(case, synchronize, samples, calls, clock=time.perf_counter_ns):
    """Measure eager submission and completion separately; draining is untimed for submit."""
    submit, process, complete, drain = [], [], [], []
    output = None
    with without_gc():
        for _ in range(samples):
            case.reset()
            synchronize()
            process_start = time.process_time_ns()
            started = clock()
            for _ in range(calls):
                output = case.run()
            submitted = clock()
            process_end = time.process_time_ns()
            synchronize()
            finished = clock()
            submit.append((submitted - started) / calls / 1000.0)
            process.append((process_end - process_start) / calls / 1000.0)
            complete.append((finished - started) / calls / 1000.0)
            drain.append((finished - submitted) / calls / 1000.0)
    case.check(output)
    return {
        "host_submit_us": summarize(submit),
        "process_cpu_us": summarize(process),
        "completion_us": summarize(complete),
        "drain_us": summarize(drain),
    }


def host_diagnostics(case, torch, samples, calls, measured, graph_calls):
    """Expose batch-size sensitivity and residual device work without subtracting metrics."""
    probe_calls = max(1, calls // 2) if calls > 1 else 2
    probe = measure_host(case, torch.cuda.synchronize, samples, probe_calls)
    reference = measured["host_submit_us"]["median_us"]
    relative_difference = (
        abs(probe["host_submit_us"]["median_us"] / reference - 1) if reference else None
    )
    diagnostics = {
        "probe_calls": probe_calls,
        "probe_host_submit_us": probe["host_submit_us"],
        "batch_sensitivity_fraction": relative_difference,
        "warnings": [],
    }
    if relative_difference is None:
        diagnostics["warnings"].append("Host median is zero; increase calls per timing batch")
    elif relative_difference > 0.15:
        diagnostics["warnings"].append(
            "Host time is batch-sensitive; investigate timer overhead, scheduling, or GPU backpressure"
        )
    if case.graph_safe:
        device = measure_graph(case, torch, samples, graph_calls)["gpu_graph_us"]
        diagnostics["same_shape_gpu_graph_us"] = device
        if device["median_us"] > reference * 0.5:
            diagnostics["warnings"].append(
                "Residual device time is substantial relative to host submission; inspect blocking"
            )
    return diagnostics
