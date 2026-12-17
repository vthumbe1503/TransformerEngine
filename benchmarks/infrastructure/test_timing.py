"""Tests of timing boundaries, result validity, and global-state restoration."""

import gc
import math

import pytest

from protocol import PreparedCase
from timing import host_diagnostics, measure_host, summarize, without_gc


@pytest.mark.parametrize("profile", (None, "cpu", "gpu"))
def test_shape_profile_does_not_change_timing_target(monkeypatch, profile):
    from run import parse_arguments

    arguments = ["run.py", "--target", "both", "--list"]
    if profile is not None:
        arguments.extend(("--profile", profile))
    monkeypatch.setattr("sys.argv", arguments)
    _, parsed = parse_arguments()
    assert parsed.target == "both"
    assert parsed.profile == profile


def test_host_submission_excludes_gpu_drain():
    events = []
    timestamps = iter((1000, 5000, 25000))
    case = PreparedCase(
        run=lambda: events.append("run"),
        check=lambda output: events.append("check"),
        reset=lambda: events.append("reset"),
    )

    def clock():
        events.append("clock")
        return next(timestamps)

    metrics = measure_host(case, lambda: events.append("sync"), 1, 2, clock)
    assert events == ["reset", "sync", "clock", "run", "run", "clock", "sync", "clock", "check"]
    assert metrics["host_submit_us"]["median_us"] == 2
    assert metrics["completion_us"]["median_us"] == 12
    assert metrics["drain_us"]["median_us"] == 10


@pytest.mark.parametrize("samples", ([], [math.nan], [math.inf], [-1]))
def test_invalid_samples_rejected(samples):
    with pytest.raises(ValueError):
        summarize(samples)


def test_raw_samples_and_median_absolute_deviation():
    result = summarize([1, 2, 3, 100])
    assert result["samples_us"] == [1, 2, 3, 100]
    assert result["median_us"] == 2.5
    assert result["mad_us"] == 1


def test_zero_host_median_diagnostic(monkeypatch):
    from types import SimpleNamespace

    case = PreparedCase(run=lambda: None, check=lambda output: None, graph_safe=False)
    measured = {"host_submit_us": summarize([0])}
    monkeypatch.setattr("timing.measure_host", lambda *arguments: measured)
    torch = SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda: None))
    diagnostics = host_diagnostics(case, torch, 1, 1, measured, 1)
    assert diagnostics["batch_sensitivity_fraction"] is None
    assert diagnostics["warnings"] == ["Host median is zero; increase calls per timing batch"]


@pytest.mark.parametrize("initially_enabled", (True, False))
def test_gc_restored_after_failure(initially_enabled):
    was_enabled = gc.isenabled()
    (gc.enable if initially_enabled else gc.disable)()
    try:
        with pytest.raises(RuntimeError), without_gc():
            assert not gc.isenabled()
            raise RuntimeError("sample failed")
        assert gc.isenabled() == initially_enabled
    finally:
        (gc.enable if was_enabled else gc.disable)()
