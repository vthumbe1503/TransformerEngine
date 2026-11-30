"""Contracts for independently validated, reusable benchmark workloads."""

from dataclasses import dataclass, field
from typing import Any, Callable


class UnsupportedCase(RuntimeError):
    """A documented hardware or software capability is unavailable."""


def no_reset():
    """Default for workloads that do not mutate persistent state."""


@dataclass(frozen=True)
class CaseSpec:
    """A canonical operation; shape profiles are selected during preparation."""

    name: str
    level: str
    family: str
    direction: str
    precision: str
    sources: tuple[str, ...]
    correctness: tuple[str, ...]
    min_gpus: int = 1


@dataclass
class PreparedCase:
    """Keep buffers alive; check must validate both eager and captured outputs."""

    run: Callable[[], Any]
    check: Callable[[Any], None]
    metadata: dict = field(default_factory=dict)
    reset: Callable[[], None] = no_reset
    graph_safe: bool = True
    implementation: dict = field(default_factory=dict)
