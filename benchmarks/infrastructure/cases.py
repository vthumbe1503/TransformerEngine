"""Shared discovery and source-based selection without importing a GPU framework."""

from fnmatch import fnmatchcase
import json
from pathlib import Path

from macro_cases import FRONTEND_CASES, HOST_SPLIT_CASES, MACRO_CASES, OP_CASES, prepare_macro_case
from micro_cases import MICRO_CASES, prepare_micro_case
from weight_cache_cases import WEIGHT_CACHE_CASES, prepare_weight_cache_case

CASES = MICRO_CASES + OP_CASES + MACRO_CASES + WEIGHT_CACHE_CASES


def select_cases(patterns=(), level="all", changed=(), frontend=None):
    """Select related workloads; family mappings do not prove dispatch coverage."""
    if changed:
        catalog = json.loads(Path(__file__).with_name("coverage.json").read_text())
    eligible = [
        case
        for case in (FRONTEND_CASES if frontend else CASES)
        if (level == "all" or case.level == level)
        and (not patterns or any(fnmatchcase(case.name, pattern) for pattern in patterns))
    ]
    if changed:
        selected_names = set()
        missing = []
        for path in changed:
            path_families = {
                entry["family"] for entry in catalog["source_inventory"] if entry["path"] == path
            }
            matches = [
                case
                for case in eligible
                if case.family in path_families
                or any(
                    fnmatchcase(path, source) or path.startswith(source.rstrip("/") + "/")
                    for source in case.sources
                )
            ]
            if not matches:
                missing.append(path)
            selected_names.update(case.name for case in matches)
        if missing:
            raise ValueError("No selected case is mapped to changed paths: " + ", ".join(missing))
        selected = [case for case in eligible if case.name in selected_names]
    else:
        selected = eligible
    if not selected:
        raise ValueError("No cases matched; use --list or add a mapped case for this functionality")
    return selected


def case_targets(spec, targets):
    """Exclude graph capture for grouped ops with CPU split tensors on both frontends."""
    if spec in HOST_SPLIT_CASES:
        return tuple(target for target in targets if target == "cpu")
    return targets


def prepare_case(spec, profile, frontend=None):
    """Import and initialize only the selected operation."""
    if spec in OP_CASES or spec in MACRO_CASES:
        prepared = prepare_macro_case(spec, profile, frontend)
        if spec in FRONTEND_CASES:
            prepared.implementation["frontend"] = "cpp" if frontend is not None else "python"
        return prepared
    if spec in WEIGHT_CACHE_CASES:
        return prepare_weight_cache_case(spec, profile)
    return prepare_micro_case(spec, profile)
