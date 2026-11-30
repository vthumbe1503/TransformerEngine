"""Shared discovery and source-based selection without importing a GPU framework."""

from fnmatch import fnmatchcase
import json
from pathlib import Path

from macro_cases import MACRO_CASES, prepare_macro_case
from micro_cases import MICRO_CASES, prepare_micro_case
from weight_cache_cases import WEIGHT_CACHE_CASES, prepare_weight_cache_case

CASES = MICRO_CASES + MACRO_CASES + WEIGHT_CACHE_CASES


def select_cases(patterns=(), level="all", changed=()):
    """Select related workloads; family mappings do not prove dispatch coverage."""
    if changed:
        catalog = json.loads(Path(__file__).with_name("coverage.json").read_text())
    eligible = [
        case
        for case in CASES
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


def prepare_case(spec, profile):
    """Import and initialize only the selected operation."""
    if spec in WEIGHT_CACHE_CASES:
        return prepare_weight_cache_case(spec, profile)
    if spec.level == "micro":
        return prepare_micro_case(spec, profile)
    return prepare_macro_case(spec, profile)
