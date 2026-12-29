"""Helpers shared by the reference tests. Nothing here imports pathpyG."""

from __future__ import annotations

import math
from typing import Any, Iterable, Mapping

import pytest

#: A known error of pathpyG: (measure, name of the zoo entry) -> where it is fixed and what is wrong.
KnownFailures = Mapping[tuple[str, str], str]


def cases(measure: str, specs: Iterable[Any], known: KnownFailures) -> list[Any]:
    """Return one test case per zoo entry; an entry listed in `known` is a strict expected failure.

    "Strict" means that the test suite fails when such a case passes. The commit that fixes the
    error therefore has to remove the entry from `known`.
    """
    result = []
    for spec in specs:
        reason = known.get((measure, spec.name))
        marks = [pytest.mark.xfail(strict=True, reason=reason)] if reason else []
        result.append(pytest.param(spec, id=spec.name, marks=marks))
    return result


def assert_no_stale_entries(known: KnownFailures, used: Iterable[tuple[str, str]]) -> None:
    """Fail if `known` lists a case that no test uses, for example after a zoo entry was renamed."""
    stale = sorted(set(known) - set(used))
    assert not stale, f"KNOWN_FAILURES lists cases that no test runs: {stale}"


def same_number(value: float, expected: float, tol: float = 1e-9) -> bool:
    """Compare two numbers; infinities must agree exactly and NaN equals NaN."""
    value, expected = float(value), float(expected)
    if math.isnan(expected) or math.isnan(value):
        return math.isnan(expected) and math.isnan(value)
    if math.isinf(expected) or math.isinf(value):
        return value == expected
    return math.isclose(value, expected, rel_tol=tol, abs_tol=tol)


def assert_same(value: Any, expected: Any, tol: float = 1e-9, where: str = "result") -> None:
    """Compare nested plain values: mappings by key, sequences by position, numbers within `tol`."""
    if isinstance(expected, Mapping):
        assert isinstance(value, Mapping), f"{where}: expected a mapping, got {type(value).__name__}"
        assert set(value) == set(expected), (
            f"{where}: keys differ, missing {sorted(set(expected) - set(value), key=repr)}, "
            f"unexpected {sorted(set(value) - set(expected), key=repr)}"
        )
        for key in expected:
            assert_same(value[key], expected[key], tol, f"{where}[{key!r}]")
    elif isinstance(expected, (list, tuple)):
        assert isinstance(value, (list, tuple)), f"{where}: expected a sequence, got {type(value).__name__}"
        assert len(value) == len(expected), f"{where}: length {len(value)}, expected {len(expected)}"
        for position, (item, expected_item) in enumerate(zip(value, expected)):
            assert_same(item, expected_item, tol, f"{where}[{position}]")
    elif isinstance(expected, bool) or expected is None or isinstance(expected, str):
        assert value == expected, f"{where}: {value!r}, expected {expected!r}"
    elif isinstance(expected, (int, float)):
        assert isinstance(value, (int, float)) and not isinstance(value, bool), (
            f"{where}: expected a number, got {value!r}"
        )
        assert same_number(value, expected, tol), f"{where}: {value!r}, expected {expected!r}"
    else:
        assert value == expected, f"{where}: {value!r}, expected {expected!r}"
