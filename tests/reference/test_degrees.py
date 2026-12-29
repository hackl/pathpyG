"""Degrees of the zoo graphs against a count over the edge list."""

from __future__ import annotations

import pytest

from . import adapter, oracle_degrees, zoo
from .checks import KnownFailures, assert_no_stale_entries, assert_same, cases

KNOWN_FAILURES: KnownFailures = {
    ("in", "empty_d"): "0.3.3 block 2: IndexMap([]) raises an IndexError, so a graph without nodes cannot be built from its IDs",
    ("out", "empty_d"): "0.3.3 block 2: IndexMap([]) raises an IndexError, so a graph without nodes cannot be built from its IDs",
    ("in", "empty_u"): "0.3.3 block 2: IndexMap([]) raises an IndexError, so a graph without nodes cannot be built from its IDs",
    ("out", "empty_u"): "0.3.3 block 2: IndexMap([]) raises an IndexError, so a graph without nodes cannot be built from its IDs",
}


@pytest.mark.parametrize("spec", cases("in", zoo.static(), KNOWN_FAILURES))
def test_in_degrees(spec):
    assert_same(adapter.degrees(spec, "in"), oracle_degrees.degrees(spec, "in"))


@pytest.mark.parametrize("spec", cases("out", zoo.static(), KNOWN_FAILURES))
def test_out_degrees(spec):
    assert_same(adapter.degrees(spec, "out"), oracle_degrees.degrees(spec, "out"))


def test_known_failures_are_used():
    assert_no_stale_entries(KNOWN_FAILURES, [(mode, spec.name) for mode in ("in", "out") for spec in zoo.static()])
