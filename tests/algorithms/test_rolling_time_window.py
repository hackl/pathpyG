from __future__ import annotations

from itertools import islice

import pytest

from pathpyG.algorithms.rolling_time_window import RollingTimeWindow


def test_rolling_time_window(long_temporal_graph):
    r = RollingTimeWindow(long_temporal_graph, 10, step_size=10, return_window=False)
    snapshots = []
    for g in r:
        snapshots.append(g)
    # every window has all nodes of the temporal graph
    # aggregate network from 1 to 10
    assert snapshots[0].n == 9 and snapshots[0].m == 4
    # aggregate network from 11 to 20
    assert snapshots[1].n == 9 and snapshots[1].m == 3
    # aggregate network from 21 to 30
    assert snapshots[2].n == 9 and snapshots[2].m == 6
    # aggregate network from 31 to 40
    assert snapshots[3].n == 9 and snapshots[3].m == 3
    # aggregate network from 41 to 50
    assert snapshots[4].n == 9 and snapshots[4].m == 4


WINDOWS = [(1, 11), (11, 21), (21, 31), (31, 41), (41, 51)]


def test_object_can_be_iterated_once(long_temporal_graph):
    """The object is its own iterator: a second loop is empty, and `next` after the end raises `StopIteration`."""
    r = RollingTimeWindow(long_temporal_graph, 10, step_size=10, return_window=True)
    assert iter(r) is r
    assert [window for _, window in r] == WINDOWS
    assert r.current_time == 51
    assert list(r) == []
    for _ in range(2):
        with pytest.raises(StopIteration):
            next(r)
    assert r.current_time == 51


def test_all_loops_share_one_position(long_temporal_graph):
    """A loop after `break` or `next` goes on where the object stopped, and nested loops end."""
    r = RollingTimeWindow(long_temporal_graph, 10, step_size=10, return_window=True)
    for _, window in r:
        if window == (11, 21):
            break
    assert r.current_time == 21
    assert next(r)[1] == (21, 31)
    assert [window for _, window in r] == WINDOWS[3:]

    # `islice` ends the outer loop of this test if the object starts again on its own
    r = RollingTimeWindow(long_temporal_graph, 10, step_size=10, return_window=True)
    nested = [(outer, inner) for _, outer in islice(r, 20) for _, inner in islice(r, 20)]
    assert nested == [(WINDOWS[0], window) for window in WINDOWS[1:]]


def test_consecutive_windows_in_pairs(long_temporal_graph):
    """`zip` over the same object pairs consecutive windows."""
    r = RollingTimeWindow(long_temporal_graph, 10, step_size=10, return_window=True)
    pairs = [(first, second) for (_, first), (_, second) in zip(r, r)]
    assert pairs == [(WINDOWS[0], WINDOWS[1]), (WINDOWS[2], WINDOWS[3])]


@pytest.mark.parametrize("size", [2, 3, 5, 7])
def test_windows_in_groups(long_temporal_graph, size):
    """Reading groups of windows ends, also if the last group is smaller than the others."""
    it = iter(RollingTimeWindow(long_temporal_graph, 10, step_size=10, return_window=True))
    groups = []
    while group := tuple(islice(it, size)):
        groups.append([window for _, window in group])
        assert len(groups) <= len(WINDOWS)  # ends this test if the object starts again on its own
    assert groups == [WINDOWS[i : i + size] for i in range(0, len(WINDOWS), size)]
