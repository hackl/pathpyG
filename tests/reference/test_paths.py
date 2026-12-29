"""Path data, ID mappings, path files and the lifting of orders against what was put in and brute force."""

from __future__ import annotations

import gzip
from dataclasses import dataclass, replace
from typing import Any, Callable, Iterable

import pytest

from . import adapter_paths, oracle_paths, zoo
from .checks import KnownFailures, assert_no_stale_entries, assert_same

########################################################################################
# Inputs that the zoo lacks
########################################################################################


@dataclass(frozen=True)
class WalkSpec:
    """Walks to store: the node IDs in index order (None: no mapping), the walks and one weight per walk."""

    name: str
    nodes: tuple[Any, ...] | None
    walks: tuple[tuple[Any, ...], ...]
    weights: tuple[float, ...]
    route: str = ""
    tol: float = 1e-9

    @property
    def may_be_refused(self) -> bool:
        """Whether a ValueError is a right answer too: it is undecided whether a walk without nodes is a walk."""
        return any(len(walk) == 0 for walk in self.walks)


@dataclass(frozen=True)
class IdSpec:
    """IDs of a mapping: those it starts with, those added in one call, and those added one by one."""

    name: str
    ids: Any
    added: tuple[Any, ...] = ()
    added_one_by_one: tuple[Any, ...] = ()

    @property
    def all_ids(self) -> list[Any]:
        """All IDs in index order; the rows of a table are tuples."""
        given = [*self.ids, *self.added, *self.added_one_by_one]
        return [node if isinstance(node, (str, int)) else tuple(node) for node in given]


@dataclass(frozen=True)
class FileSpec:
    """The content of an n-gram file and how to read it."""

    name: str
    text: str
    weight: bool = True
    sep: str = ","
    tol: float = 1e-9
    #: a ValueError is a right answer too, because it is undecided whether such a file is valid
    may_be_refused: bool = False


@dataclass(frozen=True)
class Case:
    """A case that is described by its name alone."""

    name: str


#: Whether path weights are stored in single or in double precision is undecided. Decimal weights are
#: therefore compared within the rounding of single precision; `large_weights` shows its error.
SINGLE_PRECISION = 1e-7

WALKS = (
    WalkSpec("no_walks", tuple("abc"), (), ()),
    WalkSpec("one_walk", tuple("abc"), (("a", "b", "c"),), (3.0,)),
    WalkSpec("equal_lengths", tuple("abcde"), (("a", "c", "d"), ("b", "c", "e")), (2.0, 1.0)),
    WalkSpec("different_lengths", tuple("abcd"), (("a", "b"), ("d", "c", "b", "a"), ("b", "c", "d")), (1.0, 2.0, 4.0)),
    WalkSpec("repeated_nodes", tuple("abc"), (("a", "b", "a", "b", "c"), ("a", "a"), ("a", "b")), (1.0, 2.0, 3.0)),
    WalkSpec("same_walk_twice", tuple("ab"), (("a", "b"), ("a", "b")), (1.0, 5.0)),
    WalkSpec("unused_nodes", tuple("abcdef"), (("e", "c"), ("c", "b")), (1.0, 1.0)),
    WalkSpec("one_letter_alone", tuple("ab"), (("b",), ("a", "b"), ("a",)), (1.0, 2.0, 3.0)),
    WalkSpec("one_name_alone", ("anna", "ben"), (("anna",), ("ben", "anna")), (1.0, 2.0)),
    WalkSpec("int_ids", (30, 10, 20), ((10, 20, 30), (30, 10)), (1.0, 2.0)),
    WalkSpec("int_id_alone", (30, 10, 20), ((10, 20), (30,)), (1.0, 2.0)),
    WalkSpec("tuple_ids", (("a", "b"), ("b", "c"), ("c", "a")), ((("a", "b"), ("b", "c"), ("c", "a")),), (2.0,)),
    WalkSpec("tuple_id_alone", (("a", "b"), ("b", "c")), ((("b", "c"),), (("a", "b"), ("b", "c"))), (1.0, 2.0)),
    WalkSpec("no_mapping", None, ((0, 2, 1), (1, 0)), (1.0, 2.0)),
    WalkSpec("no_mapping_alone", None, ((3,), (1, 0)), (1.0, 2.0)),
    WalkSpec("empty_first", tuple("abc"), ((), ("a", "b", "c")), (1.0, 2.0)),
    WalkSpec("empty_middle", tuple("abc"), (("a", "b"), (), ("b", "c")), (1.0, 2.0, 3.0)),
    WalkSpec("empty_last", tuple("abc"), (("a", "b", "c"), ()), (1.0, 2.0)),
    WalkSpec("int_weights", tuple("abc"), (("a", "b"), ("b", "c")), (3, 4)),
    # halves and quarters are exact in every floating-point format, tenths are not
    WalkSpec("quarter_weights", tuple("abc"), (("a", "b"), ("b", "c")), (0.5, 2.25)),
    WalkSpec("tenth_weights", tuple("abc"), (("a", "b"), ("b", "c")), (0.1, 2.7), tol=SINGLE_PRECISION),
    WalkSpec("large_weights", tuple("ab"), (("a", "b"), ("b", "a")), (2**24 + 1, 1)),
)

ROUTES = ("append_walk", "append_walks", "both", "from_walks", "from_walks_table")


def _routed(specs: tuple[WalkSpec, ...]) -> list[WalkSpec]:
    """Combine walks with every way to store them that is defined for them."""
    result = []
    for spec in specs:
        for route in ROUTES:
            if route == "from_walks_table" and len({len(walk) for walk in spec.walks}) != 1:
                continue  # a table needs walks of one length
            result.append(replace(spec, name=f"{spec.name}/{route}", route=route))
    return result


STORED = _routed(WALKS)

UNMATCHED_WEIGHTS = [
    replace(spec, name=f"{spec.name}/{route}", route=route)
    for spec in (
        WalkSpec("too_few_weights", tuple("abcd"), (("a", "b"), ("c", "d")), (1.0,)),
        WalkSpec("too_many_weights", tuple("abcd"), (("a", "b"), ("c", "d")), (1.0, 2.0, 3.0)),
    )
    for route in ("append_walks", "from_walks")
]

IDS = (
    IdSpec("text", ["b", "a", "c"]),
    IdSpec("text_added", ["b", "a"], added=("dora", "c"), added_one_by_one=("emil",)),
    IdSpec("int", [30, 10, 20]),
    IdSpec("int_added", [30, 10], added=(20, 5), added_one_by_one=(7,)),
    IdSpec("tuple", [("a", "b"), ("b", "c")]),
    IdSpec("tuple_added", [("a", "b")], added=(("b", "c"), ("b", "a")), added_one_by_one=(("c", "anna"),)),
    IdSpec("int_tuple", [(1, 2), (2, 1), (2, 3)]),
    IdSpec("text_in_tuple", ("b", "a", "c")),
    IdSpec("text_in_array", adapter_paths.id_array(["b", "a", "c"])),
    IdSpec("tuple_in_tuple", (("a", "b"), ("b", "c"))),
    IdSpec("tuple_in_array", adapter_paths.id_array([("a", "b"), ("c", "d")])),
    IdSpec("empty_list", []),
    IdSpec("empty_array", adapter_paths.id_array([])),
    IdSpec("mixed_tuple", [(1, "a"), (2, "b")]),
)
IDS_NOT_EMPTY = [spec for spec in IDS if len(spec.ids)]

# decided: a mapping has IDs of one type; tuples such as (u, v, t) may hold different types
MIXED_IDS = (
    IdSpec("mixed", [1, "a"]),
    IdSpec("mixed_added", [1, 2], added=("a",)),
    IdSpec("mixed_added_alone", [1, 2], added_one_by_one=("a",)),
)

DUPLICATE_IDS = (
    IdSpec("in_list", ["a", "b", "a"]),
    IdSpec("in_tuple_ids", [("a", "b"), ("a", "b")]),
    IdSpec("in_added", ["a", "b"], added=("c", "c")),
    IdSpec("added_again", ["a", "b"], added=("c", "a")),
    IdSpec("added_again_alone", ["a", "b"], added_one_by_one=("a",)),
)

FILES = (
    FileSpec("weights", "a,b,c,2\na,b,4\nx,y,6\na,x,z,14\n"),
    FileSpec("no_weights", "a,b,c\na,b\nx,y\n", weight=False),
    FileSpec("no_final_newline", "a,b,2\nb,c,3"),
    FileSpec("one_line", "a,b,a,5\n"),
    FileSpec("semicolon", "a;b;2\nb;c;a;1\n", sep=";"),
    FileSpec("tab", "a\tb\t2\nb\tc\ta\t1\n", sep="\t"),
    FileSpec("int_ids", "10,9,2\n9,100,10,1\n"),
    FileSpec("names", "anna,ben,2\nben,zoe,anna,1\n"),
    FileSpec("one_letter_alone", "a,2\na,b,1\n"),
    FileSpec("one_name_alone", "anna,2\nanna,ben,1\n"),
    FileSpec("empty_first", "5\na,b,c,2\n", may_be_refused=True),
    FileSpec("blank_last_line", "a,b,2\nb,c,3\n\n", may_be_refused=True),
    FileSpec("blank_middle_line", "a,b\n\nb,c\n", weight=False, may_be_refused=True),
    FileSpec("quarter_weights", "a,b,0.25\nb,c,1.5\n"),
    FileSpec("tenth_weights", "a,b,1e-1\nb,c,2.7\n", tol=SINGLE_PRECISION),
    FileSpec("large_weights", "a,b,16777217\nb,a,1\n"),
)

# one case without a mapping is enough here
MAPPED = [spec for spec in WALKS if spec.name != "no_mapping_alone"]
TEXT_WITHOUT_MAPPING = (Case("append_walk"), Case("append_walks"))
FILES_ON_DISK = (Case("paths.ngram"), Case("paths.ngram.gz"))

LIFT_AGGREGATIONS = ("src", "dst", "max", "mul", "add")
MERGE_AGGREGATIONS = ("sum", "mean", "min", "max")
EMPTY_LOOKUPS = {"no_mapping": None, "text": ["a", "b"], "tuple": [("a", "b")]}
EMPTY_LIFTS = (Case("lift_order_edge_index"), Case("lift_order_edge_index_weighted"))


def _is_grouped(spec: zoo.GraphSpec) -> bool:
    """Whether the edges, as listed, are already ordered by their source."""
    sources = [source for source, _ in oracle_paths.index_edges(spec, ordered=False)]
    return sources == sorted(sources)


UNSORTED = [spec for spec in zoo.static() if not _is_grouped(spec)]

########################################################################################
# Known failures
########################################################################################


def _known(reason: str, measures: tuple[str, ...], names: tuple[str, ...]) -> dict[tuple[str, str], str]:
    """Return one entry per measure and name, all with the same reason."""
    return {(measure, name): reason for measure in measures for name in names}


def _via(name: str, *routes: str) -> tuple[str, ...]:
    """Return the names of the cases that store the walks `name` in the given ways."""
    return tuple(f"{name}/{route}" for route in routes)


_APPEND = ("append_walk", "append_walks", "both")
_STORED = ("walks", "walk weights", "walk lengths", "walk edges")
_IN_FILE = ("file walks", "file weights", "file edges", "file nodes")
_ID_LOOKUPS = ("number of IDs", "ID to index", "index to ID", "indices to IDs", "IDs to indices")

_LETTERS = "0.3.2: get_walk splits the ID of a one-node walk into letters"
_ONE_INT = "0.3.2: get_walk raises TypeError for a one-node walk with an integer ID"
_TUPLE = "0.3.2: get_walk splits the tuple ID of a one-node walk into its parts"
_DROPPED = "0.3.2: an empty first walk drops the last edge of another walk"
_MINUS_ONE = "0.3.2: append_walks counts -1 edges for an empty walk"
_LENGTHS = "0.3.2: walks and weights of different lengths are accepted"
_UNSORTED = "0.3.2: lift_order_edge_index is wrong if the edges are not sorted"
_ROUNDED = "0.3.3 block 2: path weights are rounded to float32"
_MIXED = "0.3.3 block 2: IDs of mixed types are accepted and become text"
_MIXED_TUPLE = "0.3.3 block 2: the parts of a tuple ID with mixed types become text"
_NO_WALKS = "0.3.3 block 2: append_walks raises RuntimeError for an empty list of walks"
_EMPTY_CRASH = "0.3.2: get_walk raises IndexError once an empty walk is stored (node indices become float)"
_EMPTY_LAST = "0.3.2: append_walks raises IndexError if the last walk is empty"
_EMPTY_INDEX = "0.3.3 block 2: from_walks raises RuntimeError if a walk is empty"
_NO_MAPPING = "0.3.3 block 2: text IDs without a mapping raise an error that names neither the ID nor the mapping"
_TABLE = "0.3.3 block 2: tuple IDs are refused as 'not unique' unless they come as a list"
_NO_IDS = "0.3.3 block 2: IndexMap([]) raises IndexError"
_BLANK = "0.3.3 block 4: a blank line in a file with weights raises IndexError"
_BLANK_WALK = "0.3.3 block 4: a blank line in a file without weights is read as one more walk"
_FLOAT_LOOKUP = "0.3.2: to_idxs([]) returns floating-point numbers"
_EMPTY_TUPLE_LOOKUP = "0.3.3 block 2: to_idxs([]) raises ValueError if the IDs are tuples"
_NO_IDENTITY = "0.3.3 block 2: map_node_seq raises AttributeError without a mapping"
_GZIP = "0.3.3 block 4: a compressed file raises UnicodeDecodeError"
_LIST_ID = "0.3.3 block 2: add_id raises TypeError for a list, which its signature allows"
_NO_EDGES = "0.3.3 block 3: no edges and no num_nodes raise RuntimeError"

#: What an expected failure must look like. An error without a message shows as a failed comparison
#: (or as a missing exception); a crash is listed in CRASHES with the exception it raises today. Any
#: other exception is a real failure, so a new crash or a broken adapter cannot hide behind an entry.
SILENT = (AssertionError, pytest.fail.Exception)
CRASHES: dict[str, type[Exception] | tuple[type[Exception], ...]] = {
    _ONE_INT: TypeError,
    _NO_WALKS: RuntimeError,
    _EMPTY_CRASH: IndexError,
    _EMPTY_LAST: IndexError,
    _EMPTY_INDEX: RuntimeError,
    _TABLE: ValueError,
    _NO_IDS: IndexError,
    _BLANK: IndexError,
    # the walks cannot be read back while the additional walk has floating-point node indices
    _BLANK_WALK: (AssertionError, IndexError),
    # one lookup by ID finds nothing, the other lookups return text
    _MIXED_TUPLE: (AssertionError, KeyError),
    _EMPTY_TUPLE_LOOKUP: ValueError,
    _NO_IDENTITY: AttributeError,
    _GZIP: UnicodeDecodeError,
    _LIST_ID: TypeError,
    _NO_EDGES: RuntimeError,
}

KNOWN_FAILURES: KnownFailures = {
    # walks
    **_known(_LETTERS, ("walks",), _via("one_name_alone", *_APPEND, "from_walks")),
    **_known(_ONE_INT, ("walks",), _via("int_id_alone", *_APPEND, "from_walks")),
    **_known(_ONE_INT, ("walks",), _via("no_mapping_alone", *_APPEND, "from_walks")),
    **_known(_TUPLE, ("walks",), _via("tuple_id_alone", *_APPEND, "from_walks")),
    **_known(_DROPPED, ("walk edges",), _via("empty_first", "append_walks")),
    **_known(_MINUS_ONE, ("walk lengths",), _via("empty_first", "append_walks", "both")),
    **_known(_MINUS_ONE, ("walk lengths",), _via("empty_middle", "append_walks")),
    **_known(_LENGTHS, ("unmatched weights",), _via("too_few_weights", "append_walks", "from_walks")),
    **_known(_LENGTHS, ("unmatched weights",), _via("too_many_weights", "append_walks", "from_walks")),
    ("unmatched counts", "five_nodes_counted_as_four"): (
        "0.3.2: from_walks accepts node counts that do not add up to the number of nodes"
    ),
    **_known(_ROUNDED, ("walk weights",), _via("large_weights", *ROUTES)),
    **_known(_NO_MAPPING, ("text without mapping",), ("append_walk", "append_walks")),
    **_known(_NO_WALKS, _STORED, _via("no_walks", "append_walks")),
    **_known(_EMPTY_CRASH, ("walks",), _via("empty_first", *_APPEND)),
    **_known(_EMPTY_CRASH, ("walks",), _via("empty_middle", "append_walk", "append_walks")),
    **_known(_EMPTY_CRASH, ("walks",), _via("empty_last", "append_walk", "both")),
    **_known(_EMPTY_LAST, _STORED, _via("empty_last", "append_walks")),
    # "both" passes the first two of the three walks to append_walks, and the second one is empty
    **_known(_EMPTY_LAST, _STORED, _via("empty_middle", "both")),
    **_known(_EMPTY_INDEX, _STORED, _via("empty_first", "from_walks")),
    **_known(_EMPTY_INDEX, _STORED, _via("empty_middle", "from_walks")),
    **_known(_EMPTY_INDEX, _STORED, _via("empty_last", "from_walks")),
    ("mapped nodes", "no_mapping"): _NO_IDENTITY,
    # path files
    ("file walks", "one_name_alone"): _LETTERS,
    ("file edges", "empty_first"): _DROPPED,
    ("file walks", "empty_first"): _EMPTY_CRASH,
    ("file weights", "large_weights"): _ROUNDED,
    **_known(_BLANK, _IN_FILE, ("blank_last_line",)),
    **_known(_BLANK_WALK, ("file walks", "file weights", "file edges"), ("blank_middle_line",)),
    ("file on disk", "paths.ngram.gz"): _GZIP,
    # ID mapping
    **_known(_TABLE, _ID_LOOKUPS, ("tuple_in_tuple", "tuple_in_array")),
    **_known(_NO_IDS, ("number of IDs", "ID to index", "index to ID"), ("empty_list",)),
    **_known(_MIXED_TUPLE, ("ID to index", "index to ID", "indices to IDs"), ("mixed_tuple",)),
    **_known(_MIXED, ("mixed IDs",), ("mixed", "mixed_added", "mixed_added_alone")),
    **_known(_FLOAT_LOOKUP, ("empty lookup",), ("no_mapping", "text")),
    ("empty lookup", "tuple"): _EMPTY_TUPLE_LOOKUP,
    ("list as ID", "add_id"): _LIST_ID,
    # line graph
    **_known(
        _UNSORTED,
        ("line graph, unsorted edges", "weighted line graph, unsorted edges"),
        (
            "triangle_u", "star_u", "diamond_u", "complete4_u", "parallel_u", "toy_d", "toy_u", "int_ids_d", "int_ids_u",
        ),
    ),
    **_known(
        _NO_EDGES, ("line graph, no edges",), ("lift_order_edge_index", "lift_order_edge_index_weighted")
    ),
}  # fmt: skip


def _cases(measure: str, specs: Iterable[Any]) -> list[Any]:
    """Like `checks.cases`, but an expected failure must also raise the exception that belongs to its reason."""
    result = []
    for spec in specs:
        reason = KNOWN_FAILURES.get((measure, spec.name))
        marks = [pytest.mark.xfail(strict=True, raises=CRASHES.get(reason, SILENT), reason=reason)] if reason else []
        result.append(pytest.param(spec, id=spec.name, marks=marks))
    return result


def _unless_refused(call: Callable[..., Any], *args: Any, may_be_refused: bool, **options: Any) -> Any:
    """Return the result of `call`, or None if it refuses its input with a ValueError and may do so."""
    try:
        return call(*args, **options)
    except ValueError:
        if may_be_refused:
            return None
        raise


########################################################################################
# Path data
########################################################################################


def _stored(spec: WalkSpec):
    """Return the stored walks, or None if walks without nodes are refused, which would be right as well."""
    return _unless_refused(
        adapter_paths.build_path_data,
        spec.nodes,
        spec.walks,
        spec.weights,
        spec.route,
        may_be_refused=spec.may_be_refused,
    )


@pytest.mark.parametrize("spec", _cases("walks", STORED))
def test_walks_come_out_as_put_in(spec):
    if (paths := _stored(spec)) is not None:
        assert_same(adapter_paths.path_walks(paths), spec.walks)


@pytest.mark.parametrize("spec", _cases("walk weights", STORED))
def test_walk_weights_come_out_as_put_in(spec):
    if (paths := _stored(spec)) is not None:
        assert_same(adapter_paths.path_weights(paths), spec.weights, spec.tol)


@pytest.mark.parametrize("spec", _cases("walk lengths", STORED))
def test_walk_lengths(spec):
    if (paths := _stored(spec)) is not None:
        assert_same(adapter_paths.path_lengths(paths), oracle_paths.walk_lengths(spec.walks))


@pytest.mark.parametrize("spec", _cases("walk edges", STORED))
def test_walk_edges(spec):
    if (paths := _stored(spec)) is not None:
        assert_same(adapter_paths.path_edges(paths), oracle_paths.walk_edges(spec.walks))


@pytest.mark.parametrize("spec", _cases("text without mapping", TEXT_WITHOUT_MAPPING))
def test_text_ids_without_a_mapping(spec):
    # undecided: make a mapping from the IDs, or refuse them with an error that says what is missing
    walks = (("anna", "ben"), ("ben", "zoe"))
    try:
        paths = adapter_paths.build_path_data(None, walks, (1.0, 2.0), spec.name)
    except (KeyError, TypeError, ValueError) as error:
        assert "anna" in str(error) or "mapping" in str(error), f"unclear message: {error}"
    else:
        assert_same(adapter_paths.path_walks(paths), walks)


@pytest.mark.parametrize("route", ["append_walk", "from_walks", "from_walks_table"])
def test_default_weight_is_one(route):
    paths = adapter_paths.build_path_data("abc", (("a", "b"), ("b", "c")), None, route)
    assert_same(adapter_paths.path_weights(paths), [1.0, 1.0])


@pytest.mark.parametrize("spec", _cases("unmatched weights", UNMATCHED_WEIGHTS))
def test_unmatched_weights_are_refused(spec):
    with pytest.raises(ValueError):
        _stored(spec)


@pytest.mark.parametrize("spec", _cases("unmatched counts", [Case("five_nodes_counted_as_four")]))
def test_unmatched_node_counts_are_refused(spec):
    with pytest.raises(ValueError):
        adapter_paths.store_unmatched_node_counts()


def test_flat_walks_without_node_counts_are_refused():
    with pytest.raises(ValueError):
        adapter_paths.store_flat_walks_without_node_counts()


@pytest.mark.parametrize("spec", _cases("mapped nodes", MAPPED))
def test_node_indices_map_to_ids(spec):
    # the first node, the last one and the first again
    nodes = spec.nodes or (0, 1, 2)
    indices = [0, len(nodes) - 1, 0]
    assert_same(adapter_paths.path_mapped_nodes(spec.nodes, indices), [nodes[i] for i in indices])


########################################################################################
# Path files
########################################################################################


def _read(spec: FileSpec):
    """Return the paths of a file, or None if a line without nodes is refused, which would be right as well."""
    return _unless_refused(
        adapter_paths.read_path_text,
        spec.text,
        weight=spec.weight,
        sep=spec.sep,
        may_be_refused=spec.may_be_refused,
    )


def _as_text(walks: Iterable[Iterable[Any]]) -> list[tuple[str, ...]]:
    """Return walks with text IDs; it is undecided whether an ID such as 10 in a file is text or a number."""
    return [tuple(str(node) for node in walk) for walk in walks]


@pytest.mark.parametrize("spec", _cases("file walks", FILES))
def test_walks_of_a_file(spec):
    walks, _ = oracle_paths.parse_path_text(spec.text, spec.weight, spec.sep)
    if (paths := _read(spec)) is not None:
        assert_same(_as_text(adapter_paths.path_walks(paths)), walks)


@pytest.mark.parametrize("spec", _cases("file weights", FILES))
def test_weights_of_a_file(spec):
    _, weights = oracle_paths.parse_path_text(spec.text, spec.weight, spec.sep)
    if (paths := _read(spec)) is not None:
        assert_same(adapter_paths.path_weights(paths), weights, spec.tol)


@pytest.mark.parametrize("spec", _cases("file edges", FILES))
def test_edges_of_a_file(spec):
    walks, _ = oracle_paths.parse_path_text(spec.text, spec.weight, spec.sep)
    if (paths := _read(spec)) is not None:
        assert_same(adapter_paths.path_edges(paths), oracle_paths.walk_edges(walks))


@pytest.mark.parametrize("spec", _cases("file nodes", FILES))
def test_nodes_of_a_file(spec):
    walks, _ = oracle_paths.parse_path_text(spec.text, spec.weight, spec.sep)
    if (paths := _read(spec)) is not None:
        (nodes,) = _as_text([adapter_paths.path_node_ids(paths)])
        assert_same(sorted(nodes), sorted({node for walk in walks for node in walk}))


@pytest.mark.parametrize("spec", _cases("file on disk", FILES_ON_DISK))
def test_file_on_disk(spec, tmp_path):
    content = b"a,b,c,2\nb,a,1\n"
    (tmp_path / spec.name).write_bytes(gzip.compress(content) if spec.name.endswith(".gz") else content)
    paths = adapter_paths.read_path_file(tmp_path / spec.name)
    assert_same(adapter_paths.path_walks(paths), [("a", "b", "c"), ("b", "a")])
    assert_same(adapter_paths.path_weights(paths), [2, 1])


def test_quoted_id_with_separator():
    paths = adapter_paths.read_path_text('"Hackl, J",b,2\n')
    assert_same(adapter_paths.path_walks(paths), [("Hackl, J", "b")])


def test_file_without_weights_read_with_weights_is_refused():
    with pytest.raises(ValueError):
        adapter_paths.read_path_text("a,b,c\nb,c\n", weight=True)


########################################################################################
# ID mapping
########################################################################################


def _mapping(spec: IdSpec):
    return adapter_paths.build_index_map(spec.ids, spec.added, spec.added_one_by_one)


@pytest.mark.parametrize("spec", _cases("number of IDs", IDS))
def test_number_and_kind_of_ids(spec):
    expected = {"ids": len(spec.all_ids), "tuples": any(isinstance(node, tuple) for node in spec.all_ids)}
    assert_same(adapter_paths.index_map_size(_mapping(spec)), expected)


def test_whether_a_mapping_has_ids():
    assert adapter_paths.index_map_has_ids(None) is False
    assert adapter_paths.index_map_has_ids(["a"]) is True


@pytest.mark.parametrize("spec", _cases("ID to index", IDS))
def test_id_to_index(spec):
    ids = spec.all_ids
    expected = {node: position for position, node in enumerate(ids)}
    assert_same(adapter_paths.index_map_index_of_each(_mapping(spec), ids), expected)


@pytest.mark.parametrize("spec", _cases("index to ID", IDS))
def test_index_to_id(spec):
    ids = spec.all_ids
    assert_same(adapter_paths.index_map_id_of_each(_mapping(spec), len(ids)), ids)


@pytest.mark.parametrize("spec", _cases("indices to IDs", IDS_NOT_EMPTY))
def test_indices_to_ids(spec):
    ids = spec.all_ids
    order = [len(ids) - 1, 0, len(ids) - 1]
    assert_same(adapter_paths.index_map_ids(_mapping(spec), order), [ids[i] for i in order])


@pytest.mark.parametrize("spec", _cases("IDs to indices", IDS_NOT_EMPTY))
def test_ids_to_indices_keep_the_shape(spec):
    ids = spec.all_ids
    last = len(ids) - 1
    nested = [[ids[last], ids[0]], [ids[0], ids[0]], [ids[last], ids[last]]]
    assert_same(adapter_paths.index_map_indices(_mapping(spec), nested), [[last, 0], [0, 0], [last, last]])


@pytest.mark.parametrize("spec", _cases("empty lookup", [Case(name) for name in EMPTY_LOOKUPS]))
def test_indices_of_no_ids_are_integers(spec):
    assert adapter_paths.index_map_empty_lookup_is_integer(EMPTY_LOOKUPS[spec.name])


@pytest.mark.parametrize("spec", _cases("duplicate IDs", DUPLICATE_IDS))
def test_duplicate_ids_are_refused(spec):
    with pytest.raises(ValueError):
        _mapping(spec)


@pytest.mark.parametrize("spec", _cases("mixed IDs", MIXED_IDS))
def test_ids_of_mixed_types_are_refused(spec):
    with pytest.raises((TypeError, ValueError)):
        _mapping(spec)


@pytest.mark.parametrize("ids, unknown", [(["a", "b"], "c"), ([10, 20], 0), ([("a", "b")], ("b", "a"))])
def test_unknown_id_is_refused(ids, unknown):
    mapping = adapter_paths.build_index_map(ids)
    with pytest.raises(KeyError):
        adapter_paths.index_map_index_of_each(mapping, [unknown])
    with pytest.raises(KeyError):
        adapter_paths.index_map_indices(mapping, [unknown])


@pytest.mark.parametrize("spec", _cases("list as ID", [Case("add_id")]))
def test_list_added_as_one_id(spec):
    mapping = adapter_paths.build_index_map([("a", "b")], added_one_by_one=(["b", "c"],))
    assert_same(adapter_paths.index_map_index_of_each(mapping, [("b", "c")]), {("b", "c"): 1})


########################################################################################
# Line graph
########################################################################################


def _weights(edges: list) -> list[float]:
    """Different weights in halves, not in the order of the edges."""
    return [1 + (7 * position % 19) / 2 for position in range(len(edges))]


@pytest.mark.parametrize("spec", _cases("line graph", zoo.static()))
def test_line_graph(spec):
    edges = oracle_paths.index_edges(spec, ordered=True)
    assert_same(adapter_paths.lifted_edges(edges, len(spec.nodes)), oracle_paths.line_graph(edges))


@pytest.mark.parametrize("spec", _cases("line graph, unsorted edges", UNSORTED))
def test_line_graph_of_unsorted_edges(spec):
    # undecided: support unsorted edges, or refuse them with a ValueError, as the documentation asks for sorted ones
    edges = oracle_paths.index_edges(spec, ordered=False)
    value = _unless_refused(adapter_paths.lifted_edges, edges, len(spec.nodes), may_be_refused=True)
    if value is not None:
        assert_same(value, oracle_paths.line_graph(edges))


@pytest.mark.parametrize("spec", _cases("weighted line graph, unsorted edges", UNSORTED))
def test_weighted_line_graph_of_unsorted_edges(spec):
    # a ValueError is right as well, see the test above
    edges = oracle_paths.index_edges(spec, ordered=False)
    weights = _weights(edges)
    value = _unless_refused(
        adapter_paths.lifted_weighted_edges, edges, weights, len(spec.nodes), "src", may_be_refused=True
    )
    if value is not None:
        assert_same(value, [(i, j, weights[i]) for i, j in oracle_paths.line_graph(edges)])


@pytest.mark.parametrize("spec", zoo.static(min_edges=1), ids=str)
def test_line_graph_without_number_of_nodes(spec):
    edges = oracle_paths.index_edges(spec, ordered=True)
    assert_same(adapter_paths.lifted_edges(edges, None), oracle_paths.line_graph(edges))


@pytest.mark.parametrize("spec", _cases("line graph, no edges", EMPTY_LIFTS))
def test_line_graph_without_edges_and_number_of_nodes(spec):
    if spec.name == "lift_order_edge_index":
        assert_same(adapter_paths.lifted_edges([], None), [])
    else:
        assert_same(adapter_paths.lifted_weighted_edges([], [], None, "src"), [])


@pytest.mark.parametrize("aggr", LIFT_AGGREGATIONS)
@pytest.mark.parametrize("spec", zoo.static(), ids=str)
def test_weighted_line_graph(spec, aggr):
    edges = oracle_paths.index_edges(spec, ordered=True)
    weights = _weights(edges)
    expected = [(i, j, oracle_paths.combine(weights[i], weights[j], aggr)) for i, j in oracle_paths.line_graph(edges)]
    assert_same(adapter_paths.lifted_weighted_edges(edges, weights, len(spec.nodes), aggr), expected)


@pytest.mark.parametrize("aggr", LIFT_AGGREGATIONS)
@pytest.mark.parametrize("spec", zoo.static(), ids=str)
def test_edge_values_from_nodes(spec, aggr):
    edges = oracle_paths.index_edges(spec, ordered=False)
    values = _weights(spec.nodes)
    expected = [oracle_paths.combine(values[u], values[v], aggr) for u, v in edges]
    assert_same(adapter_paths.edge_values_from_nodes(edges, values, aggr), expected)


def test_unknown_lift_aggregation_is_refused():
    with pytest.raises(ValueError):
        adapter_paths.edge_values_from_nodes([(0, 1)], [1.0, 2.0], "mean")


########################################################################################
# Higher orders
########################################################################################


def test_extended_node_sequences():
    # by hand: 012 -> 123 gives 0123, 123 -> 230 gives 1230
    sequences = [(0, 1, 2), (1, 2, 3), (2, 3, 0)]
    assert_same(adapter_paths.extended_node_sequences([(0, 1), (1, 2)], sequences), [(0, 1, 2, 3), (1, 2, 3, 0)])


@pytest.mark.parametrize("order", [1, 2, 3])
@pytest.mark.parametrize("spec", zoo.static(), ids=str)
def test_unweighted_higher_order_graph(spec, order):
    edges = oracle_paths.index_edges(spec, ordered=True)
    value = adapter_paths.higher_order_graph_of_order(edges, len(spec.nodes), order, None, "src")
    assert_same(value, oracle_paths.higher_order_graph(edges, len(spec.nodes), order, None, "src"))


@pytest.mark.parametrize("aggr", LIFT_AGGREGATIONS)
@pytest.mark.parametrize("order", [2, 3])
@pytest.mark.parametrize("spec", zoo.static(), ids=str)
def test_weighted_higher_order_graph(spec, order, aggr):
    edges = oracle_paths.index_edges(spec, ordered=True)
    weights = _weights(edges)
    value = adapter_paths.higher_order_graph_of_order(edges, len(spec.nodes), order, weights, aggr)
    assert_same(value, oracle_paths.higher_order_graph(edges, len(spec.nodes), order, weights, aggr))


@pytest.mark.parametrize("aggr", MERGE_AGGREGATIONS)
@pytest.mark.parametrize("order", [1, 2, 3])
@pytest.mark.parametrize("spec", zoo.static(), ids=str)
def test_merged_higher_order_graph(spec, order, aggr):
    edges = oracle_paths.index_edges(spec, ordered=True)
    weights = _weights(edges)
    value = adapter_paths.merged_higher_order_graph(edges, len(spec.nodes), order, weights, aggr)
    graph = oracle_paths.higher_order_graph(edges, len(spec.nodes), order, weights, "src")
    assert_same(value, oracle_paths.merged_graph(graph, aggr))


@pytest.mark.parametrize("order", [1, 2, 3])
@pytest.mark.parametrize("spec", zoo.static(), ids=str)
def test_merged_graph_without_weights_counts(spec, order):
    edges = oracle_paths.index_edges(spec, ordered=True)
    value = adapter_paths.merged_higher_order_graph(edges, len(spec.nodes), order, None, "sum")
    graph = oracle_paths.higher_order_graph(edges, len(spec.nodes), order, None, "src")
    assert_same(value, oracle_paths.merged_graph(graph, "sum"))


@pytest.mark.parametrize("min_num_nodes, num_nodes", [(None, 4), (2, 4), (6, 6)])
def test_merged_occurrences_of_first_order_nodes(min_num_nodes, num_nodes):
    # by hand: the walks 0-1-0-1 (weight 2) and 1-3 (weight 5); node 2 occurs in no walk
    value = adapter_paths.merged_occurrences(
        [(0, 1), (1, 2), (2, 3), (4, 5)], [(0,), (1,), (0,), (1,), (1,), (3,)], [2, 2, 2, 5], min_num_nodes
    )
    expected = {((0,), (1,)): 4, ((1,), (0,)): 2, ((1,), (3,)): 5}
    assert_same(value, {"nodes": [(node,) for node in range(num_nodes)], "edges": expected})


@pytest.mark.parametrize("aggr, merged", [("sum", 3.5), ("mean", 1.75), ("min", 0.5), ("max", 3.0)])
def test_merged_edge_attribute(aggr, merged):
    # by hand: 01 -> 12 occurs twice, with the values 0.5 and 3, and 12 -> 20 once
    edges, sequences = [(0, 1), (2, 3), (3, 4)], [(0, 1), (1, 2), (0, 1), (1, 2), (2, 0)]
    expected = {((0, 1), (1, 2)): merged, ((1, 2), (2, 0)): 7.0}
    assert_same(adapter_paths.merged_edge_attribute(edges, sequences, [0.5, 3.0, 7.0], aggr), expected)


def test_merging_nodes_of_order_zero_is_refused():
    with pytest.raises(ValueError):
        adapter_paths.merged_occurrences([(0, 1)], [(), ()])


########################################################################################


def test_known_failures_are_used():
    measures = {
        **dict.fromkeys(("walks", "walk weights", "walk lengths", "walk edges"), STORED),
        **dict.fromkeys(("file walks", "file weights", "file edges", "file nodes"), FILES),
        **dict.fromkeys(("number of IDs", "ID to index", "index to ID"), IDS),
        **dict.fromkeys(("indices to IDs", "IDs to indices"), IDS_NOT_EMPTY),
        "mixed IDs": MIXED_IDS,
        "text without mapping": TEXT_WITHOUT_MAPPING,
        "unmatched weights": UNMATCHED_WEIGHTS,
        "unmatched counts": [Case("five_nodes_counted_as_four")],
        "mapped nodes": MAPPED,
        "file on disk": FILES_ON_DISK,
        "empty lookup": [Case(name) for name in EMPTY_LOOKUPS],
        "duplicate IDs": DUPLICATE_IDS,
        "list as ID": [Case("add_id")],
        "line graph": zoo.static(),
        "line graph, unsorted edges": UNSORTED,
        "weighted line graph, unsorted edges": UNSORTED,
        "line graph, no edges": EMPTY_LIFTS,
    }
    assert_no_stale_entries(KNOWN_FAILURES, [(measure, s.name) for measure, specs in measures.items() for s in specs])
