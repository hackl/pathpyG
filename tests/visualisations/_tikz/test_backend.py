"""Unit tests for TikZ backend in pathpyG.visualisations."""

import os
import re
import shutil
import subprocess
import tempfile
from fractions import Fraction

import pandas as pd
import pytest
import torch

from pathpyG.core.graph import Graph
from pathpyG.core.temporal_graph import TemporalGraph
from pathpyG.visualisations._tikz.backend import TikzBackend
from pathpyG.visualisations.network_plot import NetworkPlot
from pathpyG.visualisations.temporal_network_plot import TemporalNetworkPlot
from pathpyG.visualisations.unfolded_network_plot import TimeUnfoldedNetworkPlot


def static_backend(edges, show_labels=True, **kwargs):
    """Backend for a static graph whose nodes lie on a zigzag line."""
    g = Graph.from_edge_list(edges)
    kwargs.setdefault("layout", {node: (float(i), float(i % 2)) for i, node in enumerate(g.nodes)})
    return TikzBackend(NetworkPlot(g, **kwargs), show_labels=show_labels)


def unfolded_backend(edges, show_labels=True, **kwargs):
    """Backend for a time-unfolded plot."""
    return TikzBackend(TimeUnfoldedNetworkPlot(TemporalGraph.from_edge_list(edges), **kwargs), show_labels=show_labels)


def vertex_names(tikz_code):
    """Names of all TikZ nodes, in the order in which they are drawn."""
    return re.findall(r"\]\{([^{}]*)\};$", tikz_code, re.MULTILINE)


def edge_ends(tikz_code):
    """Names of the two TikZ nodes of every edge."""
    return re.findall(r"^\s*\\Edge\[.*\]\(([^()]*)\)\(([^()]*)\);$", tikz_code, re.MULTILINE)


def edge_ends_without(tikz_code, missing):
    """Ends of the edges except the one whose value is missing: pandas 3 leaves it out, pandas 2 writes `nan` for it."""
    return [ends for ends in edge_ends(tikz_code) if ends != missing]


def labels(tikz_code):
    """TeX code of all labels, without the dollar signs and the braces around them."""
    return re.findall(r"label=\{\$(.*?)\$\},(?=fontsize=)", tikz_code)


def has_tex():
    """Whether a picture can be compiled on this machine."""
    if not all(shutil.which(program) for program in ("latexmk", "pdflatex", "kpsewhich")):
        return False
    return subprocess.run(["kpsewhich", "tikz-network.sty"], capture_output=True).returncode == 0


needs_tex = pytest.mark.skipif(not has_tex(), reason="needs a TeX installation with tikz-network")


def test_supports_unfolded_network_plot():
    """Test that TikZ backend supports TimeUnfoldedNetworkPlot."""
    tg = TemporalGraph.from_edge_list(
        [("a", "b", 1), ("b", "c", 2), ("c", "a", 3)]
    )
    unfolded_plot = TimeUnfoldedNetworkPlot(tg)

    backend = TikzBackend(unfolded_plot, show_labels=True)
    assert backend.data is unfolded_plot.data
    assert backend.config is unfolded_plot.config
    assert backend.show_labels is True
    assert backend._kind == "unfolded"


class TestTikzBackendInitialization:
    """Test TikZ backend initialization and validation."""

    def setup_method(self):
        """Create test graph and plot."""
        self.g = Graph.from_edge_list([("a", "b"), ("b", "c"), ("c", "a")])
        self.plot = NetworkPlot(self.g, layout="spring")

    def test_backend_accepts_network_plot(self):
        """Test that TikZ backend initializes with NetworkPlot."""
        backend = TikzBackend(self.plot, show_labels=True)
        assert backend.data is self.plot.data
        assert backend.config is self.plot.config
        assert backend.show_labels is True
        assert backend._kind == "static"

    def test_backend_with_labels_disabled(self):
        """Test initialization with labels disabled."""
        backend = TikzBackend(self.plot, show_labels=False)
        assert backend.show_labels is False

    def test_backend_rejects_temporal_network_plot(self):
        """Test that TikZ backend rejects TemporalNetworkPlot."""
        from pathpyG.core.temporal_graph import TemporalGraph

        tg = TemporalGraph.from_edge_list(
            [("a", "b", 1), ("b", "c", 2), ("c", "a", 3)]
        )
        temporal_plot = TemporalNetworkPlot(tg)

        with pytest.raises(ValueError, match="not supported by Tikz backend"):
            TikzBackend(temporal_plot, show_labels=True)


class TestTikzBackendTexGeneration:
    """Test TeX and TikZ code generation."""

    def setup_method(self):
        """Create test graph and backend."""
        self.g = Graph.from_edge_list([("a", "b"), ("b", "c")])
        self.plot = NetworkPlot(self.g, layout="spring")
        self.backend = TikzBackend(self.plot, show_labels=True)

    def test_to_tikz_generates_node_commands(self):
        """Test that to_tikz generates Vertex commands for nodes."""
        tikz_code = self.backend.to_tikz()
        assert "\\Vertex[" in tikz_code
        # Should have commands for all three nodes
        assert tikz_code.count("\\Vertex[") == 3

    def test_to_tikz_generates_edge_commands(self):
        """Test that to_tikz generates Edge commands."""
        tikz_code = self.backend.to_tikz()
        assert "\\Edge[" in tikz_code
        assert tikz_code.count("\\Edge[") == 2

    def test_to_tikz_includes_node_labels_when_enabled(self):
        """Test that node labels appear when show_labels=True."""
        backend = TikzBackend(self.plot, show_labels=True)
        tikz_code = backend.to_tikz()
        assert "label=" in tikz_code
        # Node names should be in labels
        assert "a" in tikz_code
        assert "b" in tikz_code
        assert "c" in tikz_code

    def test_to_tikz_excludes_labels_when_disabled(self):
        """Test that labels are excluded when show_labels=False."""
        backend = TikzBackend(self.plot, show_labels=False)
        tikz_code = backend.to_tikz()
        assert "label=" not in tikz_code

    def test_to_tikz_includes_color_styling(self):
        """Test that color information is included."""
        # Node color
        plot = NetworkPlot(self.g, node_color="#ff0000")
        backend = TikzBackend(plot, show_labels=False)
        tikz_code = backend.to_tikz()
        assert "color=" in tikz_code or "RGB" in tikz_code

        # Edge color
        plot = NetworkPlot(self.g, edge_color="#0000ff")
        backend = TikzBackend(plot, show_labels=False)
        tikz_code = backend.to_tikz()
        assert "color=" in tikz_code or "RGB" in tikz_code

    def test_to_tikz_includes_size_information(self):
        """Test that size information is included."""
        tikz_code = self.backend.to_tikz()
        assert "size=" in tikz_code

    def test_to_tikz_includes_opacity(self):
        """Test that opacity information is included."""
        plot = NetworkPlot(self.g, node_opacity=0.03, edge_opacity=0.05)
        backend = TikzBackend(plot, show_labels=False)
        tikz_code = backend.to_tikz()
        assert "opacity=" in tikz_code
        assert "0.03" in tikz_code
        assert "0.05" in tikz_code

    def test_to_tikz_includes_position_coordinates(self):
        """Test that x,y coordinates are included."""
        tikz_code = self.backend.to_tikz()
        assert "x=" in tikz_code
        assert "y=" in tikz_code

    def test_to_tikz_directed_graph_includes_bend(self):
        """Test that directed graphs have bend/Direct options."""
        g_directed = Graph.from_edge_list([("a", "b"), ("b", "c")])
        plot_directed = NetworkPlot(g_directed, layout="spring")
        backend = TikzBackend(plot_directed, show_labels=False)
        tikz_code = backend.to_tikz()
        assert "bend=" in tikz_code or "Direct" in tikz_code

    def test_to_tex_generates_complete_document(self):
        """Test that to_tex generates a complete LaTeX document."""
        tex_code = self.backend.to_tex()
        assert "\\documentclass" in tex_code
        assert "\\begin{document}" in tex_code
        assert "\\end{document}" in tex_code
        assert "\\Vertex[" in tex_code
        assert "\\Edge[" in tex_code

    def test_to_tex_includes_tikz_network_package(self):
        """Test that the template includes tikz-network package."""
        tex_code = self.backend.to_tex()
        assert "tikz" in tex_code.lower()

    def test_to_tex_includes_dimensions(self):
        """Test that document dimensions are included."""
        tex_code = self.backend.to_tex()
        # Should have width/height specifications
        assert "width" in tex_code.lower()
        assert "height" in tex_code.lower()


class TestTikzBackendSaveOperation:
    """Test save functionality for different formats."""

    def setup_method(self):
        """Create test graph, plot, and temporary directory."""
        self.g = Graph.from_edge_list([("a", "b"), ("b", "c")])
        self.plot = NetworkPlot(self.g, layout="spring")
        self.backend = TikzBackend(self.plot, show_labels=True)
        self.temp_dir = tempfile.mkdtemp()

    def teardown_method(self):
        """Clean up temporary directory."""
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)

    def test_save_tex_file(self):
        """Test saving to .tex format."""
        filepath = os.path.join(self.temp_dir, "test.tex")
        self.backend.save(filepath)
        assert os.path.exists(filepath)

        # Verify file content
        with open(filepath, "r") as f:
            content = f.read()
        assert "\\documentclass" in content
        assert "\\Vertex[" in content

    def test_save_unsupported_format_raises(self):
        """Test that unsupported formats raise NotImplementedError."""
        filepath = os.path.join(self.temp_dir, "test.png")
        with pytest.raises(NotImplementedError):
            self.backend.save(filepath)


class TestTikzBackendLatexSymbolReplacement:
    """Test LaTeX symbol replacement in node labels."""

    def setup_method(self):
        """Create backend for testing."""
        g = Graph.from_edge_list([("a", "b"), ("b", "c")])
        plot = NetworkPlot(g, layout="spring")
        self.backend = TikzBackend(plot, show_labels=True)

    def test_arrow_symbol_replacement(self):
        """Test that arrow symbols are replaced with LaTeX commands."""
        self.backend.config["separator"] = "->"
        result = self.backend._replace_with_LaTeX_math_symbol("a->b")
        assert "\\to" in result

    def test_double_arrow_symbol_replacement(self):
        """Test double arrow replacement."""
        self.backend.config["separator"] = "=>"
        result = self.backend._replace_with_LaTeX_math_symbol("a=>b")
        assert "\\Rightarrow" in result

    def test_bidirectional_arrow_replacement(self):
        """Test bidirectional arrow replacement."""
        self.backend.config["separator"] = "<->"
        result = self.backend._replace_with_LaTeX_math_symbol("a<->b")
        assert "\\leftrightarrow" in result

    def test_inequality_symbol_replacement(self):
        """Test inequality symbol replacement."""
        self.backend.config["separator"] = "!="
        result = self.backend._replace_with_LaTeX_math_symbol("a!=b")
        assert "\\neq" in result

    def test_no_replacement_for_regular_labels(self):
        """Test that regular labels are unchanged."""
        result = self.backend._replace_with_LaTeX_math_symbol("node_123")
        assert result == "node_123"


class TestTikzBackendEdgeCases:
    """Test edge cases and error handling."""

    def test_empty_graph(self):
        """Test backend with an empty graph."""
        g = Graph.from_edge_list([])
        plot = NetworkPlot(g, layout=None)
        backend = TikzBackend(plot, show_labels=False)
        tikz_code = backend.to_tikz()
        # Should generate valid TikZ even if empty
        assert isinstance(tikz_code, str)

    def test_higher_order_network_with_separators(self):
        """Test higher-order networks with custom separators."""
        from pathpyG.core.index_map import IndexMap
        from pathpyG.core.multi_order_model import MultiOrderModel
        from pathpyG.core.path_data import PathData

        paths = PathData(IndexMap(["a", "b", "c", "d"]))
        paths.append_walks(
            [["a", "b", "c"], ["b", "c", "d"], ["a", "b", "d"]], weights=[1, 1, 1]
        )
        ho_g = MultiOrderModel.from_path_data(paths, max_order=2).layers[2]

        plot = NetworkPlot(ho_g, layout="spring")
        backend = TikzBackend(plot, show_labels=True)
        tikz_code = backend.to_tikz()

        # Should generate valid TikZ for higher-order nodes
        assert "\\Vertex[" in tikz_code
        assert isinstance(tikz_code, str)
        assert "\\to" in tikz_code


class TestTikzBackendNodeNames:
    """The name of a TikZ node is never raw text from the graph."""

    def test_plain_names_are_kept(self):
        """Letters and digits stay the name of the node, also joined by an arrow."""
        code = static_backend([("a", "B2"), ("B2", "10"), ("10", "a->b")]).to_tikz()
        assert set(vertex_names(code)) == {"a", "B2", "10", "a->b"}
        assert set(edge_ends(code)) == {("a", "B2"), ("B2", "10"), ("10", "a->b")}

    def test_graph_without_node_ids(self):
        """The nodes of a graph without IDs are integers, and their numbers are the names."""
        graph = Graph.from_edge_index(torch.tensor([[0, 1, 2], [1, 2, 0]]))
        layout = {0: (0.0, 0.0), 1: (1.0, 0.5), 2: (0.5, 1.0)}
        for show_labels in (True, False):
            code = TikzBackend(NetworkPlot(graph, layout=layout), show_labels=show_labels).to_tikz()
            assert vertex_names(code) == ["0", "1", "2"]
            assert edge_ends(code) == [("0", "1"), ("1", "2"), ("2", "0")]

    @pytest.mark.parametrize(
        "name",
        [
            "30:1",
            "0,1",
            "1.5",
            "a.north",
            "a_b",
            "a b",
            "a-b",
            "node--0",
            "-1",
            "a->",
            "a\n",
            "a)(b",
            "Z\u00fcrich",
            "\u65e5\u672c",
            "\u0661",
            "\\alpha",
            "",
        ],
    )
    @pytest.mark.parametrize("show_labels", [True, False])
    def test_other_names_are_generated(self, name, show_labels):
        """Any other node gets a generated name, and its edges use it."""
        code = static_backend([("a", name), (name, "c")], show_labels=show_labels).to_tikz()
        names = vertex_names(code)
        assert len(names) == len(set(names)) == 3
        (generated,) = set(names) - {"a", "c"}
        assert re.fullmatch(r"node--[0-9]+", generated)
        assert set(edge_ends(code)) == {("a", generated), (generated, "c")}

    def test_generated_names_do_not_collide(self):
        """A node that looks like a generated name does not take the name of another node."""
        nodes = ["node--0", "node--1", "node--2", "node--3", "1.5", "a.b", "node"]
        names = vertex_names(static_backend(list(zip(nodes[:-1], nodes[1:]))).to_tikz())
        assert len(names) == len(set(names)) == len(nodes)

    def test_nodes_with_the_same_text_get_different_names(self):
        """Two higher-order nodes whose joined names are equal do not share a TikZ name."""
        backend = static_backend([("a", "b"), ("b", "c")])
        nodes = backend.data["nodes"]
        nodes.index = ["a", "b", "b"]
        names = vertex_names(backend.to_tikz())
        assert len(names) == len(set(names)) == 3

    def test_unfolded_names_separate_node_and_time(self):
        """Node 1 at time 10 and node 11 at time 0 are different TikZ nodes."""
        code = unfolded_backend([("1", "11", t) for t in range(12)]).to_tikz()
        names = vertex_names(code)
        assert len(names) == len(set(names))
        assert {"1-10", "11-0"} <= set(names)
        assert edge_ends(code) == [(f"1-{t}", f"11-{t + 1}") for t in range(12)]

    def test_unfolded_names_are_generated(self):
        """No text of a node reaches the names of a time-unfolded plot, hidden nodes included."""
        code = unfolded_backend([("a.b", "c", 0), ("c", "x{y", 1), ("x{y", "a.b", 2)]).to_tikz()
        names = vertex_names(code)
        assert len(names) == len(set(names)) == code.count("\\Vertex[")
        assert all(re.fullmatch(r"(label_|time_)?(c-[0-9]+|node--[0-9]+)", name) for name in names)
        assert {end for edge in edge_ends(code) for end in edge} <= set(names)


LITERAL_LABELS = {
    "a": "a",
    "Node7": "Node7",
    "2024-01-01": "2024-01-01",
    "1.5": "1.5",
    "x_1": r"x\_1",
    "x^2": r"x\mbox{\normalfont\textasciicircum}2",
    "New York": r"New\ York",
    "a\nb\tc": r"a\ b\ c",
    "50%": r"50\%",
    "#1": r"\#1",
    "a&b": r"a\&b",
    "$x$": r"\$x\$",
    "{x}": r"\{x\}",
    "~": r"{\sim}",
    r"\alpha": r"{\backslash}alpha",
    r"\immediate\write18{touch MARK}": r"{\backslash}immediate{\backslash}write18\{touch\ MARK\}",
    "^^5c": r"\mbox{\normalfont\textasciicircum}\mbox{\normalfont\textasciicircum}5c",
    "a,b": "a{,}b",
    "a]b": "a{]}b",
    "a=b": "a{=}b",
    "a:b": "a{:}b",
    "it's": r"it\mbox{\normalfont\textquoteright}s",
    "`": r"\mbox{\normalfont\textquoteleft}",
    '"': r"\mbox{\normalfont\char34}",
    "Z\u00fcrich": "Z\\mbox{\\normalfont\\textit{\u00fc}}rich",
    "": "",
}


class TestTikzBackendLabels:
    """Every label is shown literally."""

    @pytest.mark.parametrize("name", LITERAL_LABELS)
    def test_static_labels_are_escaped(self, name):
        """The label of a node is printed as its name, whatever TeX makes of the characters."""
        code = static_backend([(name, "other")]).to_tikz()
        assert set(labels(code)) == {LITERAL_LABELS[name], "other"}

    @pytest.mark.parametrize("name", LITERAL_LABELS)
    def test_unfolded_labels_are_escaped(self, name):
        """The labels of a time-unfolded plot are written in a second place."""
        code = unfolded_backend([(name, "other", 0), ("other", name, 1)]).to_tikz()
        assert sorted(labels(code)) == sorted([LITERAL_LABELS[name], "other", "0", "1"])

    def test_every_ascii_character_is_escaped_or_harmless(self):
        """No printable character with a meaning in TeX is left without an escape."""
        for character in map(chr, range(32, 127)):
            (label,) = set(labels(static_backend([(character, "other")]).to_tikz())) - {"other"}
            rest = re.sub(r"\\(backslash|sim|mbox\{\\normalfont\\(text[a-z]+|char34)\}|[{}$%#&_ ])", "", label)
            assert not set(rest) & set("\\$%#&_^~'`\"")

    def test_labels_of_plain_names_do_not_change(self):
        """Letters and digits give the same TeX as before, except for a pair of braces."""
        code = static_backend([("a", "b1")]).to_tikz()
        assert "\\Vertex[label={$a$},fontsize=\\fontsize{9}{10}\\selectfont," in code
        assert "\\Vertex[label={$b1$},fontsize=\\fontsize{9}{10}\\selectfont," in code

    @pytest.mark.parametrize(
        ("separator", "symbol"),
        [("->", r"\to "), (" -> ", r"\to "), ("=>", r"\Rightarrow "), ("!=", r"\neq "), ("|", "|"), ("_", r"\_")],
    )
    def test_higher_order_labels(self, separator, symbol):
        """The parts of a higher-order node are escaped, the separator becomes its symbol."""
        name = separator.join(["a%", "x=y", r"\b"])
        code = static_backend([(name, "other")], separator=separator).to_tikz()
        assert set(labels(code)) == {symbol.join([r"a\%", "x{=}y", r"{\backslash}b"]), "other"}

    @needs_tex
    def test_labels_compile(self, tmp_path):
        """TeX prints all these labels and runs none of them."""
        names = list(LITERAL_LABELS)
        target = tmp_path / "labels.pdf"
        static_backend(list(zip(names[:-1], names[1:]))).save(str(target))
        assert target.read_bytes().startswith(b"%PDF")


@pytest.fixture
def temporary_folders(tmp_path, monkeypatch):
    """Start in an empty folder and let all temporary folders be created in another one."""
    start = tmp_path / "start"
    folders = tmp_path / "temporary"
    start.mkdir()
    folders.mkdir()
    monkeypatch.chdir(start)
    monkeypatch.setattr(tempfile, "tempdir", str(folders))
    return folders


@pytest.fixture
def programs(monkeypatch):
    """Replace the started programs: record their arguments and write their results."""
    calls = []
    failing = {}

    def check_output(command, **kwargs):
        calls.append((list(command), open("default.tex").read()))
        if command[0] in failing:
            raise failing[command[0]]
        suffix = {"latexmk": "pdf" if "--pdf" in command else "dvi", "dvisvgm": "svg"}[command[0]]
        with open(f"default.{suffix}", "w") as result:
            result.write("<svg xmlns='http://www.w3.org/2000/svg'/>")

    monkeypatch.setattr(subprocess, "check_output", check_output)
    return calls, failing


class TestTikzBackendRepeatedAndFailedRuns:
    """A plot can be saved again, and a failure leaves nothing behind."""

    @pytest.mark.parametrize("make_backend", [static_backend, unfolded_backend])
    def test_to_tex_twice(self, make_backend):
        """The stored data stay as they are, so a second call gives the same result."""
        edges = [("a", "b"), ("b", "c")] if make_backend is static_backend else [("a", "b", 1), ("b", "c", 2)]
        backend = make_backend(edges, node_color="red", edge_color="#00ff00")
        before = {key: frame.copy() for key, frame in backend.data.items()}
        first = backend.to_tex()
        assert backend.to_tex() == first
        for key, frame in before.items():
            assert backend.data[key].equals(frame)

    def test_save_after_to_tex_and_save_twice(self, temporary_folders, programs):
        """to_tex, a tex file, a PDF file and an SVG file from the same plot."""
        backend = static_backend([("a", "b")])
        tex = backend.to_tex()
        for filename in ("one.tex", "two.pdf", "three.svg", "four.pdf"):
            backend.save(filename)
            assert os.path.exists(filename)
        assert open("one.tex").read() == tex
        assert [source for _, source in programs[0]] == [tex] * 4
        assert os.listdir(temporary_folders) == []

    @pytest.mark.parametrize(("suffix", "program"), [("pdf", "latexmk"), ("svg", "latexmk"), ("svg", "dvisvgm")])
    @pytest.mark.parametrize(
        "error", [subprocess.CalledProcessError(1, "x", output=b"! error"), FileNotFoundError("x"), KeyboardInterrupt()]
    )
    def test_failed_program(self, temporary_folders, programs, suffix, error, program):
        """The working directory is restored if a program fails or is missing."""
        before = os.getcwd()
        programs[1][program] = error
        expected = AttributeError if isinstance(error, subprocess.CalledProcessError) else type(error)
        with pytest.raises(expected):
            static_backend([("a", "b")]).save(f"plot.{suffix}")
        assert os.getcwd() == before
        assert os.listdir(temporary_folders) == []
        assert os.listdir(before) == []

    @pytest.mark.parametrize(("suffix", "program"), [("pdf", "latexmk"), ("svg", "latexmk"), ("svg", "dvisvgm")])
    def test_failed_program_shows_its_output(self, temporary_folders, programs, suffix, program):
        """The error holds the output of the program, also if TeX cuts a character of several bytes in two."""
        output = "! Missing $ inserted für".encode()[:-1] + b"\xc3\n"
        programs[1][program] = subprocess.CalledProcessError(1, program, output=output)
        with pytest.raises(AttributeError, match=rf"{program} \w+ failed with output:\n! Missing \$ inserted fü"):
            static_backend([("a", "b")]).save(f"plot.{suffix}")

    @pytest.mark.parametrize("suffix", ["pdf", "svg"])
    def test_failed_source(self, temporary_folders, programs, suffix):
        """The same if the TeX source cannot be built, before any program starts."""
        before = os.getcwd()
        backend = static_backend([("a", "b")], width="wide")
        with pytest.raises(ValueError):
            backend.save(f"plot.{suffix}")
        assert os.getcwd() == before
        assert os.listdir(temporary_folders) == []
        assert programs[0] == []

    @pytest.mark.parametrize("suffix", ["pdf", "svg"])
    def test_failed_copy(self, temporary_folders, programs, suffix):
        """The temporary folder is removed if the target cannot be written."""
        with pytest.raises(FileNotFoundError):
            static_backend([("a", "b")]).save(f"missing/plot.{suffix}")
        assert os.listdir(temporary_folders) == []

    def test_failed_source_keeps_an_existing_tex_file(self, temporary_folders):
        """An existing file is not emptied if the new source cannot be built."""
        with open("plot.tex", "w") as existing:
            existing.write("existing")
        with pytest.raises(ValueError):
            static_backend([("a", "b")], width="wide").save("plot.tex")
        assert open("plot.tex").read() == "existing"

    def test_show_removes_the_temporary_folder(self, temporary_folders, programs, monkeypatch):
        """Showing a plot cleans up, also if the browser cannot be opened."""
        from pathpyG.visualisations._tikz import backend as module

        def fail(url):
            raise OSError("no browser")

        monkeypatch.setitem(module.config, "environment", {"interactive": False})
        opened = []
        monkeypatch.setattr(module.webbrowser, "open", opened.append)
        backend = static_backend([("a", "b")])
        backend.show()
        assert len(opened) == 1
        monkeypatch.setattr(module.webbrowser, "open", fail)
        with pytest.raises(OSError, match="no browser"):
            backend.show()
        assert os.listdir(temporary_folders) == []

    @needs_tex
    def test_compile_twice(self, temporary_folders):
        """The same with the real compiler."""
        backend = static_backend([("a", "b")])
        backend.save("one.pdf")
        backend.save("two.pdf")
        assert os.path.getsize("one.pdf") > 0
        assert os.path.getsize("two.pdf") > 0
        assert os.listdir(temporary_folders) == []


class TestTikzBackendShellCommands:
    """TeX may not start programs while it compiles a picture."""

    @pytest.mark.parametrize("suffix", ["pdf", "svg"])
    def test_compiler_runs_without_shell_commands(self, temporary_folders, programs, suffix):
        """Both formats switch shell commands off."""
        static_backend([("a", "b")]).save(f"plot.{suffix}")
        (command, *_) = [command for command, _ in programs[0] if command[0] == "latexmk"]
        assert "-no-shell-escape" in command
        assert not {"-shell-escape", "--shell-escape", "-enable-write18", "--enable-write18"} & set(command)

    @needs_tex
    @pytest.mark.parametrize("suffix", ["pdf", "svg"])
    def test_shell_command_does_not_run(self, temporary_folders, tmp_path, suffix, monkeypatch):
        """A shell command that reaches the TeX source in some way has no effect."""
        if suffix == "svg" and not shutil.which("dvisvgm"):
            pytest.skip("needs dvisvgm")
        marker = tmp_path / "MARKER"
        backend = static_backend([("a", "b")])
        source = backend.to_tex()
        command = rf"\immediate\write18{{touch \detokenize{{{marker}}}}}"
        source = source.replace(r"\begin{document}", command + "\n" + r"\begin{document}")
        monkeypatch.setattr(backend, "to_tex", lambda: source)
        backend.save(f"plot.{suffix}")
        assert os.path.exists(f"plot.{suffix}")
        assert not marker.exists()


INJECTION = r"2,style={/utils/exec={\immediate\write18{touch MARKER}}}"


class TestTikzBackendValues:
    """Only numbers and colors are written into the TeX source."""

    @pytest.mark.parametrize(
        "value",
        [2, 2.5, 0, 1e-07, "2", "2.5", ".5", "2.", "1e-1", "-1", " 2 ", "2mm", "2 mm", "1.5pt", "2ex", "1em", "10sp"]
        + ["0.1cm", "0.1in", "2bp", "1pc", "1dd", "1cc", "2px", "1nd", "1nc"],
    )
    def test_numbers_and_units_are_written_as_they_are(self, value):
        """A number or a number with a unit gives the same TeX as before."""
        tex = static_backend(
            [("a", "b")], edge_size=value, edge_opacity=value, node_opacity=value, margin=value
        ).to_tex()
        assert f"lw={value},opacity={value}](a)(b);" in tex
        assert f"opacity={value},style={{draw opacity={value}}}," in tex
        assert f"{{0.5 + {value}}}" in tex

    @pytest.mark.parametrize(
        "value",
        [INJECTION, "1+1", "0.5*2", "1/2", r"1.5\pgflinewidth", "thick", "2 miles", "2,5", "", "nan", "inf", "2mm 3"]
        + ["--2", "\u0662", float("inf"), True],
    )
    @pytest.mark.parametrize(
        ("attribute", "message"),
        [
            ("edge_size", "edge_size"),
            ("edge_weight", "edge_size"),
            ("edge_opacity", "edge_opacity"),
            ("node_size", "node_size"),
            ("node_opacity", "node_opacity"),
            ("margin", "margin"),
        ],
    )
    def test_other_values_are_refused(self, attribute, message, value):
        """Any other text is TeX code. The error names the attribute and the value."""
        with pytest.raises(ValueError, match=message) as error:
            static_backend([("a", "b"), ("b", "c")], **{attribute: value}).to_tex()
        assert repr(value) in str(error.value)

    @pytest.mark.parametrize("value", ["2", "2mm"])
    def test_node_size_is_not_a_text(self, value):
        """The size of a node is scaled, which is not possible with a text or a unit."""
        with pytest.raises(ValueError, match="node_size") as error:
            static_backend([("a", "b")], node_size=value).to_tikz()
        assert repr(value) in str(error.value)

    def test_fractions_are_numbers(self):
        """A fraction gives the same TeX as the decimal number, not the text 1/2."""
        names = ("edge_size", "edge_opacity", "node_opacity", "node_size", "margin")
        fraction, decimal = (
            static_backend([("a", "b"), ("b", "c")], **dict.fromkeys(names, value)).to_tex()
            for value in (Fraction(31, 2), 15.5)
        )
        assert fraction == decimal
        assert "lw=15.5,opacity=15.5]" in fraction

    def test_fractions_among_other_values(self):
        """A fraction does not change how the other values are written, missing ones included."""
        edges = [("a", "b"), ("b", "c"), ("c", "a")]
        code = static_backend(
            edges, edge_size=[Fraction(1, 2), None, "2mm"], node_size=[Fraction(31, 2), 10, 12]
        ).to_tikz()
        assert edge_ends_without(code, ("b", "c")) == [("a", "b"), ("c", "a")]
        assert "lw=0.5," in code
        assert "lw=2mm," in code
        assert f"size={15.5 * 0.075}," in code

    @pytest.mark.parametrize("attribute", ["edge_size", "edge_opacity", "node_opacity"])
    def test_every_value_is_checked(self, attribute):
        """One wrong value among correct and missing ones is enough."""
        with pytest.raises(ValueError, match=attribute):
            static_backend([("a", "b"), ("b", "c"), ("c", "a")], **{attribute: ["2", None, INJECTION]}).to_tikz()

    def test_edge_weight_of_the_graph_is_checked(self):
        """The weights come from the data, for example from a CSV file."""
        from pathpyG.io.pandas import df_to_graph

        graph = df_to_graph(pd.DataFrame({"v": ["a", "b"], "w": ["b", "c"], "edge_weight": [INJECTION, "2"]}))
        with pytest.raises(ValueError, match="edge_weight"):
            TikzBackend(NetworkPlot(graph), show_labels=True).to_tikz()

    def test_edge_weight_as_number(self):
        """Numeric weights are written as before."""
        graph = Graph.from_edge_list([("a", "b"), ("b", "c")])
        graph.data["edge_weight"] = torch.tensor([1.0, 2.5])
        code = TikzBackend(NetworkPlot(graph), show_labels=True).to_tikz()
        assert "lw=1.0," in code
        assert "lw=2.5," in code

    @pytest.mark.parametrize("attribute", ["edge_size", "edge_opacity"])
    def test_missing_number_behaves_as_before(self, attribute):
        """A missing size or opacity is not an error in this version."""
        code = static_backend([("a", "b"), ("b", "c"), ("c", "a")], **{attribute: [1, None, 2]}).to_tikz()
        assert edge_ends_without(code, ("b", "c")) == [("a", "b"), ("c", "a")]

    @pytest.mark.parametrize("attribute", ["node_color", "edge_color"])
    @pytest.mark.parametrize(
        ("color", "written"),
        [("red", "255, 0, 0"), ("#00ff00", "0, 255, 0"), ("#F0F", "255, 0, 255"), ((1, 2, 3), "1, 2, 3")],
    )
    def test_colors(self, attribute, color, written):
        """Colors give the same TeX as before."""
        code = static_backend([("a", "b")], **{attribute: color}).to_tikz()
        assert f"RGB,color={{{written}}}," in code

    @pytest.mark.parametrize("attribute", ["node_color", "edge_color"])
    @pytest.mark.parametrize("color", ["#abcd", "#11223344"])
    def test_colors_with_opacity_are_accepted(self, attribute, color):
        """Colors with four or eight hexadecimal digits are no error."""
        code = static_backend([("a", "b")], **{attribute: color}).to_tikz()
        assert edge_ends(code) == [("a", "b")]

    @pytest.mark.parametrize("attribute", ["node_color", "edge_color"])
    @pytest.mark.parametrize("color", ["#" + INJECTION, "#", "#12", "#12345", "#gg0000", "#+1+1+1", "##ff0000", "#ff0000\n"])
    @pytest.mark.parametrize("other", ["red", None])
    def test_wrong_colors_are_refused(self, attribute, color, other):
        """Every color is checked, also if another one is missing."""
        with pytest.raises(ValueError, match=attribute) as error:
            static_backend([("a", "b"), ("b", "c"), ("c", "a")], **{attribute: [color, other, "red"]}).to_tikz()
        assert repr(color) in str(error.value)

    @pytest.mark.parametrize("attribute", ["node_color", "edge_color"])
    @pytest.mark.parametrize("colors", [["red", None, "red"], None])
    def test_missing_color_is_refused(self, attribute, colors):
        """With a missing color, the others were written as raw text."""
        with pytest.raises(ValueError, match=attribute):
            static_backend([("a", "b"), ("b", "c"), ("c", "a")], **{attribute: colors}).to_tikz()

    def test_unfolded_values_are_checked(self):
        """The check covers time-unfolded plots as well."""
        edges = [("a", "b", 1), ("b", "c", 2)]
        for attribute in ("edge_size", "edge_opacity", "node_size", "node_opacity"):
            with pytest.raises(ValueError, match=attribute):
                unfolded_backend(edges, **{attribute: INJECTION}).to_tikz()
        for attribute in ("edge_color", "node_color"):
            with pytest.raises(ValueError, match=attribute):
                unfolded_backend(edges, **{attribute: "#" + INJECTION}).to_tikz()

    def test_class_options_stay_tex_code(self):
        """The option latex_class_options is TeX on purpose."""
        assert r"\documentclass[border=2mm]{standalone}" in static_backend(
            [("a", "b")], latex_class_options="border=2mm"
        ).to_tex()
