"""Unit tests for D3.js backend in pathpyG.visualisations."""

import http.client
import json
import os
import re
import ssl
import sys
import tempfile
import urllib.error
from html.parser import HTMLParser
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from pathpyG import config
from pathpyG.core.graph import Graph
from pathpyG.core.index_map import IndexMap
from pathpyG.core.multi_order_model import MultiOrderModel
from pathpyG.core.path_data import PathData
from pathpyG.core.temporal_graph import TemporalGraph
from pathpyG.visualisations._d3js import backend as d3js_backend
from pathpyG.visualisations._d3js.backend import D3jsBackend
from pathpyG.visualisations.network_plot import NetworkPlot
from pathpyG.visualisations.plot_function import plot
from pathpyG.visualisations.temporal_network_plot import TemporalNetworkPlot
from pathpyG.visualisations.unfolded_network_plot import TimeUnfoldedNetworkPlot


def test_supports_unfolded_network_plot():
    """Test that D3js backend supports TimeUnfoldedNetworkPlot."""
    tg = TemporalGraph.from_edge_list(
        [("a", "b", 1), ("b", "c", 2), ("c", "a", 3)]
    )
    unfolded_plot = TimeUnfoldedNetworkPlot(tg)

    backend = D3jsBackend(unfolded_plot, show_labels=True)
    assert backend.data is unfolded_plot.data
    assert backend.config is unfolded_plot.config
    assert backend.show_labels is True
    assert backend._kind == "unfolded"


class TestD3jsBackendInitialization:
    """Test D3jsBackend initialization and configuration."""

    def setup_method(self):
        """Set up test fixtures."""
        # Create simple static network
        edges = [("a", "b"), ("b", "c"), ("c", "a")]
        self.g = Graph.from_edge_list(edges)
        self.static_plot = NetworkPlot(self.g, layout="spring")

        # Create temporal network
        tedges = [("a", "b", 1), ("b", "c", 2), ("c", "a", 3)]
        self.tg = TemporalGraph.from_edge_list(tedges)
        self.temp_plot = TemporalNetworkPlot(self.tg)

    def test_backend_initialization_with_static_plot(self):
        """Test that D3jsBackend initializes with NetworkPlot."""
        backend = D3jsBackend(self.static_plot, show_labels=True)

        assert backend is not None
        assert backend._kind == "static"
        assert backend.show_labels is True

    def test_backend_initialization_with_temporal_plot(self):
        """Test that D3jsBackend initializes with TemporalNetworkPlot."""
        backend = D3jsBackend(self.temp_plot, show_labels=False)

        assert backend is not None
        assert backend._kind == "temporal"
        assert backend.show_labels is False

    def test_backend_initialization_with_unsupported_plot_raises(self):
        """Test that unsupported plot types raise ValueError."""
        # Create a custom unsupported plot type
        from pathpyG.visualisations.pathpy_plot import PathPyPlot

        unsupported_plot = PathPyPlot()

        with pytest.raises(ValueError, match="not supported by D3js backend"):
            D3jsBackend(unsupported_plot, show_labels=False)

    def test_backend_inherits_plot_data_and_config(self):
        """Test that backend has access to plot data and config."""
        backend = D3jsBackend(self.static_plot, show_labels=True)

        assert hasattr(backend, "data")
        assert hasattr(backend, "config")
        assert isinstance(backend.data, dict)
        assert isinstance(backend.config, dict)

    def test_backend_stores_show_labels(self):
        """Test that backend correctly stores show_labels parameter."""
        backend_with_labels = D3jsBackend(self.static_plot, show_labels=True)
        backend_without_labels = D3jsBackend(self.static_plot, show_labels=False)

        assert backend_with_labels.show_labels is True
        assert backend_without_labels.show_labels is False


class TestD3jsBackendDataPreparation:
    """Test data preparation methods for D3.js format."""

    def setup_method(self):
        """Set up test fixtures."""
        edges = [("a", "b"), ("b", "c"), ("c", "a")]
        self.g = Graph.from_edge_list(edges)
        self.static_plot = NetworkPlot(self.g, layout="spring")
        self.backend = D3jsBackend(self.static_plot, show_labels=True)

    def test_prepare_data_structure(self):
        """Test that _prepare_data returns correct structure."""
        data_dict = self.backend._prepare_data()

        assert isinstance(data_dict, dict)
        assert "nodes" in data_dict
        assert "edges" in data_dict
        assert isinstance(data_dict["nodes"], list)
        assert isinstance(data_dict["edges"], list)

    def test_prepare_data_node_structure(self):
        """Test that nodes have correct structure."""
        data_dict = self.backend._prepare_data()
        nodes = data_dict["nodes"]

        # Should have 3 nodes
        assert len(nodes) == 3

        # Each node should have uid and position
        for node in nodes:
            assert "uid" in node
            assert "xpos" in node  # x renamed to xpos
            assert "ypos" in node  # y renamed to ypos

    def test_prepare_data_edge_structure(self):
        """Test that edges have correct structure."""
        data_dict = self.backend._prepare_data()
        edges = data_dict["edges"]

        # Should have edges
        assert len(edges) > 0

        # Each edge should have uid, source, target
        for edge in edges:
            assert "uid" in edge
            assert "source" in edge
            assert "target" in edge

    def test_prepare_data_preserves_attributes(self):
        """Test that node and edge attributes are preserved."""
        data_dict = self.backend._prepare_data()
        nodes = data_dict["nodes"]
        edges = data_dict["edges"]

        # Nodes should have color, size, opacity
        for node in nodes:
            assert "color" in node
            assert "size" in node
            assert "opacity" in node

        # Edges should have color, size, opacity
        for edge in edges:
            assert "color" in edge
            assert "size" in edge
            assert "opacity" in edge


class TestD3jsBackendConfigPreparation:
    """Test configuration preparation for D3.js."""

    def setup_method(self):
        """Set up test fixtures."""
        edges = [("a", "b"), ("b", "c")]
        self.g = Graph.from_edge_list(edges)
        self.static_plot = NetworkPlot(self.g, layout="spring")
        self.backend = D3jsBackend(self.static_plot, show_labels=True)

    def test_prepare_config_structure(self):
        """Test that _prepare_config returns correct structure."""
        config_dict = self.backend._prepare_config()

        assert isinstance(config_dict, dict)
        assert "node" in config_dict
        assert "edge" in config_dict
        assert "width" in config_dict
        assert "height" in config_dict
        assert "show_labels" in config_dict

    def test_prepare_config_converts_colors_to_hex(self):
        """Test that colors are converted to hex format."""
        config_dict = self.backend._prepare_config()

        # Node and edge colors should be hex strings
        node_color = config_dict["node"]["color"]
        edge_color = config_dict["edge"]["color"]

        assert isinstance(node_color, str)
        assert node_color.startswith("#")
        assert isinstance(edge_color, str)
        assert edge_color.startswith("#")

    def test_prepare_config_converts_dimensions_to_pixels(self):
        """Test that width and height are converted to numeric pixels."""
        config_dict = self.backend._prepare_config()

        # Width and height should be numeric
        assert isinstance(config_dict["width"], (int, float))
        assert isinstance(config_dict["height"], (int, float))
        assert config_dict["width"] > 0
        assert config_dict["height"] > 0


class TestD3jsBackendJSONSerialization:
    """Test JSON serialization methods."""

    def setup_method(self):
        """Set up test fixtures."""
        edges = [("a", "b"), ("b", "c")]
        self.g = Graph.from_edge_list(edges)
        self.static_plot = NetworkPlot(self.g, layout="spring")
        self.backend = D3jsBackend(self.static_plot, show_labels=True)

    def test_to_json_returns_tuple(self):
        """Test that to_json returns tuple of two strings."""
        result = self.backend.to_json()

        assert isinstance(result, tuple)
        assert len(result) == 2
        assert isinstance(result[0], str)
        assert isinstance(result[1], str)

    def test_to_json_produces_valid_json(self):
        """Test that to_json produces valid JSON strings."""
        data_json, config_json = self.backend.to_json()

        # Should be parseable as JSON
        data = json.loads(data_json)
        config = json.loads(config_json)

        assert isinstance(data, dict)
        assert isinstance(config, dict)

    def test_to_json_data_structure(self):
        """Test that JSON data has correct structure."""
        data_json, _ = self.backend.to_json()
        data = json.loads(data_json)

        assert "nodes" in data
        assert "edges" in data
        assert isinstance(data["nodes"], list)
        assert isinstance(data["edges"], list)

    def test_to_json_config_structure(self):
        """Test that JSON config has correct structure."""
        _, config_json = self.backend.to_json()
        config = json.loads(config_json)

        assert "node" in config
        assert "edge" in config
        assert "show_labels" in config


HOSTILE_TEXTS = [
    "</script><script>window.MARK=1</script>",
    "</SCRIPT ><img src=x onerror=window.MARK=1>",
    "<!--<script>",
    "--><b>x</b>",
    "\\</script>",
]
HONEST_TEXTS = ["R&D", "&amp;", "a->b", "<b>x</b>", 'say "hi"', "it's", "C:\\new\\u0041", "J\u00fcrgen \u6771\u4eac", "\u2028"]


class _PageReader(HTMLParser):
    """Collect the elements of a page and the text of its script elements."""

    def __init__(self, html: str):
        super().__init__()
        self.tags: list[str] = []
        self.scripts: list[str] = []
        self.feed(html)
        self.close()

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)
        if tag == "script":
            self.scripts.append("")

    def handle_data(self, data):
        if self.tags and self.tags[-1] == "script":
            self.scripts[-1] += data


def _read_page(html: str) -> tuple[dict, dict]:
    """Return data and configuration of a page and check that the page has only its own elements."""
    page = _PageReader(html)
    assert page.tags[:3] == ["style", "div", "script"]
    assert set(page.tags[3:]) == {"script"}
    assert len(page.tags) in (4, 5)  # one script with the address of d3, or two with the bundled copy
    data = re.search(r"^const data = (.*)$", page.scripts[0], flags=re.MULTILINE)
    config = re.search(r"^const config = (.*)$", page.scripts[0], flags=re.MULTILINE)
    assert data is not None and config is not None
    for text in (data.group(1), config.group(1)):
        assert not set("<>&") & set(text)
    assert page.scripts[0].rstrip().endswith("//END of Render Function")
    return json.loads(data.group(1)), json.loads(config.group(1))


class TestD3jsBackendEscaping:
    """Text from the graph stays inside the script element and keeps its value."""

    @pytest.mark.parametrize("text", HOSTILE_TEXTS + HONEST_TEXTS)
    @pytest.mark.parametrize("show_labels", [True, False])
    def test_node_id_static(self, text, show_labels):
        g = Graph.from_edge_list([(text, "b"), ("b", "c")])
        data, _ = _read_page(D3jsBackend(NetworkPlot(g, layout=None), show_labels=show_labels).to_html())
        assert {node["uid"] for node in data["nodes"]} == {text, "b", "c"}
        assert {(edge["source"], edge["target"]) for edge in data["edges"]} == {(text, "b"), ("b", "c")}

    @pytest.mark.parametrize("text", HOSTILE_TEXTS + HONEST_TEXTS)
    def test_node_id_temporal_and_unfolded(self, text):
        tg = TemporalGraph.from_edge_list([(text, "b", 1), ("b", "c", 2)])
        data, _ = _read_page(D3jsBackend(TemporalNetworkPlot(tg, layout=None), show_labels=True).to_html())
        assert text in {node["uid"] for node in data["nodes"]}
        data, _ = _read_page(D3jsBackend(TimeUnfoldedNetworkPlot(tg), show_labels=True).to_html())
        assert f"({text},0)" in {node["uid"] for node in data["nodes"]}

    @pytest.mark.parametrize("text", HOSTILE_TEXTS)
    def test_node_id_higher_order(self, text):
        paths = PathData(IndexMap([text, "b", "c"]))
        paths.append_walk((text, "b", "c"), weight=1.0)
        g = MultiOrderModel.from_path_data(paths, max_order=2).layers[2]
        data, _ = _read_page(D3jsBackend(NetworkPlot(g, layout=None), show_labels=True).to_html())
        assert [node["uid"] for node in data["nodes"]] == [f"{text}->b", "b->c"]

    @pytest.mark.parametrize("text", HOSTILE_TEXTS)
    def test_attributes_and_configuration(self, text):
        g = Graph.from_edge_list([("a", "b"), ("b", "c")])
        plot = NetworkPlot(
            g,
            layout=None,
            node_color="#" + text,
            edge_color="#" + text,
            node_size=[text, "1", "2"],
            edge_opacity=text,
            node_image="data:" + text,
            separator=text,
            foo={text: [text]},
        )
        data, config_dict = _read_page(D3jsBackend(plot, show_labels=True).to_html())
        assert data["nodes"][0]["color"] == data["edges"][0]["color"] == "#" + text
        assert data["nodes"][0]["size"] == data["edges"][0]["opacity"] == text
        assert data["nodes"][0]["image"] == "data:" + text
        assert config_dict["separator"] == text
        assert config_dict["foo"] == {text: [text]}

    def test_saved_file_with_bundled_library(self, tmp_path):
        g = Graph.from_edge_list([(HOSTILE_TEXTS[0], "b")])
        D3jsBackend(NetworkPlot(g, layout=None), show_labels=True).save(str(tmp_path / "plot.html"))
        data, _ = _read_page((tmp_path / "plot.html").read_text(encoding="utf-8"))
        assert data["nodes"][0]["uid"] == HOSTILE_TEXTS[0]


class TestD3jsBackendTemplateSystem:
    """Test template loading and assembly."""

    def setup_method(self):
        """Set up test fixtures."""
        edges = [("a", "b"), ("b", "c")]
        self.g = Graph.from_edge_list(edges)
        self.static_plot = NetworkPlot(self.g, layout="spring")
        self.backend = D3jsBackend(self.static_plot, show_labels=True)

    def test_get_template_returns_string(self):
        """Test that get_template returns JavaScript code."""
        template_dir = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
            "src/pathpyG/visualisations/_d3js/templates",
        )

        if os.path.exists(template_dir):
            js_template = self.backend.get_template(template_dir)
            assert isinstance(js_template, str)
            assert len(js_template) > 0


class TestD3jsBackendHTMLGeneration:
    """Test HTML generation and assembly."""

    def setup_method(self):
        """Set up test fixtures."""
        edges = [("a", "b"), ("b", "c")]
        self.g = Graph.from_edge_list(edges)
        self.static_plot = NetworkPlot(self.g, layout="spring")
        self.backend = D3jsBackend(self.static_plot, show_labels=True)

    def test_to_html_returns_string(self):
        """Test that to_html returns HTML string."""
        html = self.backend.to_html()

        assert isinstance(html, str)
        assert len(html) > 0

    def test_to_html_contains_essential_elements(self):
        """Test that HTML contains essential elements."""
        html = self.backend.to_html()

        # Should contain CSS
        assert "<style>" in html
        assert "</style>" in html

        # Should contain div container
        assert "<div" in html
        assert "</div>" in html

        # Should contain script tags
        assert "<script" in html
        assert "</script>" in html

    def test_to_html_includes_d3js_library(self):
        """Test that HTML includes D3.js library reference."""
        html = self.backend.to_html()

        # Should reference D3.js (either local or CDN)
        assert "d3" in html.lower()

    def test_to_html_includes_data_and_config(self):
        """Test that HTML includes embedded data and config."""
        html = self.backend.to_html()

        # Should contain data and config declarations
        assert "const data" in html
        assert "const config" in html

    def test_to_html_has_unique_dom_id(self):
        """Test that generated HTML has unique DOM ID."""
        html1 = self.backend.to_html()
        html2 = self.backend.to_html()

        # Extract div IDs (they should be different)
        # Multiple calls should generate different IDs
        assert 'id = "x' in html1
        assert 'id = "x' in html2
        assert html1 != html2


def test_remote_library_is_the_release_of_the_bundled_copy():
    """A page that loads d3 names an exact release, the one in the package."""
    template = Path(d3js_backend.__file__).parent / "templates" / "d3.v7.min.js"
    release = re.search(r"d3js\.org v(\d+\.\d+\.\d+) ", template.read_text(encoding="utf-8")[:100])
    assert release is not None
    g = Graph.from_edge_list([("a", "b")])
    html = D3jsBackend(NetworkPlot(g, layout=None), show_labels=True).to_html()
    assert re.findall(r"https://cdn[^\"]*", html) == [f"https://cdn.jsdelivr.net/npm/d3@{release.group(1)}/+esm"]


class TestD3jsBackendFileOperations:
    """Test file save and display operations."""

    def setup_method(self):
        """Set up test fixtures."""
        edges = [("a", "b"), ("b", "c")]
        self.g = Graph.from_edge_list(edges)
        self.static_plot = NetworkPlot(self.g, layout="spring")
        self.backend = D3jsBackend(self.static_plot, show_labels=True)

    def test_save_creates_html_file(self):
        """Test that save creates HTML file."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_file = Path(tmp_dir) / "test_output.html"

            self.backend.save(str(output_file))

            # Verify file was created
            assert output_file.exists()

            # Verify file contains HTML
            content = output_file.read_text()
            assert len(content) > 0
            assert "<script" in content

    @patch("pathpyG.visualisations._d3js.backend.webbrowser")
    def test_show_in_browser_opens_file(self, mock_browser, monkeypatch):
        """Test that show opens browser in non-interactive mode."""
        monkeypatch.setitem(config["environment"], "interactive", False)

        self.backend.show()

        # Verify browser was opened
        mock_browser.open.assert_called_once()


D3JS_LOCAL_CASES = [
    # argument, [visualisation] table, top level, expected
    (True, None, None, True),
    (False, None, None, False),
    (True, False, False, True),
    (False, True, True, False),
    (None, True, None, True),
    (None, False, None, False),
    (None, True, False, True),
    (None, False, True, False),
    (None, None, True, True),
    (None, None, False, False),
]


class TestD3jsLocal:
    """The setting `d3js_local` decides where a page takes d3 from."""

    @pytest.fixture(autouse=True)
    def _environment(self, monkeypatch):
        """Record requests and displayed pages; no test contacts the address."""
        self.g = Graph.from_edge_list([("a", "b"), ("b", "c")])
        self.requests: list[str] = []
        self.timeouts: list[float | None] = []
        self.pages: list[str] = []
        self.error: Exception | None = None

        def urlopen(request, **kwargs):
            self.requests.append(request.full_url)
            self.timeouts.append(kwargs.get("timeout"))
            if self.error is not None:
                raise self.error

        monkeypatch.setattr("urllib.request.urlopen", urlopen)
        monkeypatch.setattr("IPython.display.display_html", lambda html: self.pages.append(html.data))
        monkeypatch.setitem(config["environment"], "interactive", True)
        monkeypatch.delitem(config, "d3js_local", raising=False)
        monkeypatch.delitem(config["visualisation"], "d3js_local", raising=False)

    @staticmethod
    def _is_bundled(html: str) -> bool:
        bundled = "// https://d3js.org v7" in html
        assert bundled != ("cdn.jsdelivr.net" in html)
        return bundled

    def _set(self, monkeypatch, argument, table, top) -> dict:
        if table is not None:
            monkeypatch.setitem(config["visualisation"], "d3js_local", table)
        if top is not None:
            monkeypatch.setitem(config, "d3js_local", top)
        return {} if argument is None else {"d3js_local": argument}

    @pytest.mark.parametrize("argument, table, top, expected", D3JS_LOCAL_CASES)
    def test_setting_in_notebook(self, monkeypatch, argument, table, top, expected):
        """The setting is respected and the address is not contacted."""
        plot(self.g, **self._set(monkeypatch, argument, table, top))
        assert [self._is_bundled(page) for page in self.pages] == [expected]
        assert self.requests == []

    @pytest.mark.parametrize("argument, table, top, expected", D3JS_LOCAL_CASES)
    def test_setting_in_marimo(self, monkeypatch, argument, table, top, expected):
        marimo = MagicMock()
        marimo.running_in_notebook.return_value = True
        monkeypatch.setitem(sys.modules, "marimo", marimo)
        plot(self.g, **self._set(monkeypatch, argument, table, top))
        assert self._is_bundled(marimo.iframe.call_args.args[0]) is expected
        assert self.requests == []

    @pytest.mark.parametrize("argument, table, top, expected", D3JS_LOCAL_CASES)
    def test_setting_in_saved_file_and_to_html(self, monkeypatch, tmp_path, argument, table, top, expected):
        filename = tmp_path / "plot.html"
        backend = plot(self.g, filename=str(filename), **self._set(monkeypatch, argument, table, top))
        assert self._is_bundled(filename.read_text(encoding="utf-8")) is expected
        assert self._is_bundled(backend.to_html()) is expected
        assert self.requests == []

    def test_automatic_choice(self, tmp_path):
        """Without a setting: remote in a notebook, bundled in a file, remote in to_html()."""
        backend = plot(self.g)
        assert not self._is_bundled(self.pages[0])
        assert self.requests == [d3js_backend._CDN_URL]
        assert self.timeouts == [2]
        backend.save(str(tmp_path / "plot.html"))
        assert self._is_bundled((tmp_path / "plot.html").read_text(encoding="utf-8"))
        assert not self._is_bundled(D3jsBackend(NetworkPlot(self.g), show_labels=True).to_html())

    @pytest.mark.parametrize("error, expected", [(None, False), (urllib.error.URLError("no network"), True)])
    def test_automatic_choice_in_marimo(self, monkeypatch, error, expected):
        """Without a setting, marimo gets the remote d3 only if the address can be reached."""
        self.error = error
        marimo = MagicMock()
        marimo.running_in_notebook.return_value = True
        monkeypatch.setitem(sys.modules, "marimo", marimo)
        plot(self.g)
        assert self._is_bundled(marimo.iframe.call_args.args[0]) is expected
        assert self.requests == [d3js_backend._CDN_URL]

    @pytest.mark.parametrize("table, top, expected", [(True, None, True), (True, False, True), (False, True, False)])
    def test_argument_none_is_not_a_setting(self, monkeypatch, tmp_path, table, top, expected):
        """With d3js_local=None in the call, the configuration decides as without the argument."""
        self._set(monkeypatch, None, table, top)
        backend = plot(self.g, d3js_local=None)
        backend.save(str(tmp_path / "plot.html"))
        saved = (tmp_path / "plot.html").read_text(encoding="utf-8")
        assert [self._is_bundled(page) for page in (self.pages[0], saved, backend.to_html())] == [expected] * 3
        assert self.requests == []

    def test_automatic_choice_is_not_stored(self, tmp_path):
        """A saved file has no influence on what is done afterwards, and the other way round."""
        backend = D3jsBackend(NetworkPlot(self.g), show_labels=True)
        backend.save(str(tmp_path / "plot.html"))
        assert "d3js_local" not in backend.config
        assert not self._is_bundled(backend.to_html())
        backend.show()
        assert "d3js_local" not in backend.config
        assert not self._is_bundled(self.pages[0])
        assert "d3js_local" not in config and "d3js_local" not in config["visualisation"]

    @pytest.mark.parametrize(
        "error",
        [
            urllib.error.URLError("no network"),
            urllib.error.HTTPError("https://example.org", 404, "Not Found", None, None),
            TimeoutError("timed out"),
            ConnectionResetError("reset"),
            http.client.RemoteDisconnected("closed"),
            ssl.SSLError("certificate"),
        ],
        ids=lambda error: type(error).__name__,
    )
    def test_address_not_reachable(self, error):
        self.error = error
        plot(self.g)
        assert self._is_bundled(self.pages[0])
        assert len(self.requests) == 1

    @pytest.mark.parametrize("argument, expected", [(None, True), (True, True), (False, False)])
    def test_script_does_not_contact_the_address(self, monkeypatch, tmp_path, argument, expected):
        monkeypatch.setitem(config["environment"], "interactive", False)
        monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
        opened: list[str] = []
        monkeypatch.setattr(d3js_backend.webbrowser, "open", opened.append)
        kwargs = {} if argument is None else {"d3js_local": argument}
        D3jsBackend(NetworkPlot(self.g, **kwargs), show_labels=True).show()
        (page,) = tmp_path.iterdir()
        assert len(opened) == 1 and opened[0].endswith(page.name)
        assert self._is_bundled(page.read_text(encoding="utf-8")) is expected
        assert self.requests == []

    def test_save_does_not_depend_on_the_encoding_of_the_system(self, monkeypatch, tmp_path):
        """The bundled copy of d3 has characters that the encoding of Windows does not have."""

        def open_as_on_windows(file, mode="r", encoding=None, **kwargs):
            return open(file, mode, encoding=encoding or "cp1252", **kwargs)

        monkeypatch.setattr(d3js_backend, "open", open_as_on_windows, raising=False)
        D3jsBackend(NetworkPlot(self.g), show_labels=True).save(str(tmp_path / "plot.html"))
        assert self._is_bundled((tmp_path / "plot.html").read_text(encoding="utf-8"))
