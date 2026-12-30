"""Unit tests for TemporalGraphScene in pathpyG.visualisations._manim."""

import shutil
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from manim import LabeledDot, Text, tempconfig

from pathpyG.core.temporal_graph import TemporalGraph
from pathpyG.visualisations._manim.temporal_graph_scene import TemporalGraphScene, _literal_label
from pathpyG.visualisations.temporal_network_plot import TemporalNetworkPlot

needs_latex = pytest.mark.skipif(
    not (shutil.which("latex") and shutil.which("dvisvgm")), reason="manim needs LaTeX and dvisvgm for labels"
)


@pytest.fixture(autouse=True)
def media_folder(tmp_path):
    """Let manim write its files into a temporary folder and not into the current one."""
    with tempconfig({"media_dir": str(tmp_path)}):
        yield tmp_path


class TestTemporalGraphSceneInitialization:
    """Test TemporalGraphScene initialization."""

    def setup_method(self):
        """Set up test fixtures."""
        # Create simple temporal network data
        tedges = [("a", "b", 0), ("b", "c", 1), ("c", "a", 2)]
        tg = TemporalGraph.from_edge_list(tedges)
        self.temp_plot = TemporalNetworkPlot(tg, node_size=10)

    def test_scene_initialization_with_data(self):
        """Test that scene initializes with temporal network data."""
        scene = TemporalGraphScene(
            data=self.temp_plot.data,
            config=self.temp_plot.config,
            show_labels=True
        )
        
        assert scene is not None
        assert hasattr(scene, "data")
        assert hasattr(scene, "config")
        assert scene.show_labels is True

    def test_scene_scales_node_sizes(self):
        """Test that scene scales node sizes appropriately."""
        scene = TemporalGraphScene(
            data=self.temp_plot.data,
            config=self.temp_plot.config,
            show_labels=False
        )
        
        # Verify node size was scaled
        assert "radius" in scene.data["nodes"].columns
        # Original sizes (10) should be multiplied by 0.025
        for _, node in scene.data["nodes"].iterrows():
            assert node["radius"] == 10 * 0.025

    def test_scene_renames_node_columns(self):
        """Test that scene renames columns for manim compatibility."""
        scene = TemporalGraphScene(
            data=self.temp_plot.data,
            config=self.temp_plot.config,
            show_labels=False
        )
        
        # Check renamed columns
        assert "radius" in scene.data["nodes"].columns
        assert "fill_color" in scene.data["nodes"].columns
        assert "fill_opacity" in scene.data["nodes"].columns

    def test_scene_renames_edge_columns(self):
        """Test that scene renames edge columns for manim compatibility."""
        scene = TemporalGraphScene(
            data=self.temp_plot.data,
            config=self.temp_plot.config,
            show_labels=False
        )
        
        # Check renamed edge columns
        assert "stroke_color" in scene.data["edges"].columns
        assert "stroke_opacity" in scene.data["edges"].columns
        assert "stroke_width" in scene.data["edges"].columns

    def test_scene_scales_layout_coordinates(self):
        """Test that scene scales and centers layout coordinates."""
        # Create plot with explicit layout
        tedges = [("a", "b", 0), ("b", "c", 1)]
        tg = TemporalGraph.from_edge_list(tedges)
        temp_plot = TemporalNetworkPlot(tg, layout="spring")
        
        scene = TemporalGraphScene(
            data=temp_plot.data,
            config=temp_plot.config,
            show_labels=False
        )
        
        # Verify layout was moved to center
        if "x" in scene.data["nodes"] and "y" in scene.data["nodes"]:
            x_coords = scene.data["nodes"]["x"]
            assert (x_coords > 0 ).any()
            assert (x_coords < 0 ).any()

            y_coords = scene.data["nodes"]["y"]
            assert (y_coords > 0 ).any()
            assert (y_coords < 0 ).any()

class TestTemporalGraphSceneBoundaryCalculation:
    """Test boundary point calculation for edge attachment."""

    def setup_method(self):
        """Set up test fixtures."""
        tedges = [("a", "b", 0)]
        tg = TemporalGraph.from_edge_list(tedges)
        self.temp_plot = TemporalNetworkPlot(tg)
        self.scene = TemporalGraphScene(
            data=self.temp_plot.data,
            config=self.temp_plot.config,
            show_labels=False
        )

    def test_get_boundary_point_basic(self):
        """Test boundary point calculation with simple inputs."""
        center = np.array([0, 0, 0])
        direction = np.array([1, 0, 0])
        radius = 0.5
        
        result = self.scene.get_boundary_point(center, direction, radius)
        
        # Should return point at radius distance in direction
        expected = np.array([0.5, 0, 0])
        np.testing.assert_array_almost_equal(result, expected)

    def test_get_boundary_point_diagonal(self):
        """Test boundary point calculation with diagonal direction."""
        center = np.array([0, 0, 0])
        direction = np.array([1, 1, 0])
        radius = 1.0
        
        result = self.scene.get_boundary_point(center, direction, radius)
        
        # Should be normalized and scaled by radius
        distance = np.linalg.norm(result - center)
        assert abs(distance - radius) < 0.001

    def test_get_boundary_point_zero_direction(self):
        """Test boundary point with zero direction vector."""
        center = np.array([1, 2, 3])
        direction = np.array([0, 0, 0])
        radius = 0.5
        
        result = self.scene.get_boundary_point(center, direction, radius)
        
        # Should return center when direction is zero
        np.testing.assert_array_equal(result, center)

    def test_get_boundary_point_negative_direction(self):
        """Test boundary point with negative direction."""
        center = np.array([0, 0, 0])
        direction = np.array([-2, 0, 0])
        radius = 1.0
        
        result = self.scene.get_boundary_point(center, direction, radius)
        
        # Should point in negative x direction
        expected = np.array([-1, 0, 0])
        np.testing.assert_array_almost_equal(result, expected)


class TestTemporalGraphSceneConstruction:
    """Test scene construction and animation logic."""

    def setup_method(self):
        """Set up test fixtures."""
        tedges = [("a", "b", 0), ("b", "c", 1), ("c", "a", 2)]
        tg = TemporalGraph.from_edge_list(tedges)
        self.temp_plot = TemporalNetworkPlot(tg)

    @patch("pathpyG.visualisations._manim.temporal_graph_scene.Create")
    @patch("pathpyG.visualisations._manim.temporal_graph_scene.Transform")
    @patch("pathpyG.visualisations._manim.temporal_graph_scene.GrowArrow")
    def test_construct_creates_initial_nodes(self, mock_grow, mock_transform, mock_create):
        """Test that construct creates initial nodes."""
        scene = TemporalGraphScene(
            data=self.temp_plot.data,
            config=self.temp_plot.config,
            show_labels=False
        )
        
        # Mock the scene methods
        scene.play = MagicMock()
        scene.wait = MagicMock()
        
        scene.construct()
        
        # Verify Create was called for initial nodes
        assert mock_create.called

    @patch("pathpyG.visualisations._manim.temporal_graph_scene.Text")
    @patch("pathpyG.visualisations._manim.temporal_graph_scene.Transform")
    def test_construct_updates_time_display(self, mock_transform, mock_text):
        """Test that construct updates time display."""
        scene = TemporalGraphScene(
            data=self.temp_plot.data,
            config=self.temp_plot.config,
            show_labels=False
        )
        
        # Mock scene methods
        scene.play = MagicMock()
        scene.wait = MagicMock()
        
        scene.construct()
        
        # Verify Text was called for time display
        assert mock_text.called
        # Check that time text was created
        call_args = [call[0][0] if call[0] else "" for call in mock_text.call_args_list]
        assert any("Time:" in arg for arg in call_args)

    @patch("pathpyG.visualisations._manim.temporal_graph_scene.LabeledDot")
    @patch("pathpyG.visualisations._manim.temporal_graph_scene.Dot")
    @patch("pathpyG.visualisations._manim.temporal_graph_scene.Transform")
    @patch("pathpyG.visualisations._manim.temporal_graph_scene.Create")
    @patch("pathpyG.visualisations._manim.temporal_graph_scene.Arrow")
    @patch("pathpyG.visualisations._manim.temporal_graph_scene.GrowArrow")
    def test_construct_with_labels(self, mock_grow, mock_arrow, mock_create, mock_transform, mock_dot, mock_labeled_dot):
        """Test construct with and without node labels."""
        scene = TemporalGraphScene(
            data=self.temp_plot.data,
            config=self.temp_plot.config,
            show_labels=True
        )
        
        # Mock scene methods to prevent actual rendering
        scene.play = MagicMock()
        scene.wait = MagicMock()
        scene.get_boundary_point = MagicMock()
        
        # Should not raise any errors
        scene.construct()

        # Verify that LabeledDots were created for each node
        assert mock_labeled_dot.call_count == len(scene.data["nodes"])
        assert mock_dot.call_count == 0

        # Construct without labels
        scene = TemporalGraphScene(
            data=self.temp_plot.data,
            config=self.temp_plot.config,
            show_labels=False
        )

        # Mock scene methods to prevent actual rendering
        scene.play = MagicMock()
        scene.wait = MagicMock()
        scene.get_boundary_point = MagicMock()

        # Should not raise any errors
        scene.construct()

        # Verify that Dots were created for each node
        assert mock_dot.call_count == len(scene.data["nodes"])

    def test_construct_with_empty_network(self):
        """Test construct with network that has no edges at t=0."""
        # Create temporal network with edges starting later
        tedges = [("a", "b", 5), ("b", "c", 10)]
        tg = TemporalGraph.from_edge_list(tedges)
        temp_plot = TemporalNetworkPlot(tg)
        
        scene = TemporalGraphScene(
            data=temp_plot.data,
            config=temp_plot.config,
            show_labels=False
        )
        
        # Mock scene methods
        scene.play = MagicMock()
        scene.wait = MagicMock()
        
        # Should handle empty initial state
        scene.construct()


class TestTemporalGraphSceneEdgeCases:
    """Test edge cases and error handling in TemporalGraphScene."""

    def test_scene_handles_duplicate_edges(self):
        """Test that scene handles duplicate edges gracefully."""
        # Create data with duplicate edges
        tedges = [("a", "b", 1), ("a", "b", 1), ("b", "c", 2)]
        tg = TemporalGraph.from_edge_list(tedges)
        temp_plot = TemporalNetworkPlot(tg)
        
        scene = TemporalGraphScene(
            data=temp_plot.data,
            config=temp_plot.config,
            show_labels=False
        )
        
        # Mock scene methods
        scene.play = MagicMock()
        scene.wait = MagicMock()
        
        # Should handle duplicates without crashing
        scene.construct()

    def test_scene_with_custom_delta(self):
        """Test scene with custom delta parameter."""
        tedges = [("a", "b", 0), ("b", "c", 1)]
        tg = TemporalGraph.from_edge_list(tedges)
        temp_plot = TemporalNetworkPlot(tg, delta=500)  # Custom delta
        
        scene = TemporalGraphScene(
            data=temp_plot.data,
            config=temp_plot.config,
            show_labels=False
        )
        
        # Verify config was set
        assert scene.config["delta"] == 500


def drawn_labels(names):
    """Labels of all dots that the scene creates for a path through the nodes, without a video.

    The layout uses a window of one time step on each side, so that the nodes get new positions, and with them
    new dots, in later time steps.
    """
    names = list(names)
    tg = TemporalGraph.from_edge_list([(v, w, t) for t, (v, w) in enumerate(zip(names, names[1:]))])
    plot = TemporalNetworkPlot(tg, layout_window_size=[1, 1])
    scene = TemporalGraphScene(data=plot.data, config=plot.config, show_labels=True)
    scene.play = MagicMock()
    scene.wait = MagicMock()
    module = "pathpyG.visualisations._manim.temporal_graph_scene"
    with patch(f"{module}.LabeledDot", side_effect=LabeledDot) as labeled_dot:
        scene.construct()
    assert labeled_dot.call_count == len(scene.data["nodes"])
    return [call.kwargs["label"] for call in labeled_dot.call_args_list]


class TestTemporalGraphSceneLabels:
    """Test that the ID of a node is shown and never read as LaTeX."""

    @pytest.mark.parametrize("node", ["a", "Berlin", "42", 7, "a-b", "-1", "1.5", "dot", ""])
    def test_labels_of_plain_names_do_not_change(self, node):
        """Test that manim gets the same formula as for the ID itself."""
        assert _literal_label(node) == str(node)

    @pytest.mark.parametrize(
        ("node", "label"),
        [
            ("node_1", r"node\_1"),
            ("50%", r"50\%"),
            ("a&b", r"a\&b"),
            ("#1", r"\#1"),
            ("$x$", r"\$x\$"),
            ("{a}", r"\{a\}"),
            (r"\alpha", r"{\backslash}alpha"),
            ("New York", r"New\ York"),
            (" a ", "a"),
            ("  ", ""),
        ],
    )
    def test_labels_are_escaped(self, node, label):
        """Test that characters with a meaning in LaTeX are escaped."""
        assert _literal_label(node) == label

    def test_labels_are_not_split(self):
        """Test that no label has a group of double braces, where manim splits a formula."""
        characters = [chr(number) for number in range(32, 127)]
        for first in characters:
            assert "}}" not in _literal_label("".join(first + second for second in characters))

    @pytest.mark.parametrize("node", ["Zürich", "Ελλάδα", "Москва", "中国", "שלום", "مرحبا", "é_{}$"])
    def test_labels_outside_ascii_are_drawn_without_latex(self, node):
        """Test that a character that LaTeX may not know is drawn, also in text from right to left."""
        with patch("manim.mobject.text.tex_mobject.tex_to_svg_file", side_effect=AssertionError("no LaTeX")):
            label = LabeledDot(label=_literal_label(node), radius=1).submobjects[0]
        assert isinstance(label, Text)
        assert len(label.family_members_with_points()) > 0

    @needs_latex
    def test_all_dots_have_literal_labels(self):
        """Test the dots at the start and those of the later positions, and that LaTeX accepts all labels."""
        letters = "".join(chr(number) for number in range(33, 127))
        names = ["a", "node_1", "50% & #1", "New York ", "$x^2$", r"\frac{", "}{", "{{a}}", '"~`', "  ", letters, "Ωmega"]
        labels = drawn_labels(names)
        assert len(labels) > len(names)
        assert set(map(str, labels)) == {str(_literal_label(name)) for name in names}

    @needs_latex
    def test_every_character_is_drawn(self):
        """Test that a label has one shape for every visible character."""
        for name in ["node_1", "50%", "a & b", "#$", r"\{}", "^~`'\"", "New York"]:
            label = LabeledDot(label=_literal_label(name), radius=1).submobjects[0]
            assert len(label.family_members_with_points()) == len(name.replace(" ", "")), name

    @needs_latex
    def test_name_does_not_run_as_latex(self, media_folder, monkeypatch):
        """Test with a harmless command that would create an empty file."""
        monkeypatch.chdir(media_folder)
        name = r"\newwrite\w\immediate\openout\w=MARK\string_o\immediate\closeout\w x"
        drawn_labels([name, "b", "c"])
        assert list(media_folder.rglob("*.svg")) != []
        assert list(media_folder.rglob("MARK*")) == []
