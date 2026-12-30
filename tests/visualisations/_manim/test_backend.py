"""Unit tests for Manim backend in pathpyG.visualisations."""

import os
import tempfile
import warnings
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from manim import config as manim_config
from manim import tempconfig

from pathpyG.core.graph import Graph
from pathpyG.core.temporal_graph import TemporalGraph
from pathpyG.visualisations._manim.backend import ManimBackend
from pathpyG.visualisations.network_plot import NetworkPlot
from pathpyG.visualisations.temporal_network_plot import TemporalNetworkPlot


@pytest.fixture(autouse=True)
def manim_settings():
    """Give manim its settings back after each test, because the backend writes into the global configuration."""
    with tempconfig({}):
        yield


class TestManimBackendInitialization:
    """Test ManimBackend initialization and configuration."""

    def setup_method(self):
        """Set up test fixtures."""
        # Create a simple temporal graph
        tedges = [("a", "b", 1), ("b", "c", 2), ("c", "a", 3)]
        self.tg = TemporalGraph.from_edge_list(tedges)
        self.temp_plot = TemporalNetworkPlot(self.tg)

    def test_backend_initialization_with_temporal_plot(self):
        """Test that ManimBackend initializes with TemporalNetworkPlot."""
        backend = ManimBackend(self.temp_plot, show_labels=True)
        assert backend is not None
        assert backend._kind == "temporal"
        assert backend.show_labels is True

    def test_backend_initialization_with_static_plot_raises(self):
        """Test that ManimBackend raises error with non-temporal plot."""
        g = Graph.from_edge_list([("a", "b"), ("b", "c")])
        static_plot = NetworkPlot(g)
        
        with pytest.raises(ValueError, match="not supported by Manim backend"):
            ManimBackend(static_plot, show_labels=False)

    def test_backend_configures_manim_settings(self):
        """Test that ManimBackend configures manim settings correctly."""
        from manim import config as manim_config
        
        _ = ManimBackend(self.temp_plot, show_labels=False)
        
        # Check that manim config is set
        assert manim_config.pixel_height > 0
        assert manim_config.pixel_width > 0
        assert manim_config.quality == "high_quality"

    def test_backend_inherits_plot_data_and_config(self):
        """Test that backend has access to plot data and config."""
        backend = ManimBackend(self.temp_plot, show_labels=True)
        
        assert hasattr(backend, "data")
        assert hasattr(backend, "config")
        assert isinstance(backend.data, dict)
        assert isinstance(backend.config, dict)


class TestManimBackendRendering:
    """Test ManimBackend rendering and file operations."""

    def setup_method(self):
        """Set up test fixtures."""
        tedges = [("a", "b", 1), ("b", "c", 2), ("c", "a", 3)]
        self.tg = TemporalGraph.from_edge_list(tedges)
        self.temp_plot = TemporalNetworkPlot(self.tg)

    @patch("pathpyG.visualisations._manim.backend.TemporalGraphScene")
    def test_render_video_creates_scene(self, mock_scene_class):
        """Test that render_video creates and renders TemporalGraphScene."""
        mock_scene = MagicMock()
        mock_scene_class.return_value = mock_scene
        
        backend = ManimBackend(self.temp_plot, show_labels=True)
        
        with tempfile.TemporaryDirectory() as tmp_dir:
            # Mock the prepare_tempfile to use our temp dir
            with patch("pathpyG.visualisations._manim.backend.prepare_tempfile") as mock_prepare:
                mock_prepare.return_value = (tmp_dir, Path.cwd())
                
                backend.render_video()
                
                # Verify scene was created and rendered
                mock_scene_class.assert_called_once()
                mock_scene.render.assert_called_once()

    def test_save_mp4_creates_file(self):
        """Test that save() creates an MP4 file."""
        backend = ManimBackend(self.temp_plot, show_labels=False)
        
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_file = Path(tmp_dir) / "test_output.mp4"
            
            # Mock render_video to return a test file
            with patch.object(backend, "render_video") as mock_render:
                temp_video = Path(tmp_dir) / "temp_video.mp4"
                temp_video.write_text("test video content")
                temp_subdir = Path(tmp_dir) / "temp"
                temp_subdir.mkdir()
                mock_render.return_value = (temp_video, temp_subdir)
                
                backend.save(str(output_file))
                
                # Verify file was created
                assert output_file.exists()
                assert output_file.read_text() == "test video content"

    def test_save_gif_calls_conversion(self):
        """Test that save() with .gif extension calls convert_to_gif."""
        backend = ManimBackend(self.temp_plot, show_labels=False)
        
        with tempfile.TemporaryDirectory() as tmp_dir:
            output_file = Path(tmp_dir) / "test_output.gif"
            
            # Mock render_video and convert_to_gif
            with patch.object(backend, "render_video") as mock_render, \
                 patch.object(backend, "convert_to_gif") as mock_convert:
                temp_video = Path(tmp_dir) / "temp_video.mp4"
                temp_video.write_text("test video")
                temp_gif = temp_video.with_suffix(".gif")
                temp_gif.write_text("test gif")
                temp_subdir = Path(tmp_dir) / "temp"
                temp_subdir.mkdir()
                mock_render.return_value = (temp_video, temp_subdir)
                
                backend.save(str(output_file))
                
                # Verify conversion was called
                mock_convert.assert_called_once_with(temp_video)

    @patch("subprocess.run")
    def test_convert_to_gif_calls_ffmpeg(self, mock_subprocess):
        """Test that convert_to_gif calls ffmpeg with correct arguments."""
        backend = ManimBackend(self.temp_plot, show_labels=False)
        
        with tempfile.TemporaryDirectory() as tmp_dir:
            test_file = Path(tmp_dir) / "test.mp4"
            test_file.write_text("video")
            
            backend.convert_to_gif(test_file)
            
            # Verify subprocess.run was called
            mock_subprocess.assert_called_once()
            call_args = mock_subprocess.call_args[0][0]
            
            # Check ffmpeg command structure
            assert call_args[0] == "ffmpeg"
            assert "-i" in call_args
            assert test_file in call_args
            assert test_file.with_suffix(".gif") in call_args

    @patch("subprocess.run", side_effect=FileNotFoundError("no ffmpeg"))
    def test_failed_gif_conversion_gives_a_warning(self, mock_subprocess):
        """Test that the reason of a failed conversion is reported at the line of the caller."""
        backend = ManimBackend(self.temp_plot, show_labels=False)
        with pytest.warns(UserWarning, match="GIF conversion failed: no ffmpeg") as caught:
            backend.convert_to_gif(Path("test.mp4"))
        assert [warning.filename for warning in caught] == [__file__]

    @patch("pathpyG.visualisations._manim.backend.TemporalGraphScene.render")
    def test_duplicate_edges_give_a_warning(self, mock_render, tmp_path):
        """Test that edges that are not drawn are reported at the line of the caller, which manim is not."""
        tg = TemporalGraph.from_edge_list([("a", "b", 1), ("a", "b", 1), ("b", "c", 2), ("b", "c", 4), ("b", "c", 4)])
        backend = ManimBackend(TemporalNetworkPlot(tg), show_labels=False)
        with patch("pathpyG.visualisations._manim.backend.prepare_tempfile", return_value=(tmp_path, Path.cwd())):
            with pytest.warns(UserWarning, match="Dropping duplicate edges at time 1, 4") as caught:
                backend.render_video()
        assert [warning.filename for warning in caught] == [__file__]

    @pytest.mark.parametrize("cause", ["warning", "render"])
    def test_failure_returns_to_the_current_folder(self, cause, tmp_path, monkeypatch):
        """Test that neither a warning that is turned into an error nor a failure of manim leaves another folder."""
        (tmp_path / "current").mkdir()
        (tmp_path / "temporary").mkdir()
        monkeypatch.chdir(tmp_path / "current")
        monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "temporary"))
        current_dir = os.getcwd()
        num_copies = 2 if cause == "warning" else 1
        tg = TemporalGraph.from_edge_list([("a", "b", 1)] * num_copies + [("b", "c", 2)])
        backend = ManimBackend(TemporalNetworkPlot(tg), show_labels=False)
        error = UserWarning("Dropping duplicate edges at time 1.") if cause == "warning" else OSError("manim failed")
        with patch("pathpyG.visualisations._manim.backend.TemporalGraphScene.render", side_effect=OSError("manim failed")):
            with warnings.catch_warnings():
                warnings.simplefilter("error", UserWarning)
                with pytest.raises(type(error), match=str(error)):
                    backend.render_video()
        assert os.getcwd() == current_dir
        assert list((tmp_path / "temporary").iterdir()) == []

    @pytest.mark.parametrize("ffmpeg", ["works", "fails", "fails with warnings as errors"])
    def test_save_gif_removes_the_temporary_folder(self, ffmpeg, tmp_path, monkeypatch):
        """Test that a failed conversion leaves no folder behind and ends with the same error as before."""
        (tmp_path / "temporary").mkdir()
        monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "temporary"))

        def render(scene):
            video = Path(manim_config.media_dir) / "videos" / "1080p60" / "default.mp4"
            video.parent.mkdir(parents=True, exist_ok=True)
            video.write_text("video")

        def run(command, check):
            if ffmpeg != "works":
                raise FileNotFoundError("no ffmpeg")
            Path(command[-1]).write_text("gif")

        backend = ManimBackend(self.temp_plot, show_labels=False)
        output = tmp_path / "output.gif"
        with (
            patch("pathpyG.visualisations._manim.backend.TemporalGraphScene.render", render),
            patch("subprocess.run", side_effect=run),
            warnings.catch_warnings(),
        ):
            warnings.simplefilter("error", UserWarning)
            if ffmpeg == "works":
                backend.save(str(output))
            elif ffmpeg == "fails":
                with pytest.warns(UserWarning, match="GIF conversion failed: no ffmpeg"):
                    with pytest.raises(FileNotFoundError, match="default.gif"):
                        backend.save(str(output))
            else:
                with pytest.raises(UserWarning, match="GIF conversion failed: no ffmpeg"):
                    backend.save(str(output))
        assert output.exists() == (ffmpeg == "works")
        assert list((tmp_path / "temporary").iterdir()) == []


class TestManimBackendIntegration:
    """Integration tests for ManimBackend with real temporal networks."""

    def test_backend_with_minimal_temporal_network(self):
        """Test backend with minimal two-node temporal network."""
        tedges = [("a", "b", 0)]
        tg = TemporalGraph.from_edge_list(tedges)
        temp_plot = TemporalNetworkPlot(tg)
        
        backend = ManimBackend(temp_plot, show_labels=True)
        
        # Verify backend is properly initialized
        assert backend._kind == "temporal"
        assert "nodes" in backend.data
        assert "edges" in backend.data
