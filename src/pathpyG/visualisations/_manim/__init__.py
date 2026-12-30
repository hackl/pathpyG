"""Manim Backend for PathpyG Visualizations.

High-quality animation backend using Manim for temporal networks and dynamic visualizations.
Perfect for creating engaging presentations, educational content, and scientific animations.

!!! info "Output Formats"
    - **MP4**: High-quality video animations for presentations
    - **GIF**: Animated graphics for web and social media

!!! warning "Requirements"
    - Manim Community Edition (`pip install manim`)
    - FFmpeg for video rendering
    - LaTeX distribution for mathematical text

## Basic Usage

```python
import pathpyG as pp

# Simple temporal network animation
tedges = [("a", "b", 1), ("b", "c", 2), ("c", "a", 3)]
tg = pp.TemporalGraph.from_edge_list(tedges)
pp.plot(tg, backend="manim", filename="temporal_network.mp4")
```

<video width="550" height="350" controls>
  <source src="../plot/temporal_network.mp4" type="video/mp4">
  Your browser does not support the video tag.
</video>

## Advanced Example

```python
import pathpyG as pp

# Temporal network with evolving properties
tedges = [
    ("a", "b", 1), ("b", "c", 1),
    ("c", "d", 2), ("d", "a", 2), 
    ("a", "c", 3), ("b", "d", 3)
]
tg = pp.TemporalGraph.from_edge_list(tedges)

pp.plot(
    tg,
    backend="manim",
    delta=2000,                    # 2 seconds per timestep
    node_size={("a", 1): 20, ("b", 2): 7},
    node_color=["red", "blue", "green", "orange"],
    edge_opacity=0.7,
    edge_color={("a", "b", 1): "purple", ("c", "d", 2): "orange"},
    filename="dynamic_network.mp4"
)
```
<video width="550" height="350" controls>
  <source src="../plot/dynamic_network.mp4" type="video/mp4">
  Your browser does not support the video tag.
</video>

!!! warning "Rendering Time"
    High-quality animations can take significant time to render.
    A 60-second animation of a medium-sized network at high quality 
    may take 5-30 minutes depending on the hardware specifications.
"""

import logging


def _import_manim() -> None:
    """Import manim without letting it configure the root logger.

    When manim is imported, it asks the root logger whether it has handlers. If it has none, manim adds its own
    handler to the root logger and sets its level to `INFO`, and a program that has not configured logging
    would print the messages of all libraries after its first video. The root logger therefore answers yes
    during the import. Nothing else changes for the program: no handler is added, messages that are logged
    during the import appear as they would otherwise, and `logging.basicConfig` works. The logger `manim` gets
    the handler of manim as before.
    """
    root = logging.getLogger()
    root.hasHandlers = lambda: True  # type: ignore[method-assign]
    try:
        import manim  # noqa: F401
    finally:
        del root.hasHandlers


# This package needs manim. The import is here, before the modules of the package import manim themselves.
_import_manim()
