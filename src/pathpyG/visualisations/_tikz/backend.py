"""TikZ/LaTeX Backend for High-Quality Network Visualizations.

This backend generates publication-ready vector graphics using LaTeX's TikZ package.
It provides precise control over visual elements and produces scalable output suitable
for academic papers, presentations, and professional documentation.

!!! abstract "Backend Capabilities"
    - **Static networks only** - Temporal networks not supported
    - **Vector output** - SVG, PDF, and raw TeX formats
    - **LaTeX compilation** - Automatic document generation and compilation
    - **Custom styling** - Full control over colors, sizes, and layouts

The backend handles the complete workflow from graph data to compiled output,
including template processing, LaTeX compilation, and format conversion.

## Workflow Overview

```mermaid
graph LR
    A[Graph Data] --> B[TikZ Template]
    B --> C[LaTeX Document]
    C --> D[Compilation]
    D --> E[PDF Output]
    D --> F[DVI Output]
    F --> H[Conversion]
    H --> I[SVG Output]
    C --> G[TeX Output]
```

!!! tip "Performance Considerations"
    - Compilation time scales with network complexity
    - Large networks (>500 nodes) may require significant processing time
    - Consider `matplotlib` backend for rapid prototyping of complex networks
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import time
import webbrowser
from contextlib import contextmanager
from numbers import Integral, Rational
from string import Template
from typing import Any, Iterator

import pandas as pd

from pathpyG import config
from pathpyG.visualisations.network_plot import NetworkPlot
from pathpyG.visualisations.pathpy_plot import PathPyPlot
from pathpyG.visualisations.plot_backend import PlotBackend
from pathpyG.visualisations.unfolded_network_plot import TimeUnfoldedNetworkPlot
from pathpyG.visualisations.utils import hex_to_rgb, prepare_tempfile, unit_str_to_float

# create logger
logger = logging.getLogger(__name__)

SUPPORTED_KINDS = {
    NetworkPlot: "static",
    TimeUnfoldedNetworkPlot: "unfolded",
}

# names that TikZ reads as nothing but a name, also if two of them are joined by "->"
_PLAIN_NAME = re.compile(r"[A-Za-z0-9]+(?:->[A-Za-z0-9]+)*")
_PLAIN_TIME = re.compile(r"[0-9]+")

# a number, or a number with a unit that TikZ knows
_TEX_NUMBER = re.compile(
    r"\s*[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)"
    r"(?:[eE][+-]?[0-9]+|\s*(?:pt|pc|in|bp|cm|mm|dd|cc|sp|ex|em|px|nd|nc))?\s*",
    re.ASCII,
)
_HEX_COLOR = re.compile(r"#(?:[0-9a-fA-F]{3,4}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})")

# characters that TeX prints as they are in math mode
_LITERAL_CHARACTERS = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789+-*/()<>|!?.@")
# what prints the others; the braces keep the spacing of an operator away, and
# \normalfont keeps the bold sans serif font of the template out of a box
_ESCAPED_CHARACTERS = {
    "\\": r"{\backslash}",
    "{": r"\{",
    "}": r"\}",
    "$": r"\$",
    "%": r"\%",
    "#": r"\#",
    "&": r"\&",
    "_": r"\_",
    "^": r"\mbox{\normalfont\textasciicircum}",
    "~": r"{\sim}",
    "'": r"\mbox{\normalfont\textquoteright}",
    "`": r"\mbox{\normalfont\textquoteleft}",
    '"': r"\mbox{\normalfont\char34}",
}


@contextmanager
def _compile_folder() -> Iterator[str]:
    """Work inside a new temporary folder and return to the current one afterwards.

    The folder stays, because it holds the result. It is removed if an error occurs.
    """
    temp_dir, current_dir = prepare_tempfile()
    try:
        yield temp_dir
    except BaseException:
        os.chdir(current_dir)
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise
    os.chdir(current_dir)


def _fraction_to_float(value: Any) -> Any:
    """Return a fraction as a decimal number, because its text 1/2 is an expression, and all else as it is."""
    return float(value) if isinstance(value, Rational) and not isinstance(value, Integral) else value


def _check_number(name: str, value: Any) -> str:
    """Return the text of a number, with or without a unit, and refuse everything else."""
    text = str(_fraction_to_float(value))
    if not _TEX_NUMBER.fullmatch(text):
        raise ValueError(f"{name} must be a number or a number with a TeX unit, such as 2 or '2mm', but got {value!r}.")
    return text


def _numbers_to_tex(name: str, values: pd.Series) -> pd.Series:
    """Return the values as text after a check of every value that is not missing."""
    for value in values[values.notna().to_numpy()]:
        _check_number(name, value)
    if values.dtype == object:
        # keep the type object, so that the other values keep their text
        values = pd.Series([_fraction_to_float(value) for value in values], index=values.index, dtype=object)
    return values.astype(str)


def _colors_to_tex(name: str, colors: pd.Series) -> pd.Series:
    """Return the colors in the form that the option RGB of tikz-network expects."""
    for color in colors:
        if not isinstance(color, str) or not _HEX_COLOR.fullmatch(color):
            raise ValueError(
                f"{name} must be a color for every node or edge, such as 'red', '#ff0000' or (255, 0, 0), "
                f"but got {color!r}."
            )
    return "RGB,color={" + colors.map(hex_to_rgb).astype(str).str.strip("()") + "},"


def _escape_label(text: str) -> str:
    """Return TeX code for math mode that prints the text literally."""

    def escape(character: str) -> str:
        if character in _LITERAL_CHARACTERS:
            return character
        if character in _ESCAPED_CHARACTERS:
            return _ESCAPED_CHARACTERS[character]
        if character.isspace():
            return r"\ "
        if character.isascii():
            return "{" + character + "}"
        # letters outside of ASCII are not available in math mode
        return r"\mbox{\normalfont\textit{" + character + "}}"

    return "".join(map(escape, text))


class TikzBackend(PlotBackend):
    """TikZ/LaTeX Backend for Publication-Quality Network Graphics.

    Generates high-quality vector graphics using LaTeX's TikZ package.
    The backend mainly uses the [`tikz-network`](https://github.com/hackl/tikz-network)
    package to create detailed and customizable visualizations. This backend
    is optimized for static networks and provides publication-ready output with
    precise control over visual elements.

    !!! info "Supported Operations"
        - **Formats**: SVG, PDF, TeX
        - **Networks**: Static graphs only
        - **Styling**: Full customization support
        - **Layouts**: All pathpyG layout algorithms

    The backend automatically handles LaTeX compilation, temporary file management,
    and format conversion to deliver clean, scalable graphics suitable for
    academic publications and professional presentations.

    Attributes:
        plot: The PathPyPlot instance containing graph data and configuration
        show_labels: Whether to display node labels in the output
        _kind: Type of plot being processed (for now only "static" supported)

    Example:
        ```python
        # The backend is typically used via pp.plot()
        import pathpyG as pp

        g = pp.Graph.from_edge_list([("A", "B"), ("B", "C")])
        pp.plot(g, backend="tikz")
        ```
        <img src="../../plot/tikz_backend_example.svg" alt="Example TikZ Backend Output" width="550"/>
    """

    def __init__(self, plot: PathPyPlot, show_labels: bool):
        """Initialize the TikZ backend with plot data and configuration.

        Sets up the backend to process the provided plot data and validates
        that the plot type is supported by the TikZ backend.

        Args:
            plot: PathPyPlot instance containing graph data, layout, and styling
            show_labels: Whether to display node labels in the generated output

        Raises:
            ValueError: If the plot type is not supported by the TikZ backend

        Note:
            Currently only static NetworkPlot instances are supported.
            Temporal networks require, e.g. the manim backend instead.
        """
        super().__init__(plot, show_labels=show_labels)
        self._kind = SUPPORTED_KINDS.get(type(plot), None)  # type: ignore[arg-type]
        if self._kind is None:
            logger.error(f"Plot of type {type(plot)} not supported by Tikz backend.")
            raise ValueError(f"Plot of type {type(plot)} not supported.")

    def save(self, filename: str) -> None:
        """Save the network visualization to a file in the specified format.

        Automatically detects the output format from the file extension and
        performs the necessary compilation steps. Supports TeX (raw LaTeX),
        PDF (compiled document), and SVG (vector graphics) formats.

        Args:
            filename: Output file path with extension (.tex, .pdf, or .svg)

        Raises:
            NotImplementedError: If the file extension is not supported

        Note:
            PDF and SVG compilation requires LaTeX toolchain installation.
            The method handles temporary file creation and cleanup automatically.
        """
        if filename.endswith("tex"):
            # an error in to_tex must not leave an empty file behind
            tex = self.to_tex()
            with open(filename, "w+") as new:
                new.write(tex)
        elif filename.endswith("pdf"):
            # compile temporary pdf
            temp_file, temp_dir = self.compile_pdf()
            try:
                # Copy a file with new name
                shutil.copy(temp_file, filename)
            finally:
                # remove the temporal directory
                shutil.rmtree(temp_dir)
        elif filename.endswith("svg"):
            # compile temporary svg
            temp_file, temp_dir = self.compile_svg()
            try:
                # Copy a file with new name
                shutil.copy(temp_file, filename)
            finally:
                # remove the temporal directory
                shutil.rmtree(temp_dir)
        else:
            raise NotImplementedError

    def show(self) -> None:
        """Display the network visualization in the current environment.

        Compiles the network to SVG format and displays it either inline
        (in Jupyter notebooks) or opens it in the default web browser.
        The display method is automatically chosen based on the environment.

        The method creates temporary files for compilation and cleans them
        up automatically after display.

        Environment Detection:
            - **Interactive (Jupyter)**: Displays SVG inline using IPython.display
            - **Non-interactive**: Opens SVG file in default web browser

        Note:
            Requires LaTeX toolchain with TikZ and dvisvgm for SVG compilation.
            Temporary files are automatically cleaned up after a brief delay.
        """
        # compile temporary pdf
        temp_file, temp_dir = self.compile_svg()

        try:
            if config["environment"]["interactive"]:
                from IPython.display import SVG, display

                # open the file, read the content and display it
                # workaround because it is not possible to embed files in vs code
                # https://github.com/microsoft/vscode-jupyter/discussions/13769
                with open(temp_file, "r") as svg_file:
                    svg = SVG(svg_file.read())
                display(svg)
            else:
                # open the file in the webbrowser
                webbrowser.open(r"file:///" + temp_file)

            # Wait for .1 second before temp file is deleted
            time.sleep(0.1)
        finally:
            # remove the temporal directory
            shutil.rmtree(temp_dir)

    def compile_svg(self) -> tuple:
        """Compile LaTeX source to SVG format using the LaTeX toolchain.

        Performs a complete compilation workflow: TeX → DVI → SVG conversion.
        Uses latexmk for robust LaTeX compilation and dvisvgm for high-quality
        SVG conversion with proper text rendering.

        Returns:
            tuple: (svg_file_path, temp_directory_path) for the compiled SVG

        Raises:
            AttributeError: If LaTeX compilation fails or required tools are missing

        Compilation Steps:
            1. Generate temporary directory and save TeX source
            2. Run latexmk to compile TeX → DVI
            3. Use dvisvgm to convert DVI → SVG
            4. Return paths for file access and cleanup

        Note:
            Both latexmk and dvisvgm must be available in the system PATH.
        """
        with _compile_folder() as temp_dir:
            # save the tex file
            self.save("default.tex")

            # latex compiler
            command = [
                "latexmk",
                "-dvi",
                "-no-shell-escape",
                "--interaction=nonstopmode",
                "default.tex",
            ]
            try:
                subprocess.check_output(command, stderr=subprocess.STDOUT)
            except subprocess.CalledProcessError as e:
                logger.error("latexmk compiler failed with output:\n%s", e.output.decode())
                raise AttributeError from e

            # dvisvgm command
            command = [
                "dvisvgm",
                "default.dvi",
                "-o",
                "default.svg",
            ]
            try:
                subprocess.check_output(command, stderr=subprocess.STDOUT)
            except subprocess.CalledProcessError as e:
                logger.error("dvisvgm command failed with output:\n%s", e.output.decode())
                raise AttributeError from e

        # return the name of the folder and temp svg file
        return os.path.join(temp_dir, "default.svg"), temp_dir

    def compile_pdf(self) -> tuple:
        """Compile LaTeX source to PDF format using pdflatex.

        Generates a high-quality PDF document suitable for printing and
        publication. Uses latexmk with PDF mode for robust compilation
        and automatic dependency handling.

        Returns:
            tuple: (pdf_file_path, temp_directory_path) for the compiled PDF

        Raises:
            AttributeError: If LaTeX compilation fails or pdflatex is not available

        Note:
            Requires latexmk and a PDF-capable LaTeX engine (pdflatex, xelatex, etc.).
        """
        with _compile_folder() as temp_dir:
            # save the tex file
            self.save("default.tex")

            # latex compiler
            command = [
                "latexmk",
                "--pdf",
                "-no-shell-escape",
                "--interaction=nonstopmode",
                "default.tex",
            ]
            try:
                subprocess.check_output(command, stderr=subprocess.STDOUT)
            except subprocess.CalledProcessError as e:
                logger.error("latexmk compiler failed with output:\n%s", e.output.decode())
                raise AttributeError from e

        # return the name of the folder and temp pdf file
        return os.path.join(temp_dir, "default.pdf"), temp_dir

    def to_tex(self) -> str:
        """Generate complete LaTeX document with TikZ network visualization.

        Combines the network data with a LaTeX template to create a complete
        document ready for compilation. The template includes all necessary
        packages, document setup, and TikZ drawing commands.

        Returns:
            str: Complete LaTeX document source code

        Process:
            1. **Load template** - Retrieves the appropriate template for the plot type
            2. **Generate TikZ** - Converts network data to TikZ drawing commands
            3. **Template substitution** - Fills template variables with graph data
            4. **Return final string** - Complete LaTeX document ready for compilation

        Template Variables:
            - `$classoptions`: LaTeX class options
            - `$width`, `$height`: Document dimensions
            - `$margin`: Margin around the drawing area
            - `$tikz`: TikZ drawing commands for nodes and edges

        Note:
            The generated document is self-contained and includes all necessary
            TikZ packages and configuration for network visualization.

        Raises:
            ValueError: If the margin, a size, an opacity or a color is not valid.
        """
        # get path to the pathpy templates
        template_dir = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            os.path.normpath("_tikz/templates"),
        )

        # get template files
        with open(os.path.join(template_dir, "static.tex")) as template:
            tex_template = template.read()

        # generate data
        data = self.to_tikz()

        # fill template with data
        tex = Template(tex_template).substitute(
            classoptions=self.config.get("latex_class_options"),
            width=unit_str_to_float(self.config.get("width"), "cm"),  # type: ignore[arg-type]
            height=unit_str_to_float(self.config.get("height"), "cm"),  # type: ignore[arg-type]
            margin=_check_number("margin", self.config.get("margin")),
            tikz=data,
        )

        return tex

    def to_tikz(self) -> str:
        r"""Generate TikZ drawing commands for the network visualization.

        Converts the processed graph data (nodes, edges, layout) into TikZ-specific
        drawing commands. Handles node positioning, styling, edge routing, and
        label placement according to the configured visualization parameters.

        Returns:
            str: TikZ drawing commands ready for inclusion in LaTeX document

        Generated Elements:
            - **Node commands** - `\Vertex` with labels, positions, colors, and sizes
            - **Edge commands** - `\Edge` with styling and optional curvature

        Note:
            The output assumes the tikz-network package is loaded in the template.
            Coordinates are assumed to be normalized to [0, 1] range and scaled
            according to the specified document dimensions.

        Raises:
            ValueError: If the size of a node is not a number, if another size or an
                opacity is not a number or a number with a TeX unit, or if a color
                is missing or not a color.
        """
        tikz = ""
        node_names, source_names, target_names = self._tikz_names()
        # generate node strings
        if not self.data["nodes"].empty:
            # the size is scaled below, which is not possible with a unit
            for size in self.data["nodes"]["size"].dropna():
                if isinstance(size, str) or not _TEX_NUMBER.fullmatch(str(_fraction_to_float(size))):
                    raise ValueError(f"node_size must be a number without a unit, but got {size!r}.")
            node_strings: pd.Series = "\\Vertex["
            # show labels if specified
            if self.show_labels and self._kind == "static":
                node_strings += "label={$" + self.data["nodes"].index.astype(str).map(self._label_to_tex) + "$},"
                node_strings += (
                    r"fontsize=\fontsize{" + str(int(0.6 * self.data["nodes"]["size"].mean())) + r"}{10}\selectfont,"
                )
            node_strings += _colors_to_tex("node_color", self.data["nodes"]["color"])
            # add other options
            node_strings += "size=" + (self.data["nodes"]["size"] * 0.075).astype(str) + ","
            opacities = _numbers_to_tex("node_opacity", self.data["nodes"]["opacity"])
            node_strings += "opacity=" + opacities + ",style={draw opacity=" + opacities + "},"
            # add position
            node_strings += (
                "x="
                + ((self.data["nodes"]["x"] - 0.5) * unit_str_to_float(self.config["width"], "cm")).astype(str)
                + ","
            )
            node_strings += (
                "y="
                + ((self.data["nodes"]["y"] - 0.5) * unit_str_to_float(self.config["height"], "cm")).astype(str)
                + "]"
            )
            # add node name
            node_strings += "{" + node_names + "};\n"
            tikz += node_strings.str.cat()

            if self.show_labels and self._kind == "unfolded":
                # add labels at the starting nodes only
                min_time = self.data["nodes"]["start"].min()
                offset = 0.06 * self.data["nodes"]["size"].mean()
                sign = 1 if self.config["orientation"] in ["down", "left"] else -1
                label_df = self.data["nodes"].assign(name=node_names)
                label_df = label_df[label_df["start"] == min_time]
                label_strings: pd.Series = "\\Vertex["
                label_strings += "label={$" + label_df.index.map(lambda x: _escape_label(str(x[0]))) + "$},"
                label_strings += "fontsize=\\fontsize{" + str(int(label_df["size"].mean())) + "}{10}\\selectfont,"
                label_strings += "opacity=0.0,style={draw=none},"
                label_strings += (
                    "x="
                    + (
                        (label_df["x"] - 0.5) * unit_str_to_float(self.config["width"], "cm")
                        + (sign * offset if self.config["orientation"] in ["left", "right"] else 0)
                    ).astype(str)
                    + ","
                )
                label_strings += (
                    "y="
                    + (
                        (label_df["y"] - 0.5) * unit_str_to_float(self.config["height"], "cm")
                        + (sign * offset if self.config["orientation"] in ["down", "up"] else 0)
                    ).astype(str)
                    + "]"
                )
                label_strings += "{label_" + label_df["name"] + "};\n"
                tikz += label_strings.str.cat()

                # add timestamps at the border
                time_df = self.data["nodes"].assign(name=node_names).iloc[: self.data["nodes"]["end"].max()].copy()
                time_df.loc[:, ["x", "y"]] = (time_df[["x", "y"]] + time_df[["x", "y"]].shift(-1)) / 2
                time_df = time_df.iloc[:-1]
                time_strings: pd.Series = "\\Vertex["
                time_strings += "label={$" + time_df["start"].astype(str).map(_escape_label) + "$},"
                time_strings += "fontsize=\\fontsize{" + str(int(time_df["size"].mean())) + "}{10}\\selectfont,"
                time_strings += "opacity=0.0,style={draw=none},"
                time_strings += (
                    "x="
                    + (
                        (time_df["x"] - 0.5) * unit_str_to_float(self.config["width"], "cm")
                        - (offset if self.config["orientation"] in ["up", "down"] else 0)
                    ).astype(str)
                    + ","
                )
                time_strings += (
                    "y="
                    + (
                        (time_df["y"] - 0.5) * unit_str_to_float(self.config["height"], "cm")
                        - (offset if self.config["orientation"] in ["left", "right"] else 0)
                    ).astype(str)
                    + "]"
                )
                time_strings += "{time_" + time_df["name"] + "};\n"
                tikz += time_strings.str.cat()

        # generate edge strings
        if not self.data["edges"].empty:
            edge_strings: pd.Series = "\\Edge["
            if self.config["curved"]:
                edge_strings += "bend=15,"
            if self.config["directed"]:
                edge_strings += "Direct,"
            edge_strings += _colors_to_tex("edge_color", self.data["edges"]["color"])
            edge_strings += "lw=" + _numbers_to_tex("edge_size (or edge_weight)", self.data["edges"]["size"]) + ","
            edge_strings += "opacity=" + _numbers_to_tex("edge_opacity", self.data["edges"]["opacity"]) + "]"
            edge_strings += "(" + source_names + ")(" + target_names + ");\n"
            tikz += edge_strings.str.cat()

        return tikz

    def _tikz_names(self) -> tuple[pd.Series, pd.Series, pd.Series]:
        """Return the TikZ names of the nodes and of the two ends of every edge.

        TikZ gives a meaning to many characters in the name of a node, for example to
        a full stop or a colon. Only a name of plain letters and digits is therefore
        kept, also if several of them are joined by `->`. In a time-unfolded plot, the
        time follows after a hyphen. Every other node is called `node--<number>`. No
        name that is kept contains two hyphens in a row.
        """

        def key(node: Any) -> tuple:
            return (str(node[0]), node[1]) if isinstance(node, tuple) else (str(node),)

        nodes = [key(node) for node in self.data["nodes"].index]
        edges = [(key(source), key(target)) for source, target in self.data["edges"].index]
        known = set(nodes)
        # an end of an edge without a row in the node data gets a name of its own
        others = [end for end in dict.fromkeys(end for edge in edges for end in edge) if end not in known]

        names: list[str] = []
        used: set[str] = set()
        for number, node in enumerate(nodes + others):
            name = "-".join(map(str, node))
            is_plain = _PLAIN_NAME.fullmatch(node[0]) and all(_PLAIN_TIME.fullmatch(str(time)) for time in node[1:])
            if not is_plain or name in used:
                name = f"node--{number}"
            used.add(name)
            names.append(name)

        name_of = dict(zip(nodes + others, names))
        edge_index = self.data["edges"].index
        return (
            pd.Series(names[: len(nodes)], index=self.data["nodes"].index, dtype=object),
            pd.Series([name_of[source] for source, _ in edges], index=edge_index, dtype=object),
            pd.Series([name_of[target] for _, target in edges], index=edge_index, dtype=object),
        )

    def _label_to_tex(self, node_label: str) -> str:
        """Return TeX code that prints the label literally, with a symbol for the separator."""
        separator = self.config["separator"]
        symbol = self._replace_with_LaTeX_math_symbol(separator)
        if symbol == separator:
            return _escape_label(node_label)
        return symbol.join(_escape_label(part) for part in node_label.split(separator))

    def _replace_with_LaTeX_math_symbol(self, node_label: str) -> str:
        """Replace certain symbols with LaTeX math symbols."""
        replacements = {
            "->": r"\to ",
            "<-": r"\gets ",
            "<->": r"\leftrightarrow ",
            "=>": r"\Rightarrow ",
            "<=": r"\Leftarrow ",
            "<=>": r"\Leftrightarrow ",
            "!=": r"\neq ",
        }
        if self.config["separator"].strip() in replacements:
            node_label = node_label.replace(
                self.config["separator"],
                replacements[self.config["separator"].strip()],
            )
        return node_label
