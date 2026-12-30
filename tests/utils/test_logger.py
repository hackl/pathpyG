"""Tests of what the import of pathpyG does to the logging of a program, each in a new Python process."""

import subprocess
import sys

import pytest

MODULES = ["pathpyG", "pathpyG.utils.tensor"]


def run(folder, code):
    """Run the code in a new process that is started in the given folder and return the process."""
    # isolated from the test run: only the import path is handed over
    code = f"import sys\nsys.path[:0] = {sys.path!r}\n{code}"
    process = subprocess.run([sys.executable, "-c", code], cwd=folder, capture_output=True, text=True)
    assert process.returncode == 0, process.stderr
    return process


@pytest.mark.parametrize("module", MODULES)
def test_import_leaves_the_logging_of_the_program_alone(tmp_path, module):
    """The root logger keeps its handlers and its level, and no existing logger is switched off."""
    run(
        tmp_path,
        f"""
import logging, numpy, torch, torch_geometric, matplotlib.pyplot
root, handler = logging.getLogger(), logging.StreamHandler()
root.addHandler(handler)
root.setLevel(logging.INFO)
own = logging.getLogger("my_program")
handlers = list(root.handlers)
existing = [x for x in logging.root.manager.loggerDict.values() if isinstance(x, logging.Logger) and not x.disabled]
import {module}
assert root.handlers == handlers, root.handlers
assert root.level == logging.INFO, root.level
assert own in existing
assert [x.name for x in existing if x.disabled] == []
""",
    )


@pytest.mark.parametrize("module", MODULES)
def test_import_writes_no_file(tmp_path, module):
    """The current folder stays empty."""
    run(tmp_path, f"import {module}")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("module", MODULES)
def test_import_does_not_read_a_local_logging_file(tmp_path, module):
    """A file logging.toml in the current folder can run code if it is given to `logging.config.fileConfig`."""
    marker = tmp_path / "marker"
    (tmp_path / "logging.toml").write_text(
        f"""[loggers]
keys=root
[handlers]
keys=own
[formatters]
keys=
[logger_root]
level=ERROR
handlers=own
[handler_own]
class=FileHandler
args=({str(marker)!r},)
"""
    )
    process = run(tmp_path, f"import {module}")
    assert not marker.exists()
    assert "logging.toml" not in process.stdout + process.stderr


def test_logger_has_only_a_null_handler(tmp_path):
    """The logger `pathpyG` prints nothing by itself, and it is the one that pathpyG offers."""
    process = run(
        tmp_path,
        """
import logging
import pathpyG
from pathpyG.utils.logger import logger
assert logger is pathpyG.logger is logging.getLogger("pathpyG")
assert [type(handler) for handler in logger.handlers] == [logging.NullHandler]
assert logger.level == logging.NOTSET and logger.propagate
pathpyG.io.sql.logger.error("a message that nobody asked for")
""",
    )
    assert "nobody asked for" not in process.stdout + process.stderr


@pytest.mark.parametrize("configure_first", [False, True])
def test_program_can_show_the_messages(tmp_path, configure_first):
    """`logging.basicConfig` works before and after the import, and without it nothing is printed."""
    steps = ["logging.basicConfig(level=logging.INFO)", "import pathpyG as pp"]
    code = """
import pandas as pd
pp.io.df_to_temporal_graph(pd.DataFrame([["a", "b", 1], ["b", "c", 2]]))
"""
    process = run(tmp_path, "\n".join(["import logging", *(steps if configure_first else steps[::-1]), code]))
    assert "INFO:pathpyG.io.pandas:Interpreting first three columns" in process.stderr
    assert process.stdout == ""

    process = run(tmp_path, "import pathpyG as pp" + code)
    assert "Interpreting first three columns" not in process.stdout + process.stderr


def test_every_module_logs_under_its_own_name(tmp_path):
    """All loggers are children of `pathpyG`, so a program can select the messages of pathpyG or of a part of it."""
    run(
        tmp_path,
        """
import logging, pkgutil, importlib
import pathpyG
for module in pkgutil.walk_packages(pathpyG.__path__, "pathpyG."):
    if "_manim" not in module.name:  # an optional dependency
        importlib.import_module(module.name)
modules = {name: module for name, module in sys.modules.items() if name.startswith("pathpyG.")}
loggers = {name: getattr(module, "logger", None) for name, module in modules.items()}
loggers = {name: logger.name for name, logger in loggers.items() if isinstance(logger, logging.Logger)}
assert loggers.pop("pathpyG.utils.logger") == "pathpyG"
assert len(loggers) > 10
assert [name for name, logger in loggers.items() if name != logger] == []
""",
    )


def test_program_can_write_the_messages_to_a_file(tmp_path):
    """A handler on the logger `pathpyG` receives the messages of all modules, and no others."""
    run(
        tmp_path,
        """
import logging
import pandas as pd
import pathpyG as pp
logging.getLogger("pathpyG").addHandler(logging.FileHandler("pathpyG.log"))
logging.getLogger("pathpyG").setLevel(logging.INFO)
logging.getLogger("my_program").error("not a message of pathpyG")
pp.io.df_to_temporal_graph(pd.DataFrame([["a", "b", 1], ["b", "c", 2]]))
""",
    )
    assert (tmp_path / "pathpyG.log").read_text() == "Interpreting first three columns as v, w, t\n"


MANIM_MODULES = ["pathpyG.visualisations._manim.backend", "pathpyG.visualisations._manim.temporal_graph_scene"]


@pytest.mark.parametrize("module", MANIM_MODULES)
@pytest.mark.parametrize("configure", ["", "logging.basicConfig(level=logging.ERROR)"])
def test_manim_backend_leaves_the_root_logger_alone(tmp_path, module, configure):
    """The root logger keeps its handlers and its level, although manim changes both when it is imported."""
    pytest.importorskip("manim")
    run(
        tmp_path,
        f"""
import logging
import pathpyG
{configure}
root = logging.getLogger()
handlers, level = list(root.handlers), root.level
import {module}
assert root.handlers == handlers, root.handlers
assert root.level == level, root.level
assert logging.getLogger("manim").handlers and not logging.getLogger("manim").propagate
""",
    )


def test_program_can_configure_logging_after_the_manim_backend(tmp_path):
    """`logging.basicConfig` has an effect after the first use of the manim backend."""
    pytest.importorskip("manim")
    process = run(
        tmp_path,
        """
import logging
import pathpyG.visualisations._manim.backend
logging.getLogger("my_program").warning("before the configuration")
logging.basicConfig(level=logging.INFO, format="%(levelname)s from %(name)s")
root = logging.getLogger()
assert [type(handler) for handler in root.handlers] == [logging.StreamHandler] and root.level == logging.INFO
logging.getLogger("my_program").info("after the configuration")
""",
    )
    assert process.stderr.splitlines() == ["before the configuration", "INFO from my_program"]
    assert process.stdout == ""


# code that runs once while manim is imported, after manim has set up its own logger
DURING_THE_IMPORT = """
class DuringTheImport:
    done = False

    def find_spec(self, name, path=None, target=None):
        if name.startswith("manim.") and logging.getLogger("manim").handlers and not self.done:
            DuringTheImport.done = True
            during_the_import()

sys.meta_path.insert(0, DuringTheImport())
import pathpyG.visualisations._manim.backend
assert DuringTheImport.done
"""


@pytest.mark.parametrize(
    "configure, handler",
    [
        ("root.addHandler(own); root.setLevel(logging.DEBUG)", "own"),
        ("logging.basicConfig(level=logging.DEBUG, handlers=[own])", "own"),
    ],
)
def test_manim_backend_keeps_what_the_program_configures_during_the_import(tmp_path, configure, handler):
    """A handler and a level that the program sets while manim is imported are kept."""
    pytest.importorskip("manim")
    run(
        tmp_path,
        f"""
import logging
import pathpyG
root, own = logging.getLogger(), logging.NullHandler()

def during_the_import():
    {configure}
{DURING_THE_IMPORT}
assert root.handlers == [{handler}], root.handlers
assert root.level == logging.DEBUG, root.level
""",
    )


def test_messages_during_the_import_of_manim_appear_as_without_it(tmp_path):
    """A warning is printed once, by the handler of its logger or by Python, and not for a silent library."""
    pytest.importorskip("manim")
    process = run(
        tmp_path,
        f"""
import logging
import pathpyG
own = logging.StreamHandler()
own.setFormatter(logging.Formatter("my handler: %(message)s"))
logging.getLogger("my_program").addHandler(own)
logging.getLogger("silent_library").addHandler(logging.NullHandler())

def during_the_import():
    logging.getLogger("my_program").warning("with a handler")
    logging.getLogger("silent_library").warning("silent")
    logging.getLogger("other_library").warning("without a handler")
    logging.getLogger("other_library").info("not shown")
{DURING_THE_IMPORT}
""",
    )
    assert process.stderr.splitlines() == ["my handler: with a handler", "without a handler"]
    assert process.stdout == ""


def test_root_logger_is_unchanged_if_manim_cannot_be_imported(tmp_path):
    """The plot function reports the missing backend, and the root logger has no handler left over."""
    run(
        tmp_path,
        """
import logging
import pathpyG as pp
sys.modules["manim"] = None
root = logging.getLogger()
level = root.level
graph = pp.TemporalGraph.from_edge_list([("a", "b", 0), ("b", "c", 1)])
for _ in range(2):
    try:
        pp.plot(graph, backend="manim", filename="video.mp4")
    except ImportError as error:
        assert str(error) == "The <manim> backend could not be imported.", error
    else:
        raise AssertionError("no error")
    assert root.handlers == [] and root.level == level, (root.handlers, root.level)
""",
    )


def test_manim_keeps_the_handler_that_a_program_asked_it_for(tmp_path):
    """A program that imports manim itself gets the root logger as manim sets it up."""
    pytest.importorskip("manim")
    run(
        tmp_path,
        """
import logging
import manim
root = logging.getLogger()
handlers, level = list(root.handlers), root.level
assert handlers
import pathpyG.visualisations._manim.backend
assert root.handlers == handlers and root.level == level
""",
    )
