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


def test_logger_is_not_configured(tmp_path):
    """The logger that pathpyG offers has no level and no handler that writes something."""
    run(
        tmp_path,
        """
import logging
import pathpyG
from pathpyG.utils.logger import logger
assert logger is pathpyG.logger is logging.getLogger("pathpyG")
assert [handler for handler in logger.handlers if not isinstance(handler, logging.NullHandler)] == []
assert logger.level == logging.NOTSET and logger.propagate
""",
    )


@pytest.mark.parametrize("configure_first", [False, True])
def test_program_can_show_the_messages(tmp_path, configure_first):
    """`logging.basicConfig` works before and after the import, and without it nothing is printed."""
    steps = ["logging.basicConfig(level=logging.INFO)", "import pathpyG as pp"]
    code = """
import pandas as pd
pp.io.df_to_temporal_graph(pd.DataFrame([["a", "b", 1], ["b", "c", 2]]))
"""
    process = run(tmp_path, "\n".join(["import logging", *(steps if configure_first else steps[::-1]), code]))
    assert "Interpreting first three columns" in process.stderr
    assert process.stdout == ""

    process = run(tmp_path, "import pathpyG as pp" + code)
    assert "Interpreting first three columns" not in process.stdout + process.stderr
