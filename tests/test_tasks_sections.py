import tomllib
from antarray.tasks import TOMLError, Tasks

import pytest


def test_main_sections():
    toml = """
[general]

[[tasks]]
"""

    Tasks(tomllib.loads(toml), ".")


def test_no_general_section():
    toml = """
# [general]

[[tasks]]
"""

    with pytest.raises(TOMLError):
        Tasks(tomllib.loads(toml), ".")


def test_no_tasks_section():
    toml = """
[general]

# [[tasks]]
"""

    with pytest.raises(TOMLError):
        Tasks(tomllib.loads(toml), ".")
