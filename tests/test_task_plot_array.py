import math
import tomllib

import pytest

from antarray import apertures
from antarray.tasks import TaskPlotArray, Tasks, TOMLError

def test_round_aperture():
    toml = """
[general]
frequency = 1e9

coord_x = [0.1, 0.2, 0.3, 0.4, 0.5]
coord_y = [1.0, 2.0, 3.0, 4.0, 5.0]

[[tasks]]
task = "plot_array"
element_sx = 10e-3
element_sy = 9e-3
shape = "round"
diameter = 150e-3
"""

    tasks = Tasks(tomllib.loads(toml), ".")
    assert len(tasks.tasks) == 1

    task = tasks.tasks[0]
    assert isinstance(task, TaskPlotArray)
    assert isinstance(task.aperture, apertures.RoundAperture)
    assert math.isclose(task.element_sx, 10e-3)
    assert math.isclose(task.element_sy, 9e-3)
    assert math.isclose(task.aperture.diameter, 150e-3)

def test_rect_aperture():
    toml = """
[general]
frequency = 1e9
coord_x = [0.1, 0.2, 0.3, 0.4, 0.5]
coord_y = [1.0, 2.0, 3.0, 4.0, 5.0]

[[tasks]]
task = "plot_array"
element_sx = 10e-3
element_sy = 9e-3
shape = "rect"
rect_sx = 110e-3
rect_sy = 120e-3
"""

    tasks = Tasks(tomllib.loads(toml), ".")
    assert len(tasks.tasks) == 1

    task = tasks.tasks[0]
    assert isinstance(task, TaskPlotArray)
    assert isinstance(task.aperture, apertures.RectAperture)
    assert math.isclose(task.element_sx, 10e-3)
    assert math.isclose(task.element_sy, 9e-3)
    assert math.isclose(task.aperture.size_x, 110e-3)
    assert math.isclose(task.aperture.size_y, 120e-3)


@pytest.mark.parametrize("removed_line", [8, 9, 10, 11])
def test_round_aperture_required_params(removed_line):
    toml_src = """
[general]
frequency = 1e9
coord_x = [0.1, 0.2, 0.3, 0.4, 0.5]
coord_y = [1.0, 2.0, 3.0, 4.0, 5.0]

[[tasks]]
task = "plot_array"
element_sx = 10e-3
element_sy = 9e-3
shape = "round"
diameter = 150e-3
"""

    lines = toml_src.splitlines()
    del lines[removed_line]
    toml = "\n".join(lines)
    tasks = Tasks(tomllib.loads(toml), ".")
    with pytest.raises(TOMLError):
        tasks.tasks


@pytest.mark.parametrize("removed_line", [8, 9, 10, 11, 12])
def test_rect_aperture_required_params(removed_line):
    toml_src = """
[general]
frequency = 1e9
coord_x = [0.1, 0.2, 0.3, 0.4, 0.5]
coord_y = [1.0, 2.0, 3.0, 4.0, 5.0]

[[tasks]]
task = "plot_array"
element_sx = 10e-3
element_sy = 9e-3
shape = "rect"
rect_sx = 110e-3
rect_sy = 120e-3
"""

    lines = toml_src.splitlines()
    del lines[removed_line]
    toml = "\n".join(lines)
    tasks = Tasks(tomllib.loads(toml), ".")
    with pytest.raises(TOMLError):
        tasks.tasks
