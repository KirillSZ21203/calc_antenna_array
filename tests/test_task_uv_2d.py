import math
import tomllib

import pytest

from antarray.tasks import TaskUV2D, Tasks, TOMLError


def test_uv_default_mag_phases():
    toml = """
[general]
frequency = 1e9
coord_x = [0.1, 0.2, 0.3, 0.4, 0.5]
coord_y = [1.0, 2.0, 3.0, 4.0, 5.0]

[[tasks]]
task = "uv_2d"
step_u = 0.01
step_v = 0.02
"""

    tasks = Tasks(tomllib.loads(toml), ".")
    assert len(tasks.tasks) == 1

    task = tasks.tasks[0]

    assert isinstance(task, TaskUV2D)
    assert math.isclose(task.freq, 1e9)

    assert math.isclose(task.coord[0, 0], 0.1)
    assert math.isclose(task.coord[0, 1], 1.0)

    assert math.isclose(task.coord[4, 0], 0.5)
    assert math.isclose(task.coord[4, 1], 5.0)

    assert math.isclose(task.step_u, 0.01)
    assert math.isclose(task.step_v, 0.02)

    assert math.isclose(task.mag[0], 1.0)
    assert math.isclose(task.mag[4], 1.0)

    assert math.isclose(task.phases_deg[0], 0.0)
    assert math.isclose(task.phases_deg[4], 0.0)


def test_uv_mag_phases():
    toml = """
[general]
frequency = 1e9
coord_x = [0.1, 0.2, 0.3, 0.4, 0.5]
coord_y = [1.0, 2.0, 3.0, 4.0, 5.0]
mag = [10.0, 10.1, 10.2, 10.3, 10.4]
phases = [1.0, 1.1, 1.2, 1.3, 1.4]

[[tasks]]
task = "uv_2d"
step_u = 0.01
step_v = 0.02
"""

    tasks = Tasks(tomllib.loads(toml), ".")
    assert len(tasks.tasks) == 1

    task = tasks.tasks[0]

    assert isinstance(task, TaskUV2D)

    assert math.isclose(task.mag[0], 10.0)
    assert math.isclose(task.mag[1], 10.1)
    assert math.isclose(task.mag[2], 10.2)
    assert math.isclose(task.mag[3], 10.3)
    assert math.isclose(task.mag[4], 10.4)

    assert math.isclose(task.phases_deg[0], 1.0)
    assert math.isclose(task.phases_deg[1], 1.1)
    assert math.isclose(task.phases_deg[2], 1.2)
    assert math.isclose(task.phases_deg[3], 1.3)
    assert math.isclose(task.phases_deg[4], 1.4)


def test_uv_mag_from_task():
    toml = """
[general]
frequency = 1e9
coord_x = [0.1, 0.2, 0.3, 0.4, 0.5]
coord_y = [1.0, 2.0, 3.0, 4.0, 5.0]
mag = [10.0, 10.1, 10.2, 10.3, 10.4]
phases = [1.0, 1.1, 1.2, 1.3, 1.4]

[[tasks]]
task = "uv_2d"
mag = [100.0, 100.1, 100.2, 100.3, 100.4]
step_u = 0.01
step_v = 0.02
"""

    tasks = Tasks(tomllib.loads(toml), ".")
    assert len(tasks.tasks) == 1

    task = tasks.tasks[0]

    assert isinstance(task, TaskUV2D)

    assert math.isclose(task.mag[0], 100.0)
    assert math.isclose(task.mag[1], 100.1)
    assert math.isclose(task.mag[2], 100.2)
    assert math.isclose(task.mag[3], 100.3)
    assert math.isclose(task.mag[4], 100.4)


def test_uv_phases_from_task():
    toml = """
[general]
frequency = 1e9
coord_x = [0.1, 0.2, 0.3, 0.4, 0.5]
coord_y = [1.0, 2.0, 3.0, 4.0, 5.0]
mag = [10.0, 10.1, 10.2, 10.3, 10.4]
phases = [1.0, 1.1, 1.2, 1.3, 1.4]

[[tasks]]
task = "uv_2d"
phases = [21.0, 21.1, 21.2, 21.3, 21.4]
step_u = 0.01
step_v = 0.02
"""

    tasks = Tasks(tomllib.loads(toml), ".")
    assert len(tasks.tasks) == 1

    task = tasks.tasks[0]

    assert isinstance(task, TaskUV2D)

    assert math.isclose(task.phases_deg[0], 21.0)
    assert math.isclose(task.phases_deg[1], 21.1)
    assert math.isclose(task.phases_deg[2], 21.2)
    assert math.isclose(task.phases_deg[3], 21.3)
    assert math.isclose(task.phases_deg[4], 21.4)


def test_uv_phases_scan():
    toml = """
[general]
frequency = 1e9
coord_x = [0.1, 0.2, 0.3, 0.4, 0.5]
coord_y = [1.0, 2.0, 3.0, 4.0, 5.0]
mag = [10.0, 10.1, 10.2, 10.3, 10.4]

[[tasks]]
task = "uv_2d"
step_u = 0.01
step_v = 0.02
scan_phi = 45
scan_theta = 30
"""

    tasks = Tasks(tomllib.loads(toml), ".")
    assert len(tasks.tasks) == 1

    task = tasks.tasks[0]

    assert isinstance(task, TaskUV2D)
    assert task.phases_deg[0] != 0
    assert task.phases_deg[1] != 0
    assert task.phases_deg[2] != 0
    assert task.phases_deg[3] != 0
    assert task.phases_deg[4] != 0


@pytest.mark.parametrize("removed_line", [8, 9])
def test_uv_required_params(removed_line):
    toml_src = """
[general]
frequency = 1e9
coord_x = [0.1, 0.2, 0.3, 0.4, 0.5]
coord_y = [1.0, 2.0, 3.0, 4.0, 5.0]

[[tasks]]
task = "uv_2d"
step_u = 0.01
step_v = 0.02
"""

    lines = toml_src.splitlines()
    del lines[removed_line]
    toml = "\n".join(lines)
    tasks = Tasks(tomllib.loads(toml), ".")
    with pytest.raises(TOMLError):
        tasks.tasks
