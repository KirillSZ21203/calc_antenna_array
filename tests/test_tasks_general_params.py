import math
import tomllib

import numpy as np
import pytest

from antarray.tasks import Tasks, TOMLError


def test_frequency_param():
    toml = """
[general]
frequency = 1e9

[[tasks]]
"""

    tasks = Tasks(tomllib.loads(toml), ".")
    assert math.isclose(tasks.frequency, 1e9)


def test_frequency_error():
    toml = """
[general]
# frequency = 1e9

[[tasks]]
"""

    tasks = Tasks(tomllib.loads(toml), ".")
    with pytest.raises(TOMLError):
        tasks.frequency


def test_geometry_tsv_elements_count():
    toml = """
[general]
coord_tsv = "tsv files/testdata/example_01.tsv"

[[tasks]]
"""

    tasks = Tasks(tomllib.loads(toml), ".")
    coord = tasks.coord
    assert coord.shape[0] == 32
    assert coord.shape[1] == 2


def test_geometry_array_elements():
    toml = """
[general]
frequency = 1e9
coord_x = [0.1, 0.2, 0.3, 0.4, 0.5]
coord_y = [1.0, 2.0, 3.0, 4.0, 5.0]

[[tasks]]
"""

    tasks = Tasks(tomllib.loads(toml), ".")
    coord = tasks.coord
    assert coord.shape[0] == 5
    assert coord.shape[1] == 2

    assert math.isclose(coord[0, 0], 0.1)
    assert math.isclose(coord[0, 1], 1.0)

    assert math.isclose(coord[4, 0], 0.5)
    assert math.isclose(coord[4, 1], 5.0)


def test_geometry_array_elements_invalid_size():
    toml = """
[general]
frequency = 1e9
coord_x = [0.1, 0.2, 0.3, 0.4, 0.5]
coord_y = [1.0, 2.0, 3.0, 4.0]

[[tasks]]
"""

    tasks = Tasks(tomllib.loads(toml), ".")
    with pytest.raises(TOMLError):
        tasks.coord


def test_geometry_duplicate_coord():
    toml = """
[general]
frequency = 1e9
coord_tsv = "tsv files/testdata/example_01.tsv"
coord_x = [0.1, 0.2, 0.3, 0.4, 0.5]
coord_y = [1.0, 2.0, 3.0, 4.0, 5.0]

[[tasks]]
"""

    tasks = Tasks(tomllib.loads(toml), ".")
    with pytest.raises(TOMLError):
        tasks.coord


def test_magnitudes_default_no_section():
    toml = """
[general]
frequency = 1e9
coord_x = [0.1, 0.2, 0.3, 0.4, 0.5]
coord_y = [1.0, 2.0, 3.0, 4.0, 5.0]

[[tasks]]
"""

    tasks = Tasks(tomllib.loads(toml), ".")
    mag = tasks.magnitudes_general
    assert mag.shape[0] == 5
    assert np.all(mag == np.ones(5))


def test_magnitudes_default_empty_section():
    toml = """
[general]
frequency = 1e9
coord_x = [0.1, 0.2, 0.3, 0.4, 0.5]
coord_y = [1.0, 2.0, 3.0, 4.0, 5.0]

[[tasks]]
"""

    tasks = Tasks(tomllib.loads(toml), ".")
    mag = tasks.magnitudes_general
    assert mag.shape[0] == 5
    assert np.all(mag == np.ones(5))


def test_magnitudes_array():
    toml = """
[general]
frequency = 1e9
coord_x = [0.1, 0.2, 0.3, 0.4, 0.5]
coord_y = [1.0, 2.0, 3.0, 4.0, 5.0]
mag = [1.1, 2.1, 3.1, 4.1, 5.1]

[[tasks]]
"""

    tasks = Tasks(tomllib.loads(toml), ".")
    mag = tasks.magnitudes_general
    assert mag.shape[0] == 5
    assert np.all(mag == np.array([1.1, 2.1, 3.1, 4.1, 5.1]))


def test_magnitudes_tsv():
    toml = """
[general]
frequency = 1e9
coord_tsv = "tsv files/testdata/example_01.tsv"
mag_tsv = "tsv files/testdata/example_01.tsv"

[[tasks]]
"""

    tasks = Tasks(tomllib.loads(toml), ".")
    mag = tasks.magnitudes_general
    assert mag.shape[0] == 32
    assert math.isclose(mag[0], 0.1)
    assert math.isclose(mag[1], 0.2)
    assert math.isclose(mag[31], 10.0)


def test_magnitudes_duplicate():
    toml = """
[general]
frequency = 1e9
coord_x = [0.1, 0.2, 0.3, 0.4, 0.5]
coord_y = [1.0, 2.0, 3.0, 4.0, 5.0]
mag_tsv = "tsv files/testdata/example_01.tsv"
mag = [1.1, 2.1, 3.1, 4.1, 5.1]

[[tasks]]
"""

    tasks = Tasks(tomllib.loads(toml), ".")
    with pytest.raises(TOMLError):
        tasks.magnitudes_general


def test_phase_default():
    toml = """
[general]
frequency = 1e9
coord_x = [0.1, 0.2, 0.3, 0.4, 0.5]
coord_y = [1.0, 2.0, 3.0, 4.0, 5.0]

[[tasks]]
"""

    tasks = Tasks(tomllib.loads(toml), ".")
    phases = tasks.phases_general
    assert phases.shape[0] == 5
    assert np.all(phases == np.zeros(5))


def test_phase_array():
    toml = """
[general]
frequency = 1e9
coord_x = [0.1, 0.2, 0.3, 0.4, 0.5]
coord_y = [1.0, 2.0, 3.0, 4.0, 5.0]
phases = [1.2, 1.3, 1.4, 1.5, 1.6]

[[tasks]]
"""

    tasks = Tasks(tomllib.loads(toml), ".")
    phases = tasks.phases_general
    assert phases.shape[0] == 5
    assert np.all(phases == np.array([1.2, 1.3, 1.4, 1.5, 1.6]))


def test_phases_tsv():
    toml = """
[general]
frequency = 1e9
coord_tsv = "tsv files/testdata/example_01.tsv"
phases_tsv = "tsv files/testdata/example_01.tsv"

[[tasks]]
"""

    tasks = Tasks(tomllib.loads(toml), ".")
    phases = tasks.phases_general
    assert phases.shape[0] == 32
    assert math.isclose(phases[0], 10)
    assert math.isclose(phases[1], 20)
    assert math.isclose(phases[31], 180.0)
