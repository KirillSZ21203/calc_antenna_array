# -*- coding: utf-8 -*-

from pytest import approx

from antarray.arrayfactor import PhaseCalculator
from antarray.tools import get_lambda


def test_Single_01():
    x = [0.0]
    y = [0.0]

    phi = 0.0
    theta = 0.0

    freq = 3e9

    phase_calculator = PhaseCalculator(x, y, freq)
    phase = phase_calculator.getPhase(phi, theta)

    assert phase[0] == approx(0.0)


def test_Single_02():
    x = [0.0]
    y = [0.0]

    phi = 0.0
    theta = 60.0

    freq = 3e9

    phase_calculator = PhaseCalculator(x, y, freq)
    phase = phase_calculator.getPhase(phi, theta)

    assert phase[0] == approx(0.0)


def test_Single_03():
    x = [0.0]
    y = [0.0]

    phi = 45.0
    theta = 60.0

    freq = 3e9

    phase_calculator = PhaseCalculator(x, y, freq)
    phase = phase_calculator.getPhase(phi, theta)

    assert phase[0] == approx(0.0)


def test_Single_04():
    x = [0.0]
    y = [0.0]

    phi = 90.0
    theta = 60.0

    freq = 3e9

    phase_calculator = PhaseCalculator(x, y, freq)
    phase = phase_calculator.getPhase(phi, theta)

    assert phase[0] == approx(0.0)


def test_row_01():
    phi = 0.0
    theta = 0.0

    freq = 3e9
    l = get_lambda(freq)

    # Расстояние между элементами
    d = l / 2.0

    x = [0.0, d]
    y = [0.0, 0.0]

    phase_calculator = PhaseCalculator(x, y, freq)
    phase = phase_calculator.getPhase(phi, theta)

    assert phase[0] == approx(0.0)
    assert phase[1] == approx(0.0)


def test_row_02():
    phi = 0.0
    theta = 45.0

    freq = 3e9
    l = get_lambda(freq)

    # Расстояние между элементами
    d = l / 2.0

    x = [-10.0, -10.0 + d]
    y = [0.0, 0.0]

    phase_calculator = PhaseCalculator(x, y, freq)
    phase = phase_calculator.getPhase(phi, theta)

    assert phase[0] != approx(0.0, abs=1e-4)
    assert phase[1] != approx(0.0, abs=1e-4)
    assert (phase[1] - phase[0]) == approx(-2.2214, abs=1e-4)


def test_row_03():
    phi = 90.0
    theta = 60.0

    freq = 3e9
    l = get_lambda(freq)

    # Расстояние между элементами
    d = l / 2.0

    x = [0.0, d]
    y = [0.0, 0.0]

    phase_calculator = PhaseCalculator(x, y, freq)
    phase = phase_calculator.getPhase(phi, theta)

    assert phase[0] == approx(0.0)
    assert phase[1] == approx(0.0)


def test_row_04():
    phi = 90.0
    theta = 60.0

    freq = 3e9
    l = get_lambda(freq)

    # Расстояние между элементами
    d = l / 2.0

    x = [0.0, d]
    y = [0.0, 0.0]

    phase_calculator = PhaseCalculator(x, y, freq)
    phase = phase_calculator.getPhase(phi, theta)

    assert phase[0] == approx(0.0)
    assert phase[1] == approx(0.0)


def test_row_05():
    phi = 0.0
    theta = 45.0

    freq = 3e9
    l = get_lambda(freq)

    # Расстояние между элементами
    d = l / 2.0

    x = [0.0, d]
    y = [0.0, 0.0]

    phase_calculator = PhaseCalculator(x, y, freq)
    phase = phase_calculator.getPhase(phi, theta)

    assert phase[0] == approx(0.0)
    assert phase[1] == approx(-2.2214, abs=1e-4)


def test_row_06():
    phi = 0.0
    theta = 45.0

    freq = 3e9
    l = get_lambda(freq)

    # Расстояние между элементами
    d = l / 2.0

    x = [0.0, -d]
    y = [0.0, 0.0]

    phase_calculator = PhaseCalculator(x, y, freq)
    phase = phase_calculator.getPhase(phi, theta)

    assert phase[0] == approx(0.0)
    assert phase[1] == approx(2.2214, abs=1e-4)


def test_row_07():
    phi = 0.0
    theta = 45.0

    freq = 3e9
    l = get_lambda(freq)

    # Расстояние между элементами
    d = l / 2.0

    x = [0.0, d, 2 * d]
    y = [0.0, 0.0, 0.0]

    phase_calculator = PhaseCalculator(x, y, freq)
    phase = phase_calculator.getPhase(phi, theta)

    assert phase[0] == approx(0.0)
    assert phase[1] == approx(-2.2214, abs=1e-4)
    assert phase[2] == approx(-4.4429, abs=1e-4)


def test_row_08():
    phi = 45.0
    theta = 45.0

    freq = 3e9
    l = get_lambda(freq)

    # Расстояние между элементами
    d = l / 2.0

    x = [0.0, d]
    y = [0.0, 0.0]

    phase_calculator = PhaseCalculator(x, y, freq)
    phase = phase_calculator.getPhase(phi, theta)

    assert phase[0] == approx(0.0)
    assert phase[1] == approx(-1.5707, abs=1e-4)


def test_row_09():
    phi = 0.0
    theta = 45.0

    freq = 3e9
    l = get_lambda(freq)

    # Расстояние между элементами
    d = l / 2.0

    x = [-d / 2, d / 2]
    y = [0.0, 0.0]

    phase_calculator = PhaseCalculator(x, y, freq)
    phase = phase_calculator.getPhase(phi, theta)

    assert (phase[1] - phase[0]) == approx(-2.2214, abs=1e-4)


def test_row_10():
    phi = 0.0
    theta = 45.0

    freq = 3e9
    l = get_lambda(freq)

    # Расстояние между элементами
    d = l / 2.0

    x = [10.0, 10.0 + d]
    y = [0.0, 0.0]

    phase_calculator = PhaseCalculator(x, y, freq)
    phase = phase_calculator.getPhase(phi, theta)

    assert (phase[1] - phase[0]) == approx(-2.2214, abs=1e-4)


def test_row_11():
    phi = 0.0
    theta = -45.0

    freq = 3e9
    l = get_lambda(freq)

    # Расстояние между элементами
    d = l / 2.0

    x = [0, d]
    y = [0.0, 0.0]

    phase_calculator = PhaseCalculator(x, y, freq)
    phase = phase_calculator.getPhase(phi, theta)

    assert phase[0] == approx(0.0, abs=1e-4)
    assert phase[1] == approx(2.2214, abs=1e-4)


def test_col_01():
    phi = 0.0
    theta = 0.0

    freq = 3e9
    l = get_lambda(freq)

    # Расстояние между элементами
    d = l / 2.0

    x = [0.0, 0.0]
    y = [0.0, d]

    phase_calculator = PhaseCalculator(x, y, freq)
    phase = phase_calculator.getPhase(phi, theta)

    assert phase[0] == approx(0.0, abs=1e-4)
    assert phase[1] == approx(0.0, abs=1e-4)


def test_col_02():
    phi = 90.0
    theta = 45.0

    freq = 3e9
    l = get_lambda(freq)

    # Расстояние между элементами
    d = l / 2.0

    x = [0.0, 0.0]
    y = [-10.0, -10.0 + d]

    phase_calculator = PhaseCalculator(x, y, freq)
    phase = phase_calculator.getPhase(phi, theta)

    assert (phase[1] - phase[0]) == approx(-2.2214, abs=1e-4)


def test_col_03():
    phi = 90.0
    theta = 0.0

    freq = 3e9
    l = get_lambda(freq)

    # Расстояние между элементами
    d = l / 2.0

    x = [0.0, 0.0]
    y = [0.0, d]

    phase_calculator = PhaseCalculator(x, y, freq)
    phase = phase_calculator.getPhase(phi, theta)

    assert phase[0] == approx(0.0, abs=1e-4)
    assert phase[1] == approx(0.0, abs=1e-4)


def test_col_04():
    phi = 0.0
    theta = 60.0

    freq = 3e9
    l = get_lambda(freq)

    # Расстояние между элементами
    d = l / 2.0

    x = [0.0, 0.0]
    y = [0.0, d]

    phase_calculator = PhaseCalculator(x, y, freq)
    phase = phase_calculator.getPhase(phi, theta)

    assert phase[0] == approx(0.0, abs=1e-4)
    assert phase[1] == approx(0.0, abs=1e-4)


def test_col_05():
    phi = 90.0
    theta = 45.0

    freq = 3e9
    l = get_lambda(freq)

    # Расстояние между элементами
    d = l / 2.0

    x = [0.0, 0.0]
    y = [0.0, d]

    phase_calculator = PhaseCalculator(x, y, freq)
    phase = phase_calculator.getPhase(phi, theta)

    assert phase[0] == approx(0.0, abs=1e-4)
    assert phase[1] == approx(-2.2214, abs=1e-4)


def test_col_06():
    phi = 90.0
    theta = 45.0

    freq = 3e9
    l = get_lambda(freq)

    # Расстояние между элементами
    d = l / 2.0

    x = [0.0, 0.0]
    y = [0.0, -d]

    phase_calculator = PhaseCalculator(x, y, freq)
    phase = phase_calculator.getPhase(phi, theta)

    assert phase[0] == approx(0.0, abs=1e-4)
    assert phase[1] == approx(2.2214, abs=1e-4)


def test_col_07():
    phi = 90.0
    theta = 45.0

    freq = 3e9
    l = get_lambda(freq)

    # Расстояние между элементами
    d = l / 2.0

    x = [0.0, 0.0, 0.0]
    y = [0.0, d, 2 * d]

    phase_calculator = PhaseCalculator(x, y, freq)
    phase = phase_calculator.getPhase(phi, theta)

    assert phase[0] == approx(0.0, abs=1e-4)
    assert phase[1] == approx(-2.2214, abs=1e-4)
    assert phase[2] == approx(-4.4429, abs=1e-4)


def test_col_08():
    phi = 45.0
    theta = 45.0

    freq = 3e9
    l = get_lambda(freq)

    # Расстояние между элементами
    d = l / 2.0

    x = [0.0, 0.0]
    y = [0.0, d]

    phase_calculator = PhaseCalculator(x, y, freq)
    phase = phase_calculator.getPhase(phi, theta)

    assert phase[0] == approx(0.0, abs=1e-4)
    assert phase[1] == approx(-1.5707, abs=1e-4)


def test_col_09():
    phi = 90.0
    theta = 45.0

    freq = 3e9
    l = get_lambda(freq)

    # Расстояние между элементами
    d = l / 2.0

    x = [0.0, 0.0]
    y = [-d / 2, d / 2]

    phase_calculator = PhaseCalculator(x, y, freq)
    phase = phase_calculator.getPhase(phi, theta)

    assert (phase[1] - phase[0]) == approx(-2.2214, abs=1e-4)


def test_col_10():
    phi = 90.0
    theta = 45.0

    freq = 3e9
    l = get_lambda(freq)

    # Расстояние между элементами
    d = l / 2.0

    x = [0.0, 0.0]
    y = [10.0, 10.0 + d]

    phase_calculator = PhaseCalculator(x, y, freq)
    phase = phase_calculator.getPhase(phi, theta)

    assert (phase[1] - phase[0]) == approx(-2.2214, abs=1e-4)


def test_col_11():
    phi = 90.0
    theta = -45.0

    freq = 3e9
    l = get_lambda(freq)

    # Расстояние между элементами
    d = l / 2.0

    x = [0.0, 0.0]
    y = [0.0, d]

    phase_calculator = PhaseCalculator(x, y, freq)
    phase = phase_calculator.getPhase(phi, theta)

    assert phase[0] == approx(0.0, abs=1e-4)
    assert phase[1] == approx(2.2214, abs=1e-4)


def test_rect_01():
    """
    ^ Y
    |
    *    *
    |2    3
    |
    *----*---> X
     0    1
    """
    phi = 0.0
    theta = 0.0

    freq = 3e9
    l = get_lambda(freq)

    # Расстояние между элементами
    d = l / 2.0

    x = [0.0, d, 0.0, d]
    y = [0.0, 0.0, d, d]

    phase_calculator = PhaseCalculator(x, y, freq)
    phase = phase_calculator.getPhase(phi, theta)

    assert phase[0] == approx(0.0, abs=1e-4)
    assert phase[1] == approx(0.0, abs=1e-4)
    assert phase[2] == approx(0.0, abs=1e-4)
    assert phase[3] == approx(0.0, abs=1e-4)


def test_rect_02():
    """
    ^ Y
    |
    *    *
    |2    3
    |
    *----*---> X
     0    1
    """
    phi = 0.0
    theta = 0.0

    freq = 3e9
    l = get_lambda(freq)

    # Расстояние между элементами
    d = l / 2.0

    x = [10.0, 10 + d, 10.0, 10 + d]
    y = [20.0, 20.0, 20 + d, 20 + d]

    phase_calculator = PhaseCalculator(x, y, freq)
    phase = phase_calculator.getPhase(phi, theta)

    assert phase[0] == approx(phase[1], abs=1e-4)
    assert phase[0] == approx(phase[2], abs=1e-4)
    assert phase[0] == approx(phase[3], abs=1e-4)


def test_rect_03():
    """
    ^ Y
    |
    *    *
    |2    3
    |
    *----*---> X
     0    1
    """
    phi = 0.0
    theta = 30.0

    freq = 3e9
    l = get_lambda(freq)

    # Расстояние между элементами
    d = l / 2.0

    x = [0.0, d, 0.0, d]
    y = [0.0, 0.0, d, d]

    phase_calculator = PhaseCalculator(x, y, freq)
    phase = phase_calculator.getPhase(phi, theta)

    assert phase[0] == approx(0.0, abs=1e-4)
    assert phase[1] == approx(-1.5708, abs=1e-4)
    assert phase[2] == approx(0.0, abs=1e-4)
    assert phase[3] == approx(-1.5708, abs=1e-4)


def test_rect_04():
    """
    ^ Y
    |
    *    *
    |2    3
    |
    *----*---> X
     0    1
    """
    phi = 90.0
    theta = 30.0

    freq = 3e9
    l = get_lambda(freq)

    # Расстояние между элементами
    d = l / 2.0

    x = [0.0, d, 0.0, d]
    y = [0.0, 0.0, d, d]

    phase_calculator = PhaseCalculator(x, y, freq)
    phase = phase_calculator.getPhase(phi, theta)

    assert phase[0] == approx(0.0, abs=1e-4)
    assert phase[1] == approx(0.0, abs=1e-4)
    assert phase[2] == approx(-1.5708, abs=1e-4)
    assert phase[3] == approx(-1.5708, abs=1e-4)


def test_rect_05():
    """
    ^ Y
    |
    *    *
    |2    3
    |
    *----*---> X
     0    1
    """
    phi = 0.0
    theta = -30.0

    freq = 3e9
    l = get_lambda(freq)

    # Расстояние между элементами
    d = l / 2.0

    x = [0.0, d, 0.0, d]
    y = [0.0, 0.0, d, d]

    phase_calculator = PhaseCalculator(x, y, freq)
    phase = phase_calculator.getPhase(phi, theta)

    assert phase[0] == approx(0.0, abs=1e-4)
    assert phase[1] == approx(1.5708, abs=1e-4)
    assert phase[2] == approx(0.0, abs=1e-4)
    assert phase[3] == approx(1.5708, abs=1e-4)


def test_rect_06():
    """
    ^ Y
    |
    *    *
    |2    3
    |
    *----*---> X
     0    1
    """
    phi = 90.0
    theta = -30.0

    freq = 3e9
    l = get_lambda(freq)

    # Расстояние между элементами
    d = l / 2.0

    x = [0.0, d, 0.0, d]
    y = [0.0, 0.0, d, d]

    phase_calculator = PhaseCalculator(x, y, freq)
    phase = phase_calculator.getPhase(phi, theta)

    assert phase[0] == approx(0.0, abs=1e-4)
    assert phase[1] == approx(0.0, abs=1e-4)
    assert phase[2] == approx(1.5708, abs=1e-4)
    assert phase[3] == approx(1.5708, abs=1e-4)


def test_rect_07():
    """
    ^ Y
    |
    *    *
    |2    3
    |
    *----*---> X
     0    1
    """
    phi = -90.0
    theta = 30.0

    freq = 3e9
    l = get_lambda(freq)

    # Расстояние между элементами
    d = l / 2.0

    x = [0.0, d, 0.0, d]
    y = [0.0, 0.0, d, d]

    phase_calculator = PhaseCalculator(x, y, freq)
    phase = phase_calculator.getPhase(phi, theta)

    assert phase[0] == approx(0.0, abs=1e-4)
    assert phase[1] == approx(0.0, abs=1e-4)
    assert phase[2] == approx(1.5708, abs=1e-4)
    assert phase[3] == approx(1.5708, abs=1e-4)


def test_rect_08():
    """
    ^ Y
    |
    *    *
    |2    3
    |
    *----*---> X
     0    1
    """
    phi = 180.0
    theta = 30.0

    freq = 3e9
    l = get_lambda(freq)

    # Расстояние между элементами
    d = l / 2.0

    x = [0.0, d, 0.0, d]
    y = [0.0, 0.0, d, d]

    phase_calculator = PhaseCalculator(x, y, freq)
    phase = phase_calculator.getPhase(phi, theta)

    assert phase[0] == approx(0.0, abs=1e-4)
    assert phase[1] == approx(1.5708, abs=1e-4)
    assert phase[2] == approx(0.0, abs=1e-4)
    assert phase[3] == approx(1.5708, abs=1e-4)
