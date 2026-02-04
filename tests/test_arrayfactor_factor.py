from pytest import approx

from antarray.arrayfactor import ArrayFactor, PhaseCalculator
from antarray.tools import get_lambda


def test_rect_single_phi_0_theta_0():
    """
    ^ Y
    |
    *    *
    |2    3
    |
    *----*---> X
     0    1
    """
    phi0 = 0.0
    theta0 = 0.0

    freq = 3e9
    l = get_lambda(freq)

    # Расстояние между элементами
    d = l / 2.0

    x = [0.0, d, 0.0, d]
    y = [0.0, 0.0, d, d]

    phi = 0.0
    theta = 0.0

    A = [1.0, 1.0, 1.0, 1.0]

    phase_calculator = PhaseCalculator(x, y, freq)
    phase = phase_calculator.getPhase(phi, theta)

    factor_calculator = ArrayFactor(x, y, freq, A)
    factor = factor_calculator.getFactor(phi, theta, phase)

    assert factor == approx(1.0)
