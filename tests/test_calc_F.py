from pytest import approx
import numpy as np
import pytest

from antarray.tools import (
    calc_F_theta_phi_norm,
    get_side_lobes,
    get_theta_phi_mesh,
    get_uv_mesh,
    calc_phases,
)
from .utils import get_array_rect_grid


@pytest.mark.parametrize(
    "theta_0,phi_0",
    [
        (0.0, 0.0),
        (30.0, 0.0),
        (-30.0, 0.0),
        (30.0, 90.0),
        (-30.0, 90.0),
        (30.0, 45.0),
        (-30.0, 45.0),
    ],
)
def test_array_2d_scan(theta_0, phi_0):
    freq = 1e9

    step_theta = 1.0
    theta_min = -45
    theta_max = 45

    step_phi = 1.0
    phi_min = 0
    phi_max = 180 - step_phi
    theta_mesh, phi_mesh = get_theta_phi_mesh(
        theta_min, theta_max, step_theta, phi_min, phi_max, step_phi
    )

    coord = get_array_rect_grid(freq)

    coord_x = coord[:, 0]
    coord_y = coord[:, 1]

    A0 = np.ones_like(coord_x)
    phases_rad = calc_phases(coord_x, coord_y, freq, theta_0, phi_0)

    F_norm = calc_F_theta_phi_norm(coord, freq, theta_mesh, phi_mesh, A0, phases_rad)
    max_val = np.nanmax(F_norm)
    max_index = np.argmax(F_norm.flat)

    assert max_val == approx(1.0, abs=1e-5)
    assert theta_mesh.flat[max_index] == approx(theta_0)
    assert phi_mesh.flat[max_index] == approx(phi_0)


def test_array_2d_theta0_0_phi0_0_side_lobe():
    theta_0 = 0.0
    phi_0 = 0.0

    freq = 1e9
    coord = get_array_rect_grid(freq)

    u_min = -1
    u_max = 1
    step_u = 0.02
    v_min = -1
    v_max = 1
    step_v = 0.02
    u_mesh, v_mesh = get_uv_mesh(u_min, u_max, step_u, v_min, v_max, step_v)

    # Расчет сетки theta-phi по сетке u-v
    uv2 = u_mesh**2 + v_mesh**2
    uv2[uv2 > 1] = np.nan
    theta_mesh = np.rad2deg(np.arcsin(np.sqrt(uv2)))
    phi_mesh = np.rad2deg(np.arctan2(v_mesh, u_mesh))

    # Расчет нормированной ДН
    coord_x = coord[:, 0]
    coord_y = coord[:, 1]

    A0 = np.ones_like(coord_x)
    phases_rad = calc_phases(coord_x, coord_y, freq, theta_0, phi_0)

    F_norm = calc_F_theta_phi_norm(coord, freq, theta_mesh, phi_mesh, A0, phases_rad)
    F_norm_dB = 10 * np.log10(F_norm)

    side_lobes = get_side_lobes(F_norm_dB)
    main_lobe = side_lobes[0]
    first_lobe = side_lobes[1]

    assert main_lobe[2] == approx(0.0, abs=1e-5)
    assert theta_mesh[main_lobe[0], main_lobe[1]] == approx(theta_0)

    assert first_lobe[2] == approx(-13.2, abs=0.05)
