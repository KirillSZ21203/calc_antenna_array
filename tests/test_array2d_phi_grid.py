import numpy as np
from antarray.ml.round32.array2d_data import PHI, THETA, read_fwm_map, analytical_map
from antarray.ml.round32.array2d_inference import display_map


def test_read_negative_phi_uses_direct_coordinates(tmp_path):
    path = tmp_path / "pattern.txt"
    path.write_text("Theta [deg.] Phi [deg.] Abs(Dir.)[dBi]\n---\n-1 -80 1\n0 -80 2\n1 -80 3\n-1 0 4\n0 0 5\n1 0 6\n")
    result = read_fwm_map(path, theta=np.array([-1., 0., 1.]), phi=np.array([-80., 0.]))
    np.testing.assert_allclose(result, [[-5, -4, -3], [-2, -1, 0]])


def test_analytical_and_display_keep_negative_phi_and_theta_order():
    xy = np.random.default_rng(10).uniform(-.04, .04, (32, 2))
    pattern = analytical_map(xy)
    phi, displayed = display_map(pattern)
    np.testing.assert_array_equal(phi, PHI)
    np.testing.assert_array_equal(displayed, pattern.T)
    assert (PHI[0], PHI[-1]) == (-90, 90)
    assert (THETA[0], THETA[-1]) == (-90, 90)
