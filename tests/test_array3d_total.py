import numpy as np
import pytest
from antarray.arrayfactor import ArrayFactor, PhaseCalculator
from antarray.ml.round32.array2d_data import (
    FLOOR_DB, PHI, THETA, analytical_map, find_files, read_fwm_map, scalar_sum_pattern,
)



def test_geometry_and_analytical_power_are_order_independent():
    rng = np.random.default_rng(123)
    xy = rng.uniform(-.05, .05, (32, 2))
    order = rng.permutation(32)
    np.testing.assert_allclose(analytical_map(xy), analytical_map(xy[order]), atol=1e-9)
    power = ArrayFactor(xy[:, 0], xy[:, 1], 10e9, np.ones(32)).getFactor(30, 40, np.zeros(32)) * np.cos(np.deg2rad(40))
    expected = 10 * np.log10(max(power, 10 ** (FLOOR_DB / 10)))
    assert analytical_map(xy)[PHI == 30][0, THETA == 40].item() == pytest.approx(expected)


def test_global_normalization_on_source_grid(tmp_path):
    path = tmp_path / "pattern.txt"
    path.write_text("Theta [deg.] Phi [deg.] Abs(Dir.)[dBi]\n---\n-1 0 1\n0 0 3\n1 0 2\n-1 -80 -3\n0 -80 -1\n1 -80 -2\n")
    result = read_fwm_map(path, theta=np.array([-1., 0., 1.]), phi=np.array([-80., 0.]))
    np.testing.assert_allclose(result, [[-6, -4, -5], [-2, 0, -1]])


def test_missing_export_is_explicit(tmp_path):
    (tmp_path / "tsv").mkdir(); (tmp_path / "fwm").mkdir()
    with pytest.raises(FileNotFoundError, match="seed06"):
        find_files(tmp_path / "tsv", tmp_path / "fwm", ids=("seed06",))


def test_selects_export_by_scan_angles_in_shared_directory(tmp_path):
    tsv_dir = tmp_path / "tsv"
    fwm_dir = tmp_path / "fwm"
    tsv_dir.mkdir()
    fwm_dir.mkdir()
    stem = "round32_D150_seed12_2026-10-25_17.13.53"
    (tsv_dir / f"{stem}.tsv").touch()
    broadside = fwm_dir / f"{stem}.txt"
    steered = fwm_dir / f"{stem}_scan_theta45_phi-45.txt"
    broadside.touch()
    steered.touch()

    ids = ("seed12",)
    assert find_files(tsv_dir, fwm_dir, ids)["seed12"][".txt"] == broadside
    assert find_files(tsv_dir, fwm_dir, ids, theta_0=45, phi_0=-45)["seed12"][".txt"] == steered
    with pytest.raises(FileNotFoundError, match="scan_theta45_phi45"):
        find_files(tsv_dir, fwm_dir, ids, theta_0=45, phi_0=45)

    legacy_dir = fwm_dir / "scan_theta45_phi45"
    legacy_dir.mkdir()
    legacy = legacy_dir / f"{stem}.txt"
    legacy.touch()
    assert find_files(tsv_dir, fwm_dir, ids, theta_0=45, phi_0=45)["seed12"][".txt"] == legacy


def test_seed_scan_folder_keeps_broadside_exports_distinct(tmp_path):
    seed = "seed12"
    stem = "round32_D150_seed12_2026-10-25_17.13.53"
    directory = tmp_path / "seed12_scans"
    directory.mkdir()
    (tmp_path / f"{stem}.tsv").touch()
    (tmp_path / f"{stem}.txt").touch()
    for phi in (0, 45, 90):
        tagged = directory / f"{stem}_scan_theta0_phi{phi}.txt"
        tagged.touch()
        assert find_files(tmp_path, tmp_path, (seed,), phi_0=phi)[seed][".txt"] == tagged
    with pytest.raises(FileNotFoundError, match="scan_theta45_phi90"):
        find_files(tmp_path, tmp_path, (seed,), theta_0=45, phi_0=90)
    (tmp_path / tagged.name).touch()
    with pytest.raises(ValueError, match="seed12"):
        find_files(tmp_path, tmp_path, (seed,), phi_0=90)


@pytest.mark.parametrize("theta_0,phi_0", [(0, 0), (45, 45), (90, 90)])
def test_steered_map_matches_phase_calculator(theta_0, phi_0):
    xy = np.random.default_rng(14).uniform(-.05, .05, (32, 2))
    x, y = xy.T
    phases = PhaseCalculator(x, y, 10e9).getPhase(phi_0, theta_0)
    af = ArrayFactor(x, y, 10e9, np.ones(32))
    theta, phi = np.array([0., 30., 45., 90.]), np.array([0., 45., 90.])
    power = np.array([[af.getFactor(p, t, phases) * np.cos(np.deg2rad(t)) for t in theta] for p in phi])
    expected = 10 * np.log10(np.maximum(power, 10 ** (FLOOR_DB / 10)))
    actual = analytical_map(xy, theta, phi, theta_0=theta_0, phi_0=phi_0)
    np.testing.assert_allclose(actual, expected - expected.max(), atol=1e-10)


def test_scalar_sum_uses_relative_port_levels_and_analytic_steering():
    xy = np.random.default_rng(42).normal(0, .03, (32, 2))
    gain = np.broadcast_to(np.linspace(-12, 0, 32)[:, None, None], (32, len(PHI), len(THETA)))
    prediction = scalar_sum_pattern(gain, xy, 10e9, (45, 90))
    assert prediction[PHI == 90, THETA == 45].item() == pytest.approx(0)
    assert prediction[PHI == 90, THETA == -45].item() < -3
    np.testing.assert_allclose(scalar_sum_pattern(gain + 100, xy, 10e9, (45, 90)), prediction)
    with pytest.raises(ValueError):
        scalar_sum_pattern(gain, xy, 10e9, (90, 0))
