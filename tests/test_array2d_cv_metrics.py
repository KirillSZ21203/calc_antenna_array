import numpy as np
import pytest

from antarray.ml.round32.array2d_data import PHI, THETA, read_port_map


def test_port_map_reads_all_angles_and_ignores_trailing_columns(tmp_path):
    path = tmp_path / "round32_D150_seed01_port01_2d.txt"
    with path.open("w", encoding="utf-8") as file:
        file.write("Theta [deg.] Phi [deg.] Abs(Grlz)[dBi] Ignored [deg.]\n---\n")
        for phi in range(360):
            for theta in range(91):
                file.write(f"{theta} {phi} {theta + phi / 1000} ignored\n")

    gain = read_port_map(path)
    assert gain.shape == (len(PHI), len(THETA))
    assert gain[PHI == 45, THETA == 20].item() == pytest.approx(20.045)
    assert gain[PHI == 45, THETA == -20].item() == pytest.approx(20.225)
    assert gain[PHI == -90, THETA == 20].item() == pytest.approx(20.270)
    assert gain[PHI == -90, THETA == -20].item() == pytest.approx(20.090)


def test_port_map_rejects_missing_angular_points(tmp_path):
    path = tmp_path / "incomplete.txt"
    path.write_text("Theta [deg.] Phi [deg.] Abs(Grlz)[dBi]\n---\n0 0 -12\n")
    with pytest.raises(ValueError, match="Нет узла"):
        read_port_map(path)
