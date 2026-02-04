import numpy as np
from numpy.typing import NDArray
import matplotlib.pyplot as plt

from .apertures import ApertureBase
from .tsv import writeToTSV
from .tools import (
    calc_F_theta_phi_norm,
    get_theta_phi_mesh,
    get_uv_mesh,
    plot_array,
    plot_surf_uv,
    get_side_lobes,
    get_directivity_uv,
    plot_surf_theta_phi,
    plot_dir_1d,
)
from .data import CalcResults


def main_plot_array(coord: NDArray, aperture: ApertureBase, element_sx, element_sy):
    axes = plot_array(coord, element_sx, element_sy)
    aperture.plot(axes)


def main_write_coord_to_file(filename: str | None, coord: NDArray, freq: float, mag: NDArray, phase_deg: NDArray) -> None:
    """Сохранение координат излучателей в файл tsv."""
    if not filename:
        return

    writeToTSV(
        filename,
        coord[:, 0],
        coord[:, 1],
        np.zeros(coord.shape[0]),
        mag,
        phase_deg,
        freq,
    )


def write_directivity_1d_to_file(
    filename: str | None,
    theta: NDArray,
    phi: NDArray,
    F_norm_dB: NDArray,
) -> None:
    if not filename:
        return

    header = f'{"theta":<12}{"phi":<14}{"Fnorm[дБ]":<16}'
    data = np.stack((theta, phi, F_norm_dB)).T
    np.savetxt(
        filename,
        data,
        fmt=["%-14.5f", "%-14.5f", "%-16.8f"],
        header=header,
        delimiter="",
    )


def write_directivity_2d_theta_phi_to_file(
    filename: str | None,
    theta_mesh: NDArray,
    phi_mesh: NDArray,
    F_norm_dB: NDArray,
) -> None:
    if not filename:
        return

    header = f'{"theta":<12}{"phi":<14}{"Fnorm[дБ]":<16}'
    data = np.stack((theta_mesh.flat, phi_mesh.flat, F_norm_dB.flat)).T
    np.savetxt(
        filename,
        data,
        fmt=["%-14.5f", "%-14.5f", "%-16.8f"],
        header=header,
        delimiter="",
    )


def plot_directivity_uv_3d(F: NDArray, u_mesh: NDArray, v_mesh: NDArray):
    """Отображение трехмерной ДН в системе координат u-v."""
    fig = plt.figure()
    axes_uv = fig.add_subplot(1, 1, 1, projection="3d")
    plot_surf_uv(u_mesh, v_mesh, F, axes_uv)


def calc_uv_2d(
    results: CalcResults,
    coord: NDArray,
    freq: float,
    A0: NDArray,
    phases_rad: NDArray,
    step_u: float,
    step_v: float,
):
    """Вычисления в системе координат u-v."""
    # Параметры сетки u-v
    u_min = -1
    u_max = 1
    v_min = -1
    v_max = 1
    u_mesh, v_mesh = get_uv_mesh(u_min, u_max, step_u, v_min, v_max, step_v)

    # Расчет сетки theta-phi по сетке u-v
    uv2 = u_mesh**2 + v_mesh**2
    uv2[uv2 > 1] = np.nan
    theta_mesh = np.rad2deg(np.arcsin(np.sqrt(uv2)))
    phi_mesh = np.rad2deg(np.arctan2(v_mesh, u_mesh))

    # Расчет нормированной ДН
    F_norm = calc_F_theta_phi_norm(coord, freq, theta_mesh, phi_mesh, A0, phases_rad)
    F_norm_dB = 10 * np.log10(F_norm)

    directivity = get_directivity_uv(F_norm, u_mesh, v_mesh, step_u, step_v)
    directivity_dB = 10 * np.log10(directivity)

    results.F_2d_dB_norm_uv = F_norm_dB
    results.u_mesh = u_mesh
    results.v_mesh = v_mesh
    results.directivity_dB = directivity_dB


def calc_side_lobes(results: CalcResults, F_dB: NDArray):
    side_lobes = get_side_lobes(F_dB)
    main_lobe = side_lobes[0][2]
    first_lobe = side_lobes[1][2]
    side_lobe_level_dB = first_lobe - main_lobe

    results.side_lobes = side_lobes
    results.side_lobe_level_dB = side_lobe_level_dB


def calc_theta_phi_2d(
    results: CalcResults,
    coord: NDArray,
    freq: float,
    A0: NDArray,
    phases_rad: NDArray,
    theta_min: float,
    theta_max: float,
    phi_min: float,
    phi_max: float,
    step_theta: float,
    step_phi: float,
):
    """Вычисления в системе координат theta-phi."""
    theta_mesh, phi_mesh = get_theta_phi_mesh(
        theta_min, theta_max, step_theta, phi_min, phi_max, step_phi
    )

    F_norm = calc_F_theta_phi_norm(coord, freq, theta_mesh, phi_mesh, A0, phases_rad)
    F_norm_dB = 10 * np.log10(F_norm)

    results.F_2d_dB_norm_theta_phi = F_norm_dB
    results.theta_mesh = theta_mesh
    results.phi_mesh = phi_mesh


def calc_theta_phi_1d(
    results: CalcResults,
    coord: NDArray,
    freq: float,
    A0: NDArray,
    phases_rad: NDArray,
    phi_0: float,
    step_theta: float,
):
    """Расчет одномерной ДН в системе координат theta-phi."""
    theta_min = -90
    theta_max = 90
    theta = np.vstack((np.arange(theta_min, theta_max + step_theta, step_theta),)).T
    phi = np.full_like(theta, phi_0)

    F = calc_F_theta_phi_norm(coord, freq, theta, phi, A0, phases_rad)
    F_norm_dB = 10 * np.log10(F)

    theta_1d = theta[:, 0]
    phi_1d = phi[:, 0]
    F_norm_dB_1d = F_norm_dB[:, 0]

    results.F_1d_dB_norm_theta_phi = F_norm_dB_1d
    results.theta_1d = theta_1d
    results.phi_1d = phi_1d


def main_uv_2d(
    results: CalcResults,
    coord: NDArray,
    freq: float,
    step_u: float,
    step_v: float,
    A0: NDArray,
    phases_deg: NDArray,
):
    phases_rad = np.deg2rad(phases_deg)

    calc_uv_2d(results, coord, freq, A0, phases_rad, step_u, step_v)

    assert results.F_2d_dB_norm_uv is not None
    calc_side_lobes(results, results.F_2d_dB_norm_uv)

    print(f"КНД: {results.directivity_dB: .5f} дБ")
    print(f"УБЛ: {results.side_lobe_level_dB:.5f} дБ")

    assert results.u_mesh is not None
    assert results.v_mesh is not None
    F_dB_plot = results.F_2d_dB_norm_uv.copy()
    F_dB_plot[F_dB_plot < -50] = -50

    plot_directivity_uv_3d(F_dB_plot, results.u_mesh, results.v_mesh)


def main_theta_phi_2d(
    results: CalcResults,
    coord: NDArray,
    freq: float,
    theta_min: float,
    theta_max: float,
    phi_min: float,
    phi_max: float,
    step_theta_2d: float,
    step_phi_2d: float,
    A0: NDArray,
    phases_deg: NDArray,
    fname_out: str | None,
):
    phases_rad = np.deg2rad(phases_deg)

    calc_theta_phi_2d(
        results,
        coord,
        freq,
        A0,
        phases_rad,
        theta_min,
        theta_max,
        phi_min,
        phi_max,
        step_theta_2d,
        step_phi_2d,
    )
    assert results.F_2d_dB_norm_theta_phi is not None
    assert results.theta_mesh is not None
    assert results.phi_mesh is not None

    write_directivity_2d_theta_phi_to_file(
        fname_out,
        results.theta_mesh,
        results.phi_mesh,
        results.F_2d_dB_norm_theta_phi,
    )

    F_dB_plot = results.F_2d_dB_norm_theta_phi.copy()
    F_dB_plot[F_dB_plot < -50] = -50

    fig = plt.figure()
    axes_theta_phi = fig.add_subplot(1, 1, 1, projection="3d")
    plot_surf_theta_phi(results.theta_mesh, results.phi_mesh, F_dB_plot, axes_theta_phi)


def main_theta_phi_1d(
    results: CalcResults,
    coord: NDArray,
    freq: float,
    phi_0: float,
    step_theta_1d: float,
    A0: NDArray,
    phases_deg: NDArray,
    fname_out: str | None,
):
    phases_rad = np.deg2rad(phases_deg)
    calc_theta_phi_1d(results, coord, freq, A0, phases_rad, phi_0, step_theta_1d)

    assert results.F_1d_dB_norm_theta_phi is not None
    assert results.theta_1d is not None
    assert results.phi_1d is not None

    write_directivity_1d_to_file(
        fname_out,
        results.theta_1d,
        results.phi_1d,
        results.F_1d_dB_norm_theta_phi,
    )
    plot_dir_1d(results.theta_1d, results.F_1d_dB_norm_theta_phi, y_min=-50, y_max=0)
