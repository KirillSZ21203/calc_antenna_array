import numpy as np
import numpy.typing as npt
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from antarray.arrayfactor import ArrayFactor, PhaseCalculator


def get_lambda(freq: float) -> float:
    c = 299792458.0
    return c / freq


def calc_phases(
    coord_x: npt.NDArray,
    coord_y: npt.NDArray,
    freq: float,
    theta_0_deg: float,
    phi_0_deg: float,
) -> npt.NDArray:
    """Возвращает фазы в излучателях (в радианах) при фазирвоании в направлении theta_0_deg, phi_0_deg (в градусах)"""
    phase_calculator = PhaseCalculator(coord_x, coord_y, freq)
    phases_rad = phase_calculator.getPhase(phi_0_deg, theta_0_deg)
    return phases_rad


def get_theta_phi_mesh(
    theta_min: float,
    theta_max: float,
    step_theta: float,
    phi_min: float,
    phi_max: float,
    step_phi: float,
) -> tuple[npt.NDArray, npt.NDArray]:
    theta = np.arange(theta_min, theta_max + step_theta, step_theta)
    phi = np.arange(phi_min, phi_max + step_phi, step_phi)
    theta_mesh, phi_mesh = np.meshgrid(theta, phi)
    return (theta_mesh, phi_mesh)


def get_uv_mesh(
    u_min: float, u_max: float, step_u: float, v_min: float, v_max: float, step_v: float
) -> tuple[npt.NDArray, npt.NDArray]:
    u = np.arange(u_min, u_max + step_u, step_u)
    v = np.arange(v_min, v_max + step_v, step_v)
    u_mesh, v_mesh = np.meshgrid(u, v)
    return (u_mesh, v_mesh)


def calc_F_theta_phi_norm(
    coord: npt.NDArray,
    freq: float,
    theta_mesh: npt.NDArray,
    phi_mesh: npt.NDArray,
    A0: npt.NDArray,
    phases_rad: npt.NDArray,
):
    F = np.zeros_like(theta_mesh)

    coord_x = coord[:, 0]
    coord_y = coord[:, 1]

    phased_array = ArrayFactor(coord_x, coord_y, freq, A0)
    theta_count = theta_mesh.shape[0]
    phi_count = theta_mesh.shape[1]

    for n_theta in range(theta_count):
        for n_phi in range(phi_count):
            current_theta = theta_mesh[n_theta, n_phi]
            current_phi = phi_mesh[n_theta, n_phi]
            if np.isnan(current_theta) or np.isnan(current_phi):
                F[n_theta, n_phi] = np.nan
                continue
            current_F = phased_array.getFactor(current_phi, current_theta, phases_rad)
            F[n_theta, n_phi] = current_F

    F *= np.cos(np.deg2rad(theta_mesh))
    return F / np.nanmax(F)


def get_side_lobes(F: npt.NDArray) -> list[tuple[int, int, float]]:
    result: list[tuple[int, int, float]] = []
    for row in range(1, F.shape[0] - 1):
        for col in range(1, F.shape[1] - 1):
            mask = F[row - 1 : row + 2, col - 1 : col + 2]
            if not np.isnan(mask).any() and mask[1, 1] == np.max(mask):
                result.append((row, col, mask[1, 1]))

    result.sort(key=lambda x: x[2], reverse=True)
    return result


def plot_surf_theta_phi(theta_mesh, phi_mesh, F, axes):
    axes.plot_surface(
        theta_mesh, phi_mesh, F, cmap="jet", linewidth=0.5, edgecolors="k"
    )
    axes.set_xlabel("Theta")
    axes.set_ylabel("Phi")
    axes.view_init(90, -90)


def plot_surf_uv(u_mesh, v_mesh, F, axes):
    axes.plot_surface(
        u_mesh,
        v_mesh,
        F,
        cmap="jet",
        linewidth=0.5,
        edgecolors="k",
        rcount=100,
        ccount=100,
    )
    axes.set_xlabel("u")
    axes.set_ylabel("v")
    axes.view_init(90, -90)


def plot_dir_1d(angles, F, y_min=None, y_max=None):
    """Нарисовать одномерную ДН в зависимости от theta."""
    fig = plt.figure()
    axes = fig.add_subplot()
    axes.plot(angles, F)

    y_bottom, y_top = axes.get_ylim()
    if y_max is not None:
        y_top = y_max

    y_bottom = y_min if y_min is not None else y_top - 50
    axes.set_ylim(y_bottom, y_top)
    axes.set_xlabel("$\\theta, град.$")
    axes.set_ylabel("|G|, дБ")
    axes.grid()


def plot_array(array: npt.NDArray, element_sx, element_sy):
    """Нарисовать координаты излучателей."""
    fig = plt.figure()
    axes = fig.add_subplot()

    x_all = array[:, 0]
    y_all = array[:, 1]

    # Нарисовать границы элементов
    for x, y in zip(x_all, y_all):
        patch = patches.Rectangle(
            (x - element_sx / 2, y - element_sy / 2),
            element_sx,
            element_sy,
            edgecolor="black",
            linewidth=0.5,
            linestyle="-",
            fill=False,
        )
        axes.add_patch(patch)

    axes.scatter(x_all, y_all, s=2, c="k")
    axes.set_aspect("equal")
    axes.set_xlabel("X")
    axes.set_ylabel("Y")
    axes.grid()

    return axes


def get_directivity_uv(
    F_norm: npt.NDArray, u_mesh: npt.NDArray, v_mesh: npt.NDArray, du: float, dv: float
) -> float:
    cos2_theta = 1 - u_mesh**2 - v_mesh**2
    cos2_theta[cos2_theta <= 0] = np.nan
    tmp = F_norm / np.sqrt(cos2_theta)
    return 4 * np.pi / (np.nansum(tmp) * du * dv)


def get_directivity_theta_phi(
    F_norm: npt.NDArray,
    theta_mesh_deg: npt.NDArray,
    step_theta_deg: float,
    step_phi_deg: float,
) -> float:
    theta_mesh_rad = np.deg2rad(theta_mesh_deg)
    sin_theta = np.sin(theta_mesh_rad)
    tmp = np.sum(F_norm * sin_theta) * (
        np.deg2rad(step_theta_deg) * np.deg2rad(step_phi_deg)
    )
    return 4 * np.pi / tmp
