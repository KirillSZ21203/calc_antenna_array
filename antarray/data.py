from dataclasses import dataclass

from numpy.typing import NDArray


@dataclass
class CalcResults:
    show_graph = False

    F_2d_dB_norm_uv: NDArray | None = None
    u_mesh: NDArray | None = None
    v_mesh: NDArray | None = None

    F_2d_dB_norm_theta_phi: NDArray | None = None
    theta_mesh: NDArray | None = None
    phi_mesh: NDArray | None = None

    F_1d_dB_norm_theta_phi: NDArray | None = None
    theta_1d: NDArray | None = None
    phi_1d: NDArray | None = None

    directivity_dB: float | None = None
    side_lobes: list[tuple[int, int, float]] | None = None
    side_lobe_level_dB: float | None = None
