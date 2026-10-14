"""Согласованные параметры эксперимента с парциальными ДН круглой ФАР."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.constants import c


PROJECT_ROOT = Path(__file__).resolve().parents[3]
PHI_CUTS_DEG = [0.0, 45.0, 90.0]
HOLDOUT_IDS = [f"seed{seed:02d}" for seed in range(9, 14)]


@dataclass(frozen=True)
class Round32Settings:
    frequency_hz: float = 10e9
    aperture_diameter_m: float = 150e-3
    n_elements: int = 32
    n_neighbors: int = 15
    radius_wavelengths: float = 2.0
    phi_cuts_deg: tuple[float, ...] = tuple(PHI_CUTS_DEG)
    holdout_ids: tuple[str, ...] = tuple(HOLDOUT_IDS)
    random_state: int = 42

    def __post_init__(self):
        values = [self.frequency_hz, self.aperture_diameter_m, self.radius_wavelengths]
        if not np.isfinite(values).all() or min(values) <= 0:
            raise ValueError("Частота, диаметр и радиус обзора должны быть положительными")
        if self.n_elements != 32 or not 1 <= self.n_neighbors < self.n_elements:
            raise ValueError("Нужны 32 элемента и от 1 до 31 соседей")
        if not self.phi_cuts_deg or not np.isfinite(self.phi_cuts_deg).all():
            raise ValueError("Нужен непустой список конечных phi-сечений")
        if len(set(self.phi_cuts_deg)) != len(self.phi_cuts_deg):
            raise ValueError("Сечения phi не должны повторяться")
        if not self.holdout_ids or len(set(self.holdout_ids)) != len(self.holdout_ids):
            raise ValueError("Нужен непустой список уникальных отложенных конфигураций")

    @property
    def neighbor_radius_m(self) -> float:
        return self.radius_wavelengths * c / self.frequency_hz

    @property
    def theta_grid(self) -> np.ndarray:
        return np.arange(-90.0, 91.0, 1.0)


def default_settings() -> Round32Settings:
    # Списки выше являются единственной точкой настройки сечений и holdout.
    return Round32Settings(phi_cuts_deg=tuple(PHI_CUTS_DEG), holdout_ids=tuple(HOLDOUT_IDS))


def default_model_filename(settings: Round32Settings | None = None) -> str:
    """Имя отражает выбранные сечения и радиус, не заменяя прежнюю модель."""
    settings = settings or default_settings()
    cuts = "_".join(f"{phi:g}" for phi in settings.phi_cuts_deg)
    return f"gpr_corrector_round32_phi{cuts}_r{settings.radius_wavelengths:g}lambda_v1.joblib"


def feature_columns(settings: Round32Settings) -> list[str]:
    columns = ["x_m", "y_m"]
    for neighbor in range(1, settings.n_neighbors + 1):
        columns.extend([f"inverse_r_{neighbor}_m_inv", f"neighbor_phi_{neighbor}_deg"])
    # При расширении списка сечений модель должна различать сами сечения.
    if len(settings.phi_cuts_deg) > 1:
        columns.extend(["sin_phi_cut", "cos_phi_cut"])
    return columns
