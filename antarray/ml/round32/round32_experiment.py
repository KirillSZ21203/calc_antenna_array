"""Согласованные параметры расчета с парциальными ДН круглой ФАР."""

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy.constants import c


PROJECT_ROOT = Path(__file__).resolve().parents[3]
AVAILABLE_PHI_CUTS_DEG = [0.0, 45.0, 90.0]
TRAIN_PHI_CUTS_DEG = [45.0, 90.0]
TRAIN_IDS = [f"seed{seed:02d}" for seed in range(1, 10)]
HOLDOUT_IDS = [f"seed{seed:02d}" for seed in range(10, 14)]  # отложено для инференса


@dataclass(frozen=True)
class Round32Settings:
    frequency_hz: float = 10e9
    aperture_diameter_m: float = 150e-3
    n_elements: int = 32
    n_neighbors: int = 15  # число соседних элементов для поиска (было 15)
    radius_wavelengths: float = 2.5  # радиус обзора (был 2.0)
    phi_cuts_deg: tuple[float, ...] = (0.0,)
    holdout_ids: tuple[str, ...] = tuple(HOLDOUT_IDS)
    random_state: int = 42
    neighbor_angle_encoding: str = "sincos"  # Новая фича
    include_edge_distance: bool = True
    train_ids: tuple[str, ...] | None = None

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
        if self.train_ids is not None:
            if not self.train_ids or len(set(self.train_ids)) != len(self.train_ids):
                raise ValueError("Нужен непустой список уникальных обучающих конфигураций")
            if set(self.train_ids) & set(self.holdout_ids):
                raise ValueError("Обучающие и отложенные конфигурации не должны пересекаться")
        if self.neighbor_angle_encoding not in ("degrees", "sincos"):
            raise ValueError("Кодирование направления на соседний излучатель: degrees или sincos")
        if not isinstance(self.include_edge_distance, bool):
            raise ValueError("include_edge_distance должен быть логическим значением")

    @property
    def neighbor_radius_m(self) -> float:
        return self.radius_wavelengths * c / self.frequency_hz

    @property
    def theta_grid(self) -> np.ndarray:
        return np.arange(-90.0, 91.0, 1.0)


def default_settings() -> Round32Settings:
    """Базовые настройки одного сечения, совместимые с прежней моделью phi=0."""
    return Round32Settings(phi_cuts_deg=(0.0,), holdout_ids=tuple(HOLDOUT_IDS), train_ids=tuple(TRAIN_IDS))


def settings_for_cut(phi_cut_deg: float) -> Round32Settings:
    """Один независимый эксперимент; holdout одинаков для всех сечений."""
    phi = float(phi_cut_deg)
    if phi not in AVAILABLE_PHI_CUTS_DEG:
        raise ValueError("Поддерживаются сечения phi = 0°, 45°, 90°")
    return replace(default_settings(), phi_cuts_deg=(phi,))


def default_model_filename(settings: Round32Settings | None = None) -> str:
    """Имя отражает выбранные сечения и радиус, не заменяя прежнюю модель."""
    settings = settings or default_settings()
    cuts = "_".join(f"{phi:g}" for phi in settings.phi_cuts_deg)
    version = 1
    encoding = "_sincos" if settings.neighbor_angle_encoding == "sincos" else ""
    edge = "_with_edge_feature" if settings.include_edge_distance else ""
    return f"gpr_corrector_round32_phi{cuts}_r{settings.radius_wavelengths:g}lambda{encoding}{edge}_v{version}.joblib"


def feature_columns(settings: Round32Settings) -> list[str]:
    columns = ["x_m", "y_m"]
    for neighbor in range(1, settings.n_neighbors + 1):
        columns.append(f"inverse_r_{neighbor}_m_inv")
        if settings.neighbor_angle_encoding == "sincos":
            columns.extend([f"neighbor_sin_phi_{neighbor}", f"neighbor_cos_phi_{neighbor}"])
        else:
            columns.append(f"neighbor_phi_{neighbor}_deg")
    if settings.include_edge_distance:
        columns.append("edge_distance_m")
    # При расширении списка сечений модель должна различать сами сечения phi через их sin и cos.
    if len(settings.phi_cuts_deg) > 1:
        columns.extend(["sin_phi_cut", "cos_phi_cut"])
    return columns
