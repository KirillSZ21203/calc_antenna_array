"""Единые физические преобразования для обучения и инференса.
В проекте ``cos(theta)`` принят как нормированная ДН по мощности.
Коррекция обучается и применяется только в логарифмической шкале к форме ДН,
нормированной на собственный максимум.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

DEFAULT_POWER_FLOOR_DB = -40.0


def normalize_db(values_db: ArrayLike) -> NDArray[np.float64]:
    """Нормирует ДН в дБ к её собственному конечному максимуму."""
    values = np.asarray(values_db, dtype=float)
    if values.size == 0 or not np.isfinite(values).any():
        raise ValueError("Для нормировки нужна непустая ДН с конечными значениями")
    return values - np.nanmax(values)


def power_cosine_pattern(theta_deg: ArrayLike) -> NDArray[np.float64]:
    """Возвращает cos(theta) как ДН по мощности передней полусферы."""
    theta = np.asarray(theta_deg, dtype=float)
    if np.any((theta < -90.0) | (theta > 90.0)):
        raise ValueError("Модель cos(theta) определена здесь только для theta от -90 до 90 градусов")
    return np.clip(np.cos(np.deg2rad(theta)), 0.0, None)


def power_to_db(power: ArrayLike, floor_db: float = DEFAULT_POWER_FLOOR_DB) -> NDArray[np.float64]:
    """Переводит нормированную мощность в дБ с явно заданным численным полом."""
    values = np.asarray(power, dtype=float)
    if np.any(values < 0.0):
        raise ValueError("Мощность не может быть отрицательной")
    floor_power = 10.0 ** (float(floor_db) / 10.0)
    return 10.0 * np.log10(np.maximum(values, floor_power))


def analytical_pattern_db(
    theta_deg: ArrayLike,
    floor_db: float = DEFAULT_POWER_FLOOR_DB,
) -> NDArray[np.float64]:
    """Строит нормированную аналитическую ДН по мощности в дБ."""
    return normalize_db(power_to_db(power_cosine_pattern(theta_deg), floor_db=floor_db))


def correction_target_db(
    gain_dbi: ArrayLike,
    theta_deg: ArrayLike,
    floor_db: float = DEFAULT_POWER_FLOOR_DB,
) -> NDArray[np.float64]:
    """Возвращает целевую поправку к форме ДН: FWM_norm - analytical_norm."""
    return normalize_db(gain_dbi) - analytical_pattern_db(theta_deg, floor_db=floor_db)


def apply_correction_db(
    analytical_db: ArrayLike,
    correction_db: ArrayLike,
    *,
    normalize: bool = True,
) -> NDArray[np.float64]:
    """Складывает аналитический расчет и поправку в дБ без ограничения выходного диапазона."""
    analytical = np.asarray(analytical_db, dtype=float)
    correction = np.asarray(correction_db, dtype=float)
    if analytical.shape != correction.shape:
        raise ValueError(
            f"Формы аналитики и поправки должны совпадать: {analytical.shape} != {correction.shape}"
        )
    result = analytical + correction
    return normalize_db(result) if normalize else result


def _bounded_interpolate(x: ArrayLike, xp: ArrayLike, fp: ArrayLike) -> NDArray[np.float64]:
    """Линейная интерполяция без линейной экстраполяции за краями сетки."""
    x_arr = np.asarray(x, dtype=float)
    xp_arr = np.asarray(xp, dtype=float)
    fp_arr = np.asarray(fp, dtype=float)
    return np.interp(x_arr, xp_arr, fp_arr, left=fp_arr[0], right=fp_arr[-1])


