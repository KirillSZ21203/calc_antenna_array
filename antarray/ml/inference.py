"""Загрузка версионированных моделей и безопасный инференс ДН."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import joblib
import numpy as np
from numpy.typing import ArrayLike, NDArray

from .feature_engineering import build_rect_feature_row, build_round_feature_row
from .pattern_model import (
    DEFAULT_POWER_FLOOR_DB,
    TARGET_TRANSFORM_VERSION,
    analytical_pattern_db,
    apply_correction_db,
    normalize_db,
)


@dataclass(frozen=True)
class PatternPrediction:
    theta_deg: NDArray[np.float64]
    analytical_db: NDArray[np.float64]
    correction_db: NDArray[np.float64]
    corrected_db: NDArray[np.float64]
    correction_std_db: NDArray[np.float64]


def _bounded_interpolate(x: ArrayLike, xp: ArrayLike, fp: ArrayLike) -> NDArray[np.float64]:
    """Линейная интерполяция без линейной экстраполяции за краями сетки."""
    x_arr = np.asarray(x, dtype=float)
    xp_arr = np.asarray(xp, dtype=float)
    fp_arr = np.asarray(fp, dtype=float)
    return np.interp(x_arr, xp_arr, fp_arr, left=fp_arr[0], right=fp_arr[-1])


class GPRPatternCorrector:
    """Применяет GPR-поправку к нормированной аналитической ДН."""

    def __init__(self, model_path: str | Path):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Модель не найдена: {self.model_path}")
        self.artifacts = joblib.load(self.model_path)
        self._validate_artifacts()
        self.pipeline = self.artifacts["pipeline"]
        self.feature_cols = list(self.artifacts["feature_cols"])
        self.train_theta = np.asarray(self.artifacts["theta_grid"], dtype=float)
        self.geometry = str(self.artifacts["geometry"])
        self.domain = dict(self.artifacts["training_domain"])
        self.floor_db = float(
            self.artifacts["target_definition"].get("analytical_floor_db", DEFAULT_POWER_FLOOR_DB)
        )

    def _validate_artifacts(self) -> None:
        required = {
            "artifact_version",
            "geometry",
            "pipeline",
            "feature_cols",
            "theta_grid",
            "target_definition",
            "training_domain",
        }
        missing = sorted(required.difference(self.artifacts))
        if missing:
            raise ValueError(f"В артефакте модели отсутствуют поля: {missing}")
        target_version = self.artifacts["target_definition"].get("version")
        if target_version != TARGET_TRANSFORM_VERSION:
            raise ValueError(
                "Версия преобразования модели не совпадает с кодом: "
                f"{target_version!r} != {TARGET_TRANSFORM_VERSION!r}. Переобучите модель."
            )
        theta = np.asarray(self.artifacts["theta_grid"], dtype=float)
        if theta.ndim != 1 or theta.size < 2 or np.any(np.diff(theta) <= 0):
            raise ValueError("theta_grid модели должна быть возрастающим одномерным массивом")

    def validate_inputs(self, **coordinates: float) -> None:
        if self.geometry == "rect1el":
            x_mm = float(coordinates["x1_mm"])
            lower, upper = self.domain["x1_range_mm"]
            if not lower <= x_mm <= upper:
                raise ValueError(
                    f"x1={x_mm:g} мм вне интерполяционного диапазона модели [{lower:g}, {upper:g}] мм"
                )
            return

        if self.geometry == "round1el":
            # Область координат не проверяем; точность новой позиции оценивается по CST.
            phi_cut_deg = float(coordinates["phi_cut_deg"])
            phi_min, phi_max = self.domain["phi_cut_range_deg"]
            if not phi_min <= phi_cut_deg <= phi_max:
                raise ValueError(
                    f"phi={phi_cut_deg:g}° вне проверенного диапазона сечений [{phi_min:g}, {phi_max:g}]°"
                )
            return

        raise ValueError(f"Неизвестный тип геометрии модели: {self.geometry}")

    def _features_rect(self, x1_mm: float) -> Mapping[str, float]:
        width = float(self.domain["aperture_width_mm"])
        return build_rect_feature_row(x1_mm, aperture_width_mm=width)

    def _features_round(self, delta_x_mm: float, delta_y_mm: float, phi_cut_deg: float) -> Mapping[str, float]:
        radius = float(self.domain["aperture_diameter_mm"]) / 2.0
        return build_round_feature_row(
            delta_x_mm,
            delta_y_mm,
            phi_cut_deg,
            aperture_diameter_mm=2.0 * radius,
        )

    def get_correction_curve(self, **coordinates: float):
        self.validate_inputs(**coordinates)
        if self.geometry == "rect1el":
            feature_row = self._features_rect(float(coordinates["x1_mm"]))
        else:
            feature_row = self._features_round(
                float(coordinates["delta_x_mm"]),
                float(coordinates["delta_y_mm"]),
                float(coordinates["phi_cut_deg"]),
            )
        feature_values = np.array([[feature_row[col] for col in self.feature_cols]], dtype=float)
        prediction, std = self.pipeline.predict(feature_values, return_std=True)
        correction = np.asarray(prediction, dtype=float).reshape(-1)
        uncertainty = np.asarray(std, dtype=float).reshape(-1)
        if correction.size != self.train_theta.size or uncertainty.size != self.train_theta.size:
            raise ValueError("Размер предсказания не совпадает с theta_grid модели")
        return self.train_theta.copy(), correction, uncertainty

    def predict_pattern(self, theta_deg: ArrayLike, **coordinates: float) -> PatternPrediction:
        theta = np.asarray(theta_deg, dtype=float)
        if theta.ndim != 1:
            raise ValueError("theta_deg должен быть одномерным массивом")
        theta_train, correction_train, std_train = self.get_correction_curve(**coordinates)
        analytical_train = analytical_pattern_db(theta_train, floor_db=self.floor_db)
        corrected_train = apply_correction_db(analytical_train, correction_train, normalize=True)

        # Интерполируем итоговую ДН, а не резко меняющуюся поправку около ±90°.
        # Иначе численный пол аналитики создаёт несуществующие пики между 85° и 90°.
        corrected = _bounded_interpolate(theta, theta_train, corrected_train)
        corrected = normalize_db(corrected)
        std = _bounded_interpolate(theta, theta_train, std_train)
        analytical = analytical_pattern_db(theta, floor_db=self.floor_db)
        correction = corrected - analytical
        return PatternPrediction(theta, analytical, correction, corrected, std)
