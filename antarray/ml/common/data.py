"""Общие структуры подготовленных данных и прогнозов ДН."""

from dataclasses import dataclass, field
import numpy as np
from numpy.typing import NDArray

def _group_ids(curves, position_size):
    # часть "+ 0.0" приводит -0.0 к 0.0 без округления координат.
    return np.array([
        "|".join(v if isinstance(v, str) else str(float(v) + 0.0) for v in row[:position_size])
        for row in curves
    ])


@dataclass(frozen=True)
class PreparedData:
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    X_all: np.ndarray
    y_all: np.ndarray
    feature_cols: list[str]
    theta_grid: np.ndarray
    train_group_ids: np.ndarray
    test_group_ids: np.ndarray
    all_group_ids: np.ndarray
    all_curve_ids: np.ndarray
    train_curve_ids: np.ndarray
    test_curve_ids: np.ndarray
    position_size: int
    random_state: int
    test_size: float
    source_sha256: dict[str, str] = field(default_factory=dict)
    external_reference_sha256: dict[str, str] = field(default_factory=dict)
    excluded_positions: list = field(default_factory=list)

    def validate_split(self):
        """Повторная проверка на границе обучения, в том числе для ручного PreparedData."""
        if not np.isfinite(self.theta_grid).all() or np.any(np.diff(self.theta_grid) <= 0):
            raise ValueError("theta_grid должна быть конечной и строго возрастающей")
        for name in ("train", "test"):
            X, y = getattr(self, f"X_{name}"), getattr(self, f"y_{name}")
            groups, curves = getattr(self, f"{name}_group_ids"), getattr(self, f"{name}_curve_ids")
            if X.ndim != 2 or y.ndim != 2 or len(X) == 0 or len(X) != len(y):
                raise ValueError(f"Неверные размеры {name}")
            if X.shape[1] != len(self.feature_cols) or y.shape[1] != len(self.theta_grid):
                raise ValueError(f"Признаки или углы не согласованы с {name}")
            if not np.isfinite(X).all() or not np.isfinite(y).all():
                raise ValueError(f"NaN/inf в {name}")
            if len(groups) != len(X) or len(curves) != len(X):
                raise ValueError(f"Идентификаторы не согласованы с {name}")
            if not np.array_equal(groups, _group_ids(curves, self.position_size)):
                raise ValueError(f"Группы {name} не соответствуют физическим позициям")
        if set(self.train_group_ids) & set(self.test_group_ids):
            raise ValueError("Утечка данных: физические позиции пересекаются между train и test")
        if set(map(tuple, self.X_train)) & set(map(tuple, self.X_test)):
            raise ValueError("Утечка данных: одинаковые входные признаки в train и test")


@dataclass(frozen=True)
class PatternPrediction:
    theta_deg: NDArray[np.float64]
    analytical_db: NDArray[np.float64]
    correction_db: NDArray[np.float64]
    corrected_db: NDArray[np.float64]
    correction_std_db: NDArray[np.float64]


