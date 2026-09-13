"""Обучение GPR с независимым внешним тестом по конфигурациям."""

from __future__ import annotations

from dataclasses import dataclass
import time
import warnings

import numpy as np
from sklearn.base import clone
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel as C, Matern
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from .pattern_model import analytical_pattern_db, normalize_db
    from .prepare_data_for_train import PreparedData
except ImportError:  # pragma: no cover - запуск файла как скрипта
    from pattern_model import analytical_pattern_db, normalize_db
    from prepare_data_for_train import PreparedData


@dataclass(frozen=True)
class TrainingResult:
    final_pipeline: Pipeline
    evaluation_pipeline: Pipeline
    grid_search: GridSearchCV
    metrics: dict[str, float]
    fitted_kernel: str
    warnings: list[str]
    elapsed_seconds: float


def _normalized_gain(theta_grid: np.ndarray, correction: np.ndarray) -> np.ndarray:
    base = analytical_pattern_db(theta_grid)
    return np.vstack([normalize_db(base + row) for row in np.asarray(correction, dtype=float)])


def _pearson_per_curve(reference: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    values = []
    for ref_row, pred_row in zip(reference, predicted):
        if np.std(ref_row) == 0.0 or np.std(pred_row) == 0.0:
            values.append(np.nan)
        else:
            values.append(float(np.corrcoef(ref_row, pred_row)[0, 1]))
    return np.asarray(values, dtype=float)


def _build_estimator(n_features: int, random_state: int) -> Pipeline:
    kernel = C(1.0, (1e-3, 1e3)) * Matern(
        length_scale=np.ones(n_features),
        length_scale_bounds=(1e-2, 1e2),
        nu=1.5,
    )
    return Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "gpr",
                GaussianProcessRegressor(
                    kernel=kernel,
                    alpha=1e-6,
                    normalize_y=True,
                    n_restarts_optimizer=0,
                    random_state=random_state,
                ),
            ),
        ]
    )


def train_and_evaluate(
    prepared: PreparedData,
    *,
    random_state: int = 42,
    cv_splits: int = 5,
) -> TrainingResult:
    """Подбирает гладкость на train, оценивает один раз на test и переобучает на всех данных."""
    estimator = _build_estimator(len(prepared.feature_cols), random_state)
    kernels = [
        C(1.0, (1e-3, 1e3))
        * Matern(
            length_scale=np.ones(len(prepared.feature_cols)),
            length_scale_bounds=(1e-2, 1e2),
            nu=nu,
        )
        for nu in (1.5, 2.5)
    ]
    unique_train_groups = np.unique(prepared.train_group_ids)
    n_splits = min(cv_splits, unique_train_groups.size)
    if n_splits < 2:
        raise ValueError("Для групповой кросс-валидации нужны минимум две обучающие конфигурации")

    search = GridSearchCV(
        estimator=estimator,
        param_grid={"gpr__kernel": kernels},
        scoring="neg_mean_absolute_error",
        cv=GroupKFold(n_splits=n_splits),
        # Последовательный запуск воспроизводим и не требует наследования
        # нестандартного окружения дочерними процессами.
        n_jobs=1,
        error_score="raise",
        refit=True,
    )

    start = time.time()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        search.fit(prepared.X_train, prepared.y_train, groups=prepared.train_group_ids)
        evaluation_pipeline = search.best_estimator_
        predicted_correction = evaluation_pipeline.predict(prepared.X_test)

        reference_gain = _normalized_gain(prepared.theta_grid, prepared.y_test)
        predicted_gain = _normalized_gain(prepared.theta_grid, predicted_correction)
        analytical = np.tile(analytical_pattern_db(prepared.theta_grid), (prepared.y_test.shape[0], 1))

        per_curve_mae = np.mean(np.abs(reference_gain - predicted_gain), axis=1)
        correlations = _pearson_per_curve(reference_gain, predicted_gain)
        metrics = {
            "mae_test_db": float(mean_absolute_error(reference_gain.ravel(), predicted_gain.ravel())),
            "rmse_test_db": float(root_mean_squared_error(reference_gain.ravel(), predicted_gain.ravel())),
            "mae_analytical_baseline_db": float(mean_absolute_error(reference_gain.ravel(), analytical.ravel())),
            "pearson_mean": float(np.nanmean(correlations)),
            "pearson_min": float(np.nanmin(correlations)),
            "mae_curve_median_db": float(np.median(per_curve_mae)),
            "mae_curve_max_db": float(np.max(per_curve_mae)),
            "mae_cv_db": float(-search.best_score_),
        }

        final_pipeline = clone(evaluation_pipeline)
        final_pipeline.fit(prepared.X_all, prepared.y_all)

    warning_messages = sorted({str(item.message) for item in caught})
    elapsed = time.time() - start
    fitted_kernel = str(evaluation_pipeline.named_steps["gpr"].kernel_)
    return TrainingResult(
        final_pipeline=final_pipeline,
        evaluation_pipeline=evaluation_pipeline,
        grid_search=search,
        metrics=metrics,
        fitted_kernel=fitted_kernel,
        warnings=warning_messages,
        elapsed_seconds=elapsed,
    )


def train_and_evaluate_round1el(*args, **kwargs):
    """Обратносуместимый псевдоним для нового общего контура."""
    if len(args) == 1 and isinstance(args[0], PreparedData):
        return train_and_evaluate(args[0], **kwargs)
    raise TypeError("Используйте train_and_evaluate_round1el(prepared: PreparedData)")
