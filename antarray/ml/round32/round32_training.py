"""GPR-коррекция парциальных ДН 32 элементов с групповой проверкой и прогрессом."""

from dataclasses import asdict
from datetime import datetime, timezone
import sys
import time
import warnings

import numpy as np
import scipy
import sklearn
from sklearn.base import clone
from sklearn.gaussian_process.kernels import ConstantKernel, Matern
from sklearn.model_selection import GroupKFold
from tqdm.auto import tqdm

from antarray.ml.common.pattern_model import DEFAULT_POWER_FLOOR_DB, analytical_pattern_db
from antarray.ml.round32.round32_experiment import Round32Settings, default_settings
from antarray.ml.common.train_and_eval import _build_estimator, _normalized_gain, _pattern_mae, _pearson_per_curve

# Настройки ядра для экспериментов round32. Масштабы относятся к признакам
# после StandardScaler. GPR дополнительно оптимизирует их внутри этих границ
# ROUND32_MATERN_NU = (1.5, 2.5)
ROUND32_MATERN_NU = (0.1, 0.5, 1.5, 2.5)
ROUND32_LENGTH_SCALE_BOUNDS = (1e-4, 3e3)
ROUND32_CONSTANT_BOUNDS = (1e-4, 1e4)


def _round32_kernel_candidates(n_features):
    """Начальные ядра для групповой проверки round32."""
    return [
        ConstantKernel(1.0, ROUND32_CONSTANT_BOUNDS) * Matern(
            length_scale=np.ones(n_features),
            # length_scale=1.0,
            length_scale_bounds=ROUND32_LENGTH_SCALE_BOUNDS, nu=nu,
        ) for nu in ROUND32_MATERN_NU
    ]


def _metrics(theta, reference_correction, predicted_correction, *, curve_ids=None):
    reference = _normalized_gain(theta, reference_correction)
    predicted = _normalized_gain(theta, predicted_correction)
    baseline = analytical_pattern_db(theta)
    errors = reference - predicted
    correlations = _pearson_per_curve(reference, predicted)
    finite = correlations[np.isfinite(correlations)]
    worst_curve, worst_angle = np.unravel_index(np.argmax(np.abs(errors)), errors.shape)
    worst_case = {
        "theta_deg": float(theta[worst_angle]),
        "absolute_error_db": float(abs(errors[worst_curve, worst_angle])),
        "reference_db": float(reference[worst_curve, worst_angle]),
        "predicted_db": float(predicted[worst_curve, worst_angle]),
    }
    if curve_ids is not None:
        config_id, element_id, phi_cut_deg = curve_ids[worst_curve]
        worst_case.update(
            config_id=str(config_id), element_id=int(element_id), phi_cut_deg=float(phi_cut_deg),
        )
    return {
        "mae_test_db": float(np.mean(np.abs(errors))),
        "rmse_test_db": float(np.sqrt(np.mean(errors**2))),
        "mae_analytical_baseline_db": float(np.mean(np.abs(reference - baseline))),
        "pearson_mean": float(finite.mean()) if len(finite) else None,
        "pearson_min": float(finite.min()) if len(finite) else None,
        "mae_curve_median_db": float(np.median(np.mean(np.abs(errors), axis=1))),
        "mae_curve_max_db": float(np.max(np.mean(np.abs(errors), axis=1))),
        "max_abs_error_db": worst_case["absolute_error_db"],
        "worst_case": worst_case,
    }


def _select_cv_candidate(results):
    """Минимизирует худшую ошибку CV, используя MAE только для разрешения ничьей."""
    return min(results, key=lambda result: (result["max_abs_error_db"], result["mean_mae_db"]))


def train_round32_artifact(
    prepared, summary, *, settings: Round32Settings | None = None,
    cv_splits: int = 5, progress: bool = True,
) -> dict:
    """Только явный вызов запускает fit; holdout используется после выбора ядра."""
    settings = settings or default_settings()
    prepared.validate_split()
    if set(prepared.test_group_ids) != set(settings.holdout_ids):
        raise ValueError("Отложенные конфигурации не соответствуют настройкам")
    n_splits = min(cv_splits, len(set(prepared.train_group_ids)))
    if n_splits < 2:
        raise ValueError("Нужны минимум два групповых разбиения")
    cv = GroupKFold(n_splits=n_splits)
    folds = list(cv.split(prepared.X_train, groups=prepared.train_group_ids))
    kernels = _round32_kernel_candidates(len(prepared.feature_cols))
    estimator = _build_estimator(len(prepared.feature_cols), settings.random_state, kernel=kernels[0])
    total = len(kernels) * n_splits + 1
    bar = None
    if progress:
        try:
            bar = tqdm(total=total, desc="GPR: CV and final fit", unit="fit")
        except ImportError:
            print("tqdm не установлен; прогресс будет показан строками.", flush=True)

    completed, cv_results, warning_messages = 0, [], set()
    start = time.perf_counter()

    def fit_pipeline(kernel, X, y, label):
        nonlocal completed
        pipeline = clone(estimator).set_params(gpr__kernel=kernel)
        if progress:
            if bar is not None:
                bar.set_description(label)
            else:
                print(f"Начало: {label}; завершено {completed}/{total}", flush=True)
        fit_start = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            pipeline.fit(X, y)
        warning_messages.update(str(item.message) for item in caught)
        completed += 1
        duration = time.perf_counter() - fit_start
        if bar is not None:
            bar.set_postfix(last_fit_s=f"{duration:.1f}")
            bar.update(1)
        elif progress:
            print(f"Завершено {completed}/{total}: {label}, {duration:.1f} с", flush=True)
        return pipeline, duration

    try:
        for candidate, kernel in enumerate(kernels):
            fold_scores, fold_max_errors, durations = [], [], []
            for fold_number, (train, validation) in enumerate(folds, start=1):
                pipeline, duration = fit_pipeline(
                    kernel, prepared.X_train[train], prepared.y_train[train],
                    f"Matern nu={kernel.k2.nu:g}, fold {fold_number}/{n_splits}",
                )
                # Масштабирование обучено только на train текущего fold.
                prediction = pipeline.predict(prepared.X_train[validation])
                fold_scores.append(float(_pattern_mae(
                    prepared.y_train[validation], prediction, theta_grid=prepared.theta_grid,
                )))
                fold_max_errors.append(_metrics(
                    prepared.theta_grid, prepared.y_train[validation], prediction,
                )["max_abs_error_db"])
                durations.append(duration)
            cv_results.append({
                "candidate": candidate, "nu": float(kernel.k2.nu),
                "mean_mae_db": float(np.mean(fold_scores)), "fold_mae_db": fold_scores,
                "max_abs_error_db": float(max(fold_max_errors)),
                "fold_max_abs_error_db": fold_max_errors,
                "fold_fit_seconds": durations,
                "validation_group_ids": [sorted(set(prepared.train_group_ids[val])) for _, val in folds],
            })
        # Выбираем на train по худшей точке групповой проверки; MAE разрешает ничью.
        selected = _select_cv_candidate(cv_results)
        print(
            f"Выбрано Matérn nu={selected['nu']:g}: максимальная ошибка CV "
            f"{selected['max_abs_error_db']:.4f} дБ, средняя MAE CV {selected['mean_mae_db']:.4f} дБ",
            flush=True,
        )
        pipeline, _ = fit_pipeline(
            kernels[selected["candidate"]], prepared.X_train, prepared.y_train, "GPR final train-only fit",
        )
    finally:
        if bar is not None:
            bar.close()

    # Эти прогнозы не возвращаются в подбор признаков/ядра или финальный fit.
    prediction = pipeline.predict(prepared.X_test)
    metrics = _metrics(
        prepared.theta_grid, prepared.y_test, prediction, curve_ids=prepared.test_curve_ids,
    )
    per_configuration = {}
    for group in sorted(set(prepared.test_group_ids)):
        mask = prepared.test_group_ids == group
        per_configuration[group] = _metrics(
            prepared.theta_grid, prepared.y_test[mask], prediction[mask],
            curve_ids=prepared.test_curve_ids[mask],
        )
    per_phi = {}
    curve_phi = np.array([curve[2] for curve in prepared.test_curve_ids], dtype=float)
    for phi in settings.phi_cuts_deg:
        mask = curve_phi == phi
        per_phi[f"{phi:g}"] = _metrics(
            prepared.theta_grid, prepared.y_test[mask], prediction[mask],
            curve_ids=prepared.test_curve_ids[mask],
        )
    worst = metrics["worst_case"]
    print(
        f"Наихудшая ошибка holdout: {worst['absolute_error_db']:.4f} дБ; "
        f"{worst['config_id']}, Element={worst['element_id']}, "
        f"phi={worst['phi_cut_deg']:g}°, theta={worst['theta_deg']:g}°",
        flush=True,
    )
    for message in sorted(warning_messages):
        print(f"GPR warning: {message}", file=sys.stderr)

    return {
        "geometry": "round32", "artifact_version": 3, "pipeline": pipeline,
        "feature_cols": prepared.feature_cols, "theta_grid": prepared.theta_grid.copy(),
        "target_definition": {
            "analytical_floor_db": DEFAULT_POWER_FLOOR_DB,
            "analytical_pattern": "cos(theta) as normalized power on the front hemisphere",
            "correction_scale": "dB", "normalization": "to front-hemisphere maximum",
        },
        "experiment_settings": asdict(settings),
        "training_domain": {
            "aperture_diameter_mm": settings.aperture_diameter_m * 1e3,
            "n_elements": settings.n_elements, "frequency_hz": settings.frequency_hz,
            "phi_cut_values_deg": list(settings.phi_cuts_deg),
            "neighbor_radius_m": settings.neighbor_radius_m,
            "n_neighbors": settings.n_neighbors,
            "feature_units": {"coordinates": "m", "edge_distance": "m", "inverse_distance": "m^-1", "direction": "dimensionless sin/cos" if settings.neighbor_angle_encoding == "sincos" else "deg"},
            "neighbor_angle_encoding": settings.neighbor_angle_encoding,
            "neighbor_order": "ascending distance, then angle direction",
            "missing_neighbor": "inverse distance and direction both zero",
        },
        "training_info": {
            **metrics, "mae_cv_db": selected["mean_mae_db"], "metrics_per_configuration": per_configuration,
            "metrics_per_phi": per_phi,
            "saved_fit_scope": "train_only", "metrics_scope": "fixed_held_out_whole_arrays",
            "target_kind": "normalized embedded element pattern, not full-array field",
            "random_state": settings.random_state, "cv_splits": n_splits, "cv_results": cv_results,
            "selected_nu": selected["nu"],
            "selection_criterion": "min_max_abs_error_across_group_cv_folds_then_mean_mae",
            "max_abs_error_cv_db": selected["max_abs_error_db"],
            "fitted_kernel": str(pipeline.named_steps["gpr"].kernel_),
            "n_fits": total, "elapsed_seconds": time.perf_counter() - start,
            "created": datetime.now(timezone.utc).isoformat(),
            "runtime_versions": {
                "python": sys.version, "numpy": np.__version__,
                "scipy": scipy.__version__, "scikit_learn": sklearn.__version__,
            },
            "dataset_summary": summary,
            "train_group_ids": sorted(set(prepared.train_group_ids)),
            "test_group_ids": sorted(set(prepared.test_group_ids)),
            "train_curve_ids": prepared.train_curve_ids.tolist(),
            "test_curve_ids": prepared.test_curve_ids.tolist(),
        },
    }
