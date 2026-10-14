"""GPR-коррекция парциальных ДН 32 элементов с групповой проверкой и прогрессом."""

from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import sys
import time
import warnings

import numpy as np
import scipy
import sklearn
from sklearn.base import clone
from sklearn.gaussian_process.kernels import ConstantKernel, Matern
from sklearn.model_selection import GroupKFold

from antarray.ml.common.pattern_model import DEFAULT_POWER_FLOOR_DB, analytical_pattern_db
from antarray.ml.round32.round32_experiment import Round32Settings, default_settings
from antarray.ml.common.train_and_eval import _build_estimator, _normalized_gain, _pattern_mae, _pearson_per_curve


def _metrics(theta, reference_correction, predicted_correction):
    reference = _normalized_gain(theta, reference_correction)
    predicted = _normalized_gain(theta, predicted_correction)
    baseline = analytical_pattern_db(theta)
    errors = reference - predicted
    correlations = _pearson_per_curve(reference, predicted)
    finite = correlations[np.isfinite(correlations)]
    return {
        "mae_test_db": float(np.mean(np.abs(errors))),
        "rmse_test_db": float(np.sqrt(np.mean(errors**2))),
        "mae_analytical_baseline_db": float(np.mean(np.abs(reference - baseline))),
        "pearson_mean": float(finite.mean()) if len(finite) else None,
        "pearson_min": float(finite.min()) if len(finite) else None,
        "mae_curve_median_db": float(np.median(np.mean(np.abs(errors), axis=1))),
        "mae_curve_max_db": float(np.max(np.mean(np.abs(errors), axis=1))),
    }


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
    estimator = _build_estimator(len(prepared.feature_cols), settings.random_state)
    kernels = [
        ConstantKernel(1.0, (1e-3, 1e3)) * Matern(
            length_scale=np.ones(len(prepared.feature_cols)),
            length_scale_bounds=(1e-2, 1e2), nu=nu,
        ) for nu in (1.5, 2.5)
    ]
    total = len(kernels) * n_splits + 1
    bar = None
    if progress:
        try:
            from tqdm.auto import tqdm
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
            fold_scores, durations = [], []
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
                durations.append(duration)
            cv_results.append({
                "candidate": candidate, "nu": float(kernel.k2.nu),
                "mean_mae_db": float(np.mean(fold_scores)), "fold_mae_db": fold_scores,
                "fold_fit_seconds": durations,
                "validation_group_ids": [sorted(set(prepared.train_group_ids[val])) for _, val in folds],
            })
        selected = min(cv_results, key=lambda result: result["mean_mae_db"])
        pipeline, _ = fit_pipeline(
            kernels[selected["candidate"]], prepared.X_train, prepared.y_train, "GPR final train-only fit",
        )
    finally:
        if bar is not None:
            bar.close()

    # Эти прогнозы не возвращаются в подбор признаков/ядра или финальный fit.
    prediction = pipeline.predict(prepared.X_test)
    metrics = _metrics(prepared.theta_grid, prepared.y_test, prediction)
    per_configuration = {}
    for group in sorted(set(prepared.test_group_ids)):
        mask = prepared.test_group_ids == group
        per_configuration[group] = _metrics(prepared.theta_grid, prepared.y_test[mask], prediction[mask])
    for message in sorted(warning_messages):
        print(f"GPR warning: {message}", file=sys.stderr)

    return {
        "geometry": "round32", "artifact_version": 1, "pipeline": pipeline,
        "feature_cols": prepared.feature_cols, "theta_grid": prepared.theta_grid.copy(),
        "target_definition": {
            "version": "normalized-power-cos-v2", "analytical_floor_db": DEFAULT_POWER_FLOOR_DB,
            "analytical_pattern": "cos(theta) as normalized power on the front hemisphere",
            "correction_scale": "dB", "normalization": "per-element curve, front-hemisphere maximum",
        },
        "experiment_settings": asdict(settings),
        "training_domain": {
            "aperture_diameter_mm": settings.aperture_diameter_m * 1e3,
            "n_elements": settings.n_elements, "frequency_hz": settings.frequency_hz,
            "phi_cut_values_deg": list(settings.phi_cuts_deg),
            "neighbor_radius_m": settings.neighbor_radius_m,
            "n_neighbors": settings.n_neighbors,
            "feature_units": {"coordinates": "m", "inverse_distance": "m^-1", "direction": "deg"},
            "neighbor_order": "ascending distance, then atan2 direction",
            "missing_neighbor": "inverse distance and direction both zero",
            "neighbor_angle_encoding": "atan2 degrees [-180, 180]; raw angle discontinuity",
        },
        "training_info": {
            **metrics, "mae_cv_db": selected["mean_mae_db"], "metrics_per_configuration": per_configuration,
            "saved_fit_scope": "train_only", "metrics_scope": "fixed_held_out_whole_arrays",
            "target_kind": "normalized embedded element pattern; not full-array field",
            "random_state": settings.random_state, "cv_splits": n_splits, "cv_results": cv_results,
            "selected_nu": selected["nu"], "fitted_kernel": str(pipeline.named_steps["gpr"].kernel_),
            "n_fits": total, "elapsed_seconds": time.perf_counter() - start,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "runtime_versions": {
                "python": sys.version, "numpy": np.__version__,
                "scipy": scipy.__version__, "scikit_learn": sklearn.__version__,
            },
            "dataset_summary": summary,
            "train_group_ids": sorted(set(prepared.train_group_ids)),
            "test_group_ids": sorted(set(prepared.test_group_ids)),
            "train_curve_ids": prepared.train_curve_ids.tolist(),
            "test_curve_ids": prepared.test_curve_ids.tolist(),
            "source_sha256": prepared.source_sha256,
            "external_reference_sha256": prepared.external_reference_sha256,
            "code_sha256": {
                str(path.relative_to(Path(__file__).resolve().parents[1])): sha256(path.read_bytes()).hexdigest()
                for path in sorted(Path(__file__).resolve().parents[1].rglob("*.py"))
            },
            "training_warnings": sorted(warning_messages),
            "uncertainty_scope": "GPR correction standard deviation, not calibrated confidence for normalized gain",
        },
    }
