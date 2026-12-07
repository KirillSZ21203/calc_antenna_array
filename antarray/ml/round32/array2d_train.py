"""Обучение отдельной GPR-модели суммарной ДН для каждого направления фазирования."""
import argparse
from pathlib import Path
import time
import joblib
import numpy as np
from itertools import product
from scipy.spatial.distance import pdist
from sklearn.preprocessing import StandardScaler
from sklearn.gaussian_process.kernels import Matern
from sklearn.model_selection import GroupKFold
from antarray.ml.common.train_and_eval import _build_estimator
from antarray.ml.round32.array2d_data import (FLOOR_DB, PHI, THETA, TRAIN_IDS, HOLDOUT_IDS,
                                               SCAN_DIRECTIONS, find_files, prepare_dataset, scan_model_path)

# Шаги по theta и phi задатся в array2d_data.py
version = 8
MATERN_NU = (0.1, 0.5, 1.5, 2.5)
SCALE_FACTORS = (0.5, 1.0, 2.0)

# Для вывода метрик при Cross-validation для отдельного сечения в консоль
CV_REPORT_PHI = 0.0
CV_THETA_MIN_DEG = -80.0
CV_THETA_MAX_DEG = 80.0

def normalize_maps(maps):
    maps = np.asarray(maps, dtype=float)
    return maps - maps.max(axis=(-2, -1), keepdims=True)


def cv_error_metrics(reference, predicted, *, phi_deg, theta_min, theta_max):
    """Ошибки проверочных решёток: вся карта и выбранная часть сечения."""
    reference, predicted = np.asarray(reference, dtype=float), np.asarray(predicted, dtype=float)
    if reference.ndim != 3 or reference.shape != predicted.shape or reference.shape[1:] != (len(PHI), len(THETA)):
        raise ValueError("Нужны согласованные карты на сетке модели")
    if not np.isfinite(reference).all() or not np.isfinite(predicted).all():
        raise ValueError("Карты содержат NaN/inf")
    phi_index = np.flatnonzero(np.isclose(PHI, phi_deg, rtol=0, atol=1e-9))
    theta_indices = np.flatnonzero((THETA >= theta_min) & (THETA <= theta_max))
    if len(phi_index) != 1 or len(theta_indices) < 2 or theta_min > theta_max:
        raise ValueError("Проверьте phi и границы theta для отчёта CV")
    error = np.abs(reference - predicted)
    section = error[:, phi_index[0], :][:, theta_indices]
    return {"map_mae_db": float(error.mean()), "map_max_db": float(error.max()),
            "section_mae_db": float(section.mean()), "section_max_db": float(section.max())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--theta-0", type=int, help="Угол сканирования theta_0 для одной модели")
    parser.add_argument("--phi-0", type=int, help="Угол сканирования phi_0 для одной модели")
    parser.add_argument("--check-data", action="store_true", help="Проверить данные без обучения")
    args = parser.parse_args()
    if (args.theta_0 is None) != (args.phi_0 is None):
        parser.error("Для одной модели задайте оба угла: --theta-0 и --phi-0")
    scans = SCAN_DIRECTIONS if args.theta_0 is None else [(args.theta_0, args.phi_0)]
    if args.output and len(scans) != 1:
        parser.error("--output задаёт имя одной модели. Укажите оба угла.")
    if set(TRAIN_IDS) & set(HOLDOUT_IDS):
        raise ValueError("Обучающие и отложенные seed пересекаются")
    # Проверяем наличие всех исходных файлов и свободных имён до первого fit.
    for theta, phi in scans:
        find_files(ids=TRAIN_IDS, theta_0=theta, phi_0=phi)
        output = args.output or scan_model_path(theta, phi)
        if not args.check_data and output.exists():
            raise FileExistsError(f"Модель уже существует: {output}. Для одной пары можно задать новое имя через --output.")
    for index, (theta, phi) in enumerate(scans, 1):
        print(f"[{index}/{len(scans)}] Сканирование: theta_0={theta}°, phi_0={phi}°", flush=True)
        data = prepare_dataset(ids=TRAIN_IDS, theta_0=theta, phi_0=phi, use_components=False)
        print(f"Данные: X={data['X'].shape}, y={data['y'].shape}; train={data['ids']}", flush=True)
        if not args.check_data:
            train_direction(data, (theta, phi), args.output or scan_model_path(theta, phi))


def median_distance(X):
    distances = pdist(StandardScaler().fit_transform(X))
    scale = float(np.median(distances))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Для подбора масштаба нужны различные обучающие геометрии")
    return scale


def scan_estimator(n_features, nu, scale):
    kernel = Matern(length_scale=scale, length_scale_bounds="fixed", nu=nu)
    return _build_estimator(n_features, 42, kernel=kernel).set_params(gpr__optimizer=None)


def train_direction(data, scan, output):
    X, y, base, ref = (data[k] for k in ("X", "y", "baseline", "reference"))
    # Проверяем параметры отчёта до первого обучения.
    cv_error_metrics(ref[:1], ref[:1], phi_deg=CV_REPORT_PHI,
                     theta_min=CV_THETA_MIN_DEG, theta_max=CV_THETA_MAX_DEG)
    folds = list(GroupKFold(n_splits=5).split(X, y, groups=np.asarray(TRAIN_IDS)))
    results = [{"nu": nu, "scale_factor": factor, "fold_mae_db": [], "fold_max_db": [],
                "fold_report": [], "fold_length_scales": [], "report_phi_deg": CV_REPORT_PHI,
                "report_theta_range_deg": [CV_THETA_MIN_DEG, CV_THETA_MAX_DEG]}
               for nu, factor in product(MATERN_NU, SCALE_FACTORS)]
    controls = []
    start = time.monotonic()
    report = dict(phi_deg=CV_REPORT_PHI, theta_min=CV_THETA_MIN_DEG, theta_max=CV_THETA_MAX_DEG)
    for number, (tr, val) in enumerate(folds, 1):
        typical_distance = median_distance(X[tr])
        mean_map = y[tr].mean(axis=0).reshape(len(PHI), len(THETA))
        controls.append({
            "validation_ids": [data["ids"][i] for i in val],
            "analytics": cv_error_metrics(ref[val], base[val], **report),
            "mean_correction": cv_error_metrics(ref[val], normalize_maps(base[val] + mean_map), **report),
        })
        for row in results:
            scale = typical_distance * row["scale_factor"]
            model = scan_estimator(X.shape[1], row["nu"], scale)
            model.fit(X[tr], y[tr])
            pred = normalize_maps(base[val] + model.predict(X[val]).reshape(ref[val].shape))
            scores = cv_error_metrics(ref[val], pred, **report)
            row["fold_report"].append(scores)
            row["fold_mae_db"].append(scores["map_mae_db"])
            row["fold_max_db"].append(scores["map_max_db"])
            row["fold_length_scales"].append(scale)
            print(f"CV {number}/{len(folds)}, nu={row['nu']:g}, length_scale={scale:.3f}: "
                  f"MAE карты={scores['map_mae_db']:.4f}, max |Δ|={scores['map_max_db']:.4f} дБ; "
                  f"сечение phi={CV_REPORT_PHI:g}°: MAE={scores['section_mae_db']:.4f}, "
                  f"max |Δ|={scores['section_max_db']:.4f} дБ", flush=True)

    best = min(results, key=lambda row: (max(row["fold_max_db"]), np.mean(row["fold_mae_db"])))
    for label, scores in (("Аналитика", [r["analytics"] for r in controls]),
                          ("Аналитика + средняя поправка", [r["mean_correction"] for r in controls]),
                          ("Аналитика + выбранный GPR", best["fold_report"])):
        print(f"{label}: средняя MAE карт={np.mean([s['map_mae_db'] for s in scores]):.4f} дБ, "
              f"худший max |Δ|={max(s['map_max_db'] for s in scores):.4f} дБ")
    final_scale = median_distance(X) * best["scale_factor"]
    print(f"Финальное обучение, Matérn nu={best['nu']:g}, length_scale={final_scale:.4f}", flush=True)
    model = scan_estimator(X.shape[1], best["nu"], final_scale)
    model.fit(X, y)
    fit_seconds = time.monotonic() - start
    print(f"Время групповой проверки и итогового обучения: {fit_seconds:.2f} с ({fit_seconds / 60:.2f} мин)", flush=True)
    artifact = {"kind": "round32_total2d", "version": version, "pipeline": model,
                "phi_deg": PHI, "theta_deg": THETA, "train_ids": TRAIN_IDS, "holdout_ids": HOLDOUT_IDS,
                "frequency_hz": 10e9, "excitation": "equal amplitudes = 1, steering phases",
                "scan_angles_deg": scan, "use_fwm_components": False,
                "training_geometries": data["geometry_by_hash"],
                "fwm_quantity": "Abs(Dir.) in dBi",
                "analytical_floor_db": FLOOR_DB, "features": "sorted x,y in m", "cv": results,
                "cv_controls": controls, "selected_nu": best["nu"], "scale_factor": best["scale_factor"],
                "length_scale": final_scale, "fit_seconds": fit_seconds}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as out:
        joblib.dump(artifact, out)
    print(f"Модель сохранена: {output}")


if __name__ == "__main__":
    main()
