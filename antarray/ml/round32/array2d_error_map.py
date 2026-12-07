"""Карта разности нормированных ДН GPR и FWM на отложенных решётках"""
import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if not __package__:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import matplotlib.pyplot as plt
import numpy as np

from antarray.ml.round32.array2d_data import (
    HOLDOUT_IDS, PHI, THETA, model_data_options, prepare_dataset, inference_model_path,
)
from antarray.ml.round32.array2d_train import normalize_maps


# DEFAULT_MODEL = None  # Автовыбор по углам. Для конкретного файла указать Path(...)
THETA_0 = 45
PHI_0 = 90
DEFAULT_MODEL = Path(__file__).resolve().parents[1] / f"models/gpr_round32_total2d_scan_theta{THETA_0}_phi{PHI_0}_v1.joblib"
INFERENCE_SEED = None  # Case None: решётка с наибольшей ошибкой среди holdout.
INFERENCE_PHI = 0.0   # Отметка сечения на карте - при INFERENCE_WORST=True PHI выбирается автоматически
INFERENCE_WORST = True
THETA_MIN_DEG = -80.0
THETA_MAX_DEG = 80.0
MIN_FWM_DB = -25.0  # Порог по нормированной ДН FWM для поиска max delta


def find_max_error(delta, theta_indices, reference, min_fwm_db=MIN_FWM_DB):
    """Возвращает индексы максимума среди точек FWM не ниже порога."""
    delta = np.asarray(delta, dtype=float)
    reference = np.asarray(reference, dtype=float)
    if delta.shape != (len(PHI), len(THETA)) or not np.isfinite(delta).all():
        raise ValueError("Нужна конечная карта ошибки на сетке модели")
    if reference.shape != delta.shape or not np.isfinite(reference).all():
        raise ValueError("Нужна конечная карта FWM на сетке модели")
    eligible = reference[:, theta_indices] >= min_fwm_db
    if not eligible.any():
        return None
    scores = np.where(eligible, np.abs(delta[:, theta_indices]), -np.inf)
    p, t = np.unravel_index(np.argmax(scores), scores.shape)
    return int(p), int(theta_indices[t])


def plot_error_map(delta, seed, phi_marker, theta_min, theta_max, *, reference, min_fwm_db=MIN_FWM_DB):
    """Цвет показывает модуль ошибки во всех отображаемых точках."""
    indices = np.flatnonzero((THETA >= theta_min) & (THETA <= theta_max))
    point = find_max_error(delta, indices, reference, min_fwm_db)
    magnitude = np.abs(delta[:, indices])
    limit = float(magnitude.max()) or 1.0
    fig, ax = plt.subplots(figsize=(11, 6), layout="constrained")
    image = ax.pcolormesh(PHI, THETA[indices], magnitude.T, shading="nearest",
                          cmap="PuBu", vmin=0, vmax=limit)
    ax.axvline(phi_marker, color="black", linestyle="--", linewidth=1, label=f"Сечение phi={phi_marker:g}°")
    if point is not None:
        p, t = point
        ax.plot(PHI[p], THETA[t], "o", color="red", markeredgecolor="black", markersize=15,
                label=f"Макс. |Δ|={abs(delta[p, t]):.3f} дБ; phi={PHI[p]:g}°, theta={THETA[t]:g}°")
    ax.set(title=f"{seed}: |GPR − FWM|; поиск максимума при FWM ≥ {min_fwm_db:g} дБ", xlabel="Phi, град",
           ylabel="Theta, град", xlim=(PHI[0], PHI[-1]), ylim=(theta_max, theta_min))
    ax.grid(alpha=0.25)
    ax.legend(loc="best")
    fig.colorbar(image, ax=ax, label="|GPR − FWM|, дБ")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--holdout", nargs="+", choices=HOLDOUT_IDS, default=HOLDOUT_IDS,
                        help="Отложенные seed для сравнения (по умолчанию все)")
    parser.add_argument("--theta-0", type=int, default=THETA_0, help="Угол сканирования theta_0, градусы")
    parser.add_argument("--phi-0", type=int, default=PHI_0, help="Угол сканирования phi_0, градусы")
    parser.add_argument("--seed", choices=HOLDOUT_IDS, default=INFERENCE_SEED)
    parser.add_argument("--phi", type=float, default=INFERENCE_PHI)
    parser.add_argument("--worst", action=argparse.BooleanOptionalAction, default=INFERENCE_WORST)
    parser.add_argument("--theta-min", type=float, default=THETA_MIN_DEG)
    parser.add_argument("--theta-max", type=float, default=THETA_MAX_DEG)
    parser.add_argument("--min-fwm-db", type=float, default=MIN_FWM_DB,
                        help="Нижний уровень нормированной ДН FWM для поиска максимума, дБ")
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()
    if not np.isfinite(args.min_fwm_db):
        parser.error("--min-fwm-db должен быть конечным числом")
    if not np.isfinite([args.theta_min, args.theta_max]).all() or not THETA[0] <= args.theta_min < args.theta_max <= THETA[-1]:
        raise ValueError("Границы theta должны быть внутри сетки модели и идти по возрастанию")
    indices = np.flatnonzero((THETA >= args.theta_min) & (THETA <= args.theta_max))
    if len(indices) < 2:
        raise ValueError("В заданном диапазоне theta нужно не менее двух точек")
    phi_indices = np.flatnonzero(np.isclose(PHI, args.phi, rtol=0, atol=1e-9))
    if len(phi_indices) != 1:
        raise ValueError("Выбранного сечения phi нет в сетке модели")
    scan = (args.theta_0, args.phi_0)
    model_path = args.model or inference_model_path(*scan)
    print(f"Модель: {model_path}")
    artifact = joblib.load(model_path)
    ids = tuple(dict.fromkeys(args.holdout))
    if not args.worst and args.seed is not None and args.seed not in ids:
        parser.error("Выбранный --seed должен входить в --holdout")
    data_options = model_data_options(artifact, *scan)
    overlap = set(artifact["train_ids"]) & set(ids)
    if overlap:
        raise ValueError(f"Выбранные проверочные решётки входят в обучение модели: {sorted(overlap)}")
    data = prepare_dataset(ids=ids, **data_options)
    predicted = normalize_maps(data["baseline"] + artifact["pipeline"].predict(data["X"]).reshape(-1, len(PHI), len(THETA)))
    delta = predicted - data["reference"]
    reference = data["reference"]
    cases = [find_max_error(row, indices, ref, args.min_fwm_db) for row, ref in zip(delta, reference)]
    eligible = [i for i, point in enumerate(cases) if point is not None]
    worst = max(eligible, key=lambda i: abs(delta[i][cases[i]]), default=0)
    selected = worst if args.worst or args.seed is None else data["ids"].index(args.seed)
    marker_phi = args.phi
    if cases[selected] is None:
        print(f"{data['ids'][selected]}: в заданном диапазоне нет точек с FWM ≥ {args.min_fwm_db:g} дБ")
    else:
        p, t = cases[selected]
        if args.worst:
            marker_phi = float(PHI[p])
        print(f"{data['ids'][selected]}: max |Δ|={abs(delta[selected,p,t]):.6f} дБ; "
              f"phi={PHI[p]:g}°, theta={THETA[t]:g}°; "
              f"GPR={predicted[selected,p,t]:.6f} дБ; FWM={reference[selected,p,t]:.6f} дБ")
    print(f"Сканирование: theta_0={args.theta_0}°, phi_0={args.phi_0}°; порог FWM ≥ {args.min_fwm_db:g} дБ")
    print(f"Диапазон отображения: theta={args.theta_min:g}...{args.theta_max:g}°, phi={PHI[0]:g}...{PHI[-1]:g}°")
    if not args.no_show:
        plot_error_map(delta[selected], f"{data['ids'][selected]}, сканирование {scan}°",
                       marker_phi, args.theta_min, args.theta_max, reference=reference[selected],
                       min_fwm_db=args.min_fwm_db)
        plt.show()


if __name__ == "__main__":
    main()

'''
Запуск powershell:
python -m antarray.ml.round32.array2d_error_map (--no-show)
'''
