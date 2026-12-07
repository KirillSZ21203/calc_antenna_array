"""Проверка сохранённой модели суммарной ДН на отложенных решётках."""
import argparse
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
from antarray.ml.round32.array2d_data import (
    PHI, THETA, HOLDOUT_IDS, model_data_options, prepare_dataset, inference_model_path,
)
from antarray.ml.round32.array2d_train import normalize_maps
from antarray.ml.common.metrics import calculate_metrics, format_comparison

# DEFAULT_MODEL = None  # Автовыбор по углам. Для конкретного файла укажите Path(...).
THETA_0 = 45
PHI_0 = 90
DEFAULT_MODEL = Path(__file__).resolve().parents[1] / f"models/gpr_round32_total2d_scan_theta{THETA_0}_phi{PHI_0}_v1.joblib"

#INFERENCE_SEED = 'seed15'  # Если None - выберет seed с наибольшим max delta среди всех
INFERENCE_SEED = 'seed13'
INFERENCE_PHI = 28  # Задаётся согласно шагу phi, выбранному при обучении
INFERENCE_WORST = True  # Значение True игнорирует INFERENCE_SEED и INFERENCE_PHI, показ seed с худшим max delta

# Границы построения графика сравнения ДН
THETA_MAX_DEG = 80.0
THETA_MIN_DEG = -THETA_MAX_DEG
MIN_FWM_DB = -30.0  # Порог по нормированной ДН FWM для поиска max delta



def display_map(pattern):
    """Возвращает исходную сетку phi и карту в порядке theta × phi."""
    pattern = np.asarray(pattern)
    if pattern.shape != (len(PHI), len(THETA)):
        raise ValueError("Размер карты не совпадает с сеткой модели")
    return PHI.copy(), pattern.T


def plot_maps(predicted, seed):
    """2D ДН с применением коррекции"""
    fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
    phi, values = display_map(predicted)
    image = ax.pcolormesh(phi, THETA, values, shading="nearest", cmap="jet", vmin=-50, vmax=0)
    ax.set(title=f"{seed}: аналитический расчет + GPR", xlabel="Phi, град", ylabel="Theta, град",
           xlim=(-90, 90), ylim=(90, -90))
    ax.grid(alpha=0.25)
    fig.colorbar(image, ax=ax, label="КНД, дБ")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--holdout", nargs="+", choices=HOLDOUT_IDS, default=HOLDOUT_IDS,
                        help="Отложенные seed для сравнения (по умолчанию все)")
    parser.add_argument("--theta-0", type=int, default=THETA_0, help="Угол сканирования theta_0, градусы")
    parser.add_argument("--phi-0", type=int, default=PHI_0, help="Угол сканирования phi_0, градусы")
    parser.add_argument("--phi", type=float, default=INFERENCE_PHI, help="Угол сечения ДН, градусы")
    parser.add_argument("--seed", default=INFERENCE_SEED, choices=HOLDOUT_IDS,
                        help="Отложенная решетка для инференса, без указания выбирается худшая")
    parser.add_argument("--worst", action=argparse.BooleanOptionalAction, default=INFERENCE_WORST,
                        help="Показать худшую точку по всем решёткам и углам")
    parser.add_argument("--no-show", action="store_true")
    parser.add_argument("--min-fwm-db", type=float, default=MIN_FWM_DB)
    args = parser.parse_args()
    if not np.isfinite(args.min_fwm_db):
        parser.error("--min-fwm-db должен быть конечным числом")
    matches = np.flatnonzero(np.isclose(PHI, args.phi, rtol=0, atol=1e-9))
    if len(matches) != 1:
        raise ValueError("phi должен быть одним из значений, согласно выбранному шагу")
    scan = (args.theta_0, args.phi_0)
    model_path = args.model or inference_model_path(*scan)
    print(f"Модель: {model_path}")
    artifact = joblib.load(model_path)
    ids = tuple(dict.fromkeys(args.holdout))
    if not args.worst and args.seed is not None and args.seed not in ids:
        parser.error("Выбранный --seed должен входить в --holdout")
    data_options = model_data_options(artifact, *scan)
    if set(artifact["train_ids"]) & set(ids):
        raise ValueError("Выбранные проверочные решётки входят в обучение модели")
    data = prepare_dataset(ids=ids, **data_options)
    predicted = normalize_maps(data["baseline"] + artifact["pipeline"].predict(data["X"]).reshape(-1, len(PHI), len(THETA)))
    errors = np.abs(data["reference"] - predicted)
    theta_indices = np.flatnonzero((THETA >= THETA_MIN_DEG) & (THETA <= THETA_MAX_DEG))
    if len(theta_indices) < 2:
        raise ValueError("Диапазон theta должен содержать не менее двух точек сетки")
    eligible = data["reference"][:, :, theta_indices] >= args.min_fwm_db
    selected_errors = np.where(eligible, errors[:, :, theta_indices], -np.inf)
    print(f"Порог для поиска max |Δ|: FWM ≥ {args.min_fwm_db:g} дБ")
    print(f"Диапазон поиска max |Δ| и отображения: theta={THETA_MIN_DEG:g}...{THETA_MAX_DEG:g}°")
    for idx, seed in enumerate(data["ids"]):
        if not eligible[idx].any():
            print(f"{seed}: нет точек выше или на пороге; MAE всей карты={errors[idx].mean():.4f} дБ")
            continue
        p, restricted_t = np.unravel_index(np.argmax(selected_errors[idx]), selected_errors[idx].shape)
        t = theta_indices[restricted_t]
        print(f"{seed}: max |Δ|={errors[idx,p,t]:.4f} дБ, phi={PHI[p]:g}°, theta={THETA[t]:g}°; MAE всей карты={errors[idx].mean():.4f} дБ")
    if eligible.any():
        worst, worst_p, restricted_t = np.unravel_index(np.argmax(selected_errors), selected_errors.shape)
        worst_t = theta_indices[restricted_t]
        print(f"Общий максимум: {data['ids'][worst]}, phi={PHI[worst_p]:g}°, theta={THETA[worst_t]:g}°, "
              f"|Δ|={errors[worst, worst_p, worst_t]:.4f} дБ; "
              f"FWM={data['reference'][worst, worst_p, worst_t]:.4f} дБ; "
              f"GPR={predicted[worst, worst_p, worst_t]:.4f} дБ")
    else:
        print("Общий максимум не определён: нет точек в заданном диапазоне и на заданном уровне FWM.")
        if args.worst or args.seed is None:
            return
    selected = worst if args.worst or args.seed is None else data["ids"].index(args.seed)
    p = int(worst_p if args.worst else matches[0])
    metrics = calculate_metrics(data["reference"][selected, p, theta_indices],
                                predicted[selected, p, theta_indices], theta_deg=THETA[theta_indices])
    candidates = np.flatnonzero(eligible[selected, p])
    t = None
    if candidates.size:
        local = candidates[np.argmax(selected_errors[selected, p, candidates])]
        t = theta_indices[local]
        metrics.update(max_abs_error_db=errors[selected, p, t], worst_angle_index=local, worst_theta_deg=THETA[t])
    else:
        metrics.pop("max_abs_error_db")
        print("В выбранном сечении нет точек с FWM на пороге или выше. Максимум не определён.")
    print(f"Средняя MAE проверенных карт ({', '.join(data['ids'])}): {errors.mean():.4f} дБ; график: {data['ids'][selected]}, phi={PHI[p]:g}°")
    print(format_comparison(metrics, same_configuration=True))
    if not args.no_show:
        plt.figure()
        fwm_label = "FWM: Abs(Theta) + Abs(Phi) по мощности" if data_options["use_components"] else "FWM Abs(Dir.)"
        plt.plot(THETA, data["reference"][selected, p], color="black", label=fwm_label)
        plt.plot(THETA, data["baseline"][selected, p], label="Аналитический расчет ДН")
        plt.plot(THETA, predicted[selected, p], label="Аналитика + GPR")
        if t is not None:
            plt.plot([THETA[t], THETA[t]], [data["reference"][selected, p, t], predicted[selected, p, t]],
                     "o-", color="red", label=f"Макс. |Δ|={metrics['max_abs_error_db']:.3f} дБ при theta = {THETA[t]:g} град")
        plt.title(f"{data['ids'][selected]}, phi={PHI[p]:g}°, 10 ГГц; ДН нормирована\n"
                  f"Сканирование: theta_0={args.theta_0}°, phi_0={args.phi_0}°")
        plt.xlabel("Theta, град")
        plt.ylabel("КНД, дБ")
        plt.xlim(THETA_MIN_DEG, THETA_MAX_DEG)
        plt.grid()
        plt.legend()
        plot_maps(predicted[selected], f"{data['ids'][selected]}, сканирование {scan}°")
        plt.show()


if __name__ == "__main__":
    main()


'''
gpr_round32_total2d_phi1_v4_min_max_delta.joblib:
Диапазон поиска max |Δ| и отображения: theta=-80...80°
seed12: max |Δ|=20.1918 дБ, phi=10°, theta=46°; MAE всей карты=1.3386 дБ
seed13: max |Δ|=18.8006 дБ, phi=84°, theta=-31°; MAE всей карты=1.1455 дБ
seed14: max |Δ|=20.6898 дБ, phi=50°, theta=27°; MAE всей карты=1.4277 дБ
seed15: max |Δ|=19.3977 дБ, phi=43°, theta=28°; MAE всей карты=1.4027 дБ
Общий максимум: seed14, phi=50°, theta=27°, |Δ|=20.6898 дБ; FWM=-28.5910 дБ; GPR=-49.2808 дБ
Средняя MAE всего holdout-набора: 1.3286 дБ; график: seed14, phi=50°
Ошибка прогноза относительно FWM (для данного графика)
MAE=2.1353 дБ; RMSE=3.3800 дБ; r=0.9340
Макс. |Δ|=20.6898 дБ при theta=27°

gpr_round32_total2d_phi1_v5_minMAE.joblib
Диапазон поиска max |Δ| и отображения: theta=-80...80°
seed12: max |Δ|=20.1918 дБ, phi=10°, theta=46°; MAE всей карты=1.3386 дБ
seed13: max |Δ|=18.8006 дБ, phi=84°, theta=-31°; MAE всей карты=1.1455 дБ
seed14: max |Δ|=20.6898 дБ, phi=50°, theta=27°; MAE всей карты=1.4277 дБ
seed15: max |Δ|=19.3977 дБ, phi=43°, theta=28°; MAE всей карты=1.4027 дБ
Общий максимум: seed14, phi=50°, theta=27°, |Δ|=20.6898 дБ; FWM=-28.5910 дБ; GPR=-49.2808 дБ
Средняя MAE всего holdout-набора: 1.3286 дБ; график: seed14, phi=50°
Ошибка прогноза относительно FWM (для данного графика)
MAE=2.1353 дБ; RMSE=3.3800 дБ; r=0.9340
Макс. |Δ|=20.6898 дБ при theta=27°
'''
