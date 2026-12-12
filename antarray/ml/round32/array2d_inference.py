"""Прогноз парциальной или фазированной суммарной ДН по геометрии."""
import argparse
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np

from antarray.ml.round32.array2d_data import (
    FWM_DIR, MODEL_KIND, MODEL_PATH, PHI, THETA, TSV_DIR, analytical_map, find_files, find_port_map_root,
    blend_total_pattern, normalize_pattern, read_fwm_map, read_port_gain, scalar_sum_pattern,
)
from antarray.ml.round32.array2d_error_map import (
    MIN_FWM_DB, masked_errors, maximum, plot_error_map,
)
from antarray.ml.round32.round32_data import build_environment_features, load_array_geometry
from antarray.ml.round32.round32_experiment import Round32Settings
from antarray.ml.round32.round32_worst_cases import selected_configurations
from antarray.ml.common.metrics import calculate_metrics
from antarray.ml.common.pattern_model import analytical_pattern_db


PATTERN_KIND = "total"

SEED = "seed14"  # Конфигурация для проверки в режиме --no-worst
ELEMENT_NUM = 19
THETA_0 = 0
PHI_0 = 90

THETA_MAX_DEG = 80.0
THETA_MIN_DEG = -THETA_MAX_DEG


def print_map_maximum(label, point):
    """Выводит максимальную ошибку ДН и углы точки, если она найдена."""
    if point is None:
        print(f"{label}: max |Δ| не определён, нет точек на уровне порога FWM или выше")
        return
    p, t, value = point
    print(f"{label}: max |Δ|={value:.4f} дБ, θ={THETA[t]:g}°, φ={PHI[p]:g}°")


def report_comparison(ref, curve, indices, masked_error, p, label):
    """Печатает метрики по двумерной ДН и сечению, возвращает индекс худшей точки сечения."""
    print(f"{label} vs FWM: MAE по всей угловой сетке={np.abs(ref - curve).mean():.4f} дБ")
    print_map_maximum(f"{label}, двумерная ДН", maximum(indices, masked_error))
    section = calculate_metrics(ref[p, indices], curve[p, indices])
    print(f"{label}, сечение φ={PHI[p]:g}°: MAE={section['mae_db']:.4f} дБ, "
          f"RMSE={section['rmse_db']:.4f} дБ, r={section['pearson']:.4f}")
    if not masked_error[p].count():
        print(f"{label}, сечение: max |Δ| не определён")
        return None
    t = indices[int(masked_error[p].argmax())]
    print(f"{label}, сечение: max |Δ|={abs(ref[p, t] - curve[p, t]):.4f} дБ при θ={THETA[t]:g}°")
    return t


def main(error_map=False):
    """Запускает прогноз парциальной или суммарной ДН, её проверку и построение графиков."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--kind", choices=("partial", "total"), default=PATTERN_KIND)
    parser.add_argument("--seed", default=SEED)
    parser.add_argument("--tsv", type=Path, help="Прогноз произвольной геометрии без FWM")
    parser.add_argument("--element", type=int, choices=range(1, 33), default=ELEMENT_NUM)
    parser.add_argument("--phi", type=int, default=0, metavar="DEG", help="Сечение от −90° до 90° с шагом 1°")
    parser.add_argument("--theta-0", type=int, choices=(0, 45), default=THETA_0)
    parser.add_argument("--phi-0", type=int, choices=(0, 45, 90), default=PHI_0)
    parser.add_argument("--min-fwm-db", type=float, default=MIN_FWM_DB)
    parser.add_argument("--theta-min", type=float, default=THETA_MIN_DEG)
    parser.add_argument("--theta-max", type=float, default=THETA_MAX_DEG)
    parser.add_argument("--worst", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--compare-measured", action="store_true",
                        help="Для суммарной ДН вывести также фазированную сумму измеренных парциальных ДН")
    parser.add_argument("--no-show", action="store_true", default=False)
    args = parser.parse_args()
    if args.phi not in PHI:
        parser.error("--phi должен быть целым углом от −90° до 90°")
    if args.tsv and (error_map or args.worst):
        parser.error("Для графика ошибок и поиска максимума нужны эталоны FWM отложенных конфигураций")
    if args.compare_measured and (args.kind != "total" or args.tsv):
        parser.error("--compare-measured требует --kind total и эталон FWM для seed")
    if not args.model.is_file():
        parser.error(f"Обучите модель портового Abs(Grlz) или задайте --model: {args.model}")
    art = joblib.load(args.model)
    if (art.get("kind") != MODEL_KIND or not np.array_equal(art["cuts"], PHI)
            or not np.array_equal(art["theta"], THETA)):
        parser.error(f"Требуется модель {MODEL_KIND}. Запустите array2d_train.")
    settings = Round32Settings(**art["settings"])
    scan = (args.theta_0, args.phi_0)
    ids = settings.holdout_ids if args.worst else (args.seed,)
    if args.tsv:
        inputs = [(args.tsv.stem, args.tsv, None)]
    else:
        if set(ids) & set(settings.train_ids):
            parser.error("Запрошенный seed участвовал в обучении")
        if args.kind == "partial":
            configs = selected_configurations(TSV_DIR, find_port_map_root(FWM_DIR.parent), ids, settings)
            inputs = [(cfg.config_id, cfg.tsv_path, cfg) for cfg in configs]
        else:
            inputs = []
            for seed in ids:
                files = find_files(ids=(seed,), theta_0=scan[0], phi_0=scan[1])[seed]
                inputs.append((seed, files[".tsv"], files[".txt"]))
    winner = None
    worst_baseline = None
    measured_configs = {}
    if args.compare_measured:
        configs = selected_configurations(TSV_DIR, find_port_map_root(FWM_DIR.parent), ids, settings)
        measured_configs = {config.config_id: config for config in configs}
    weight = art.get("total_weights", {}).get(scan, 1.0)
    forecast_label = "GPR"
    if args.kind == "total" and weight != 1.0:
        forecast_label = "Аналитика + GPR"
        print(f"Доля скалярной суммы GPR в прогнозе: {weight:g}")
    validation_scores = {"Аналитика": [], forecast_label: [], "Сумма измеренных парциальных ДН": []}
    for seed, path, config in inputs:
        geo = load_array_geometry(path, settings)
        if config and geo.geometry_sha256 in art["training_geometries"]:
            parser.error(f"{seed}: геометрия участвовала в обучении")
        X, _ = build_environment_features(geo.xy_m, settings)
        gain = art["pipeline"].predict(X).reshape(len(X), len(PHI), len(THETA))
        measured = None
        if args.kind == "total":
            base = analytical_map(geo.xy_m, phi=PHI, theta_0=scan[0], phi_0=scan[1])
            gpr = scalar_sum_pattern(gain, geo.xy_m, settings.frequency_hz, scan)
            predictions = [blend_total_pattern(base, gpr, weight)]
            if args.compare_measured:
                measured_gain = read_port_gain(measured_configs[seed])
                measured = scalar_sum_pattern(measured_gain, geo.xy_m, settings.frequency_hz, scan)
            references = [None]
            if config:
                references = [read_fwm_map(config)]
                print(f"FWM ({seed}, θ₀={scan[0]}°, φ₀={scan[1]}°): {config}")
            elements = [0]
        else:
            predictions = normalize_pattern(gain)
            references = normalize_pattern(read_port_gain(config)) if config else [None] * len(X)
            elements = range(32) if args.worst else [args.element - 1]
            base = np.broadcast_to(analytical_pattern_db(THETA, -40), predictions.shape[1:])
        for i in elements:
            ref, pred = references[i], predictions[i]
            title = f"{seed}, 10 ГГц, " + (f"суммарная ДН (фазирование - аналитич. расчет), фазирование {scan}°" if args.kind == "total"
                                           else f"парциальная ДН, элемент {i+1}")
            point = None
            if ref is not None:
                indices, error = masked_errors(ref, pred, args.theta_min, args.theta_max, args.min_fwm_db)
                point = maximum(indices, error)
                if args.worst:
                    _, base_error = masked_errors(ref, base, args.theta_min, args.theta_max, args.min_fwm_db)
                    base_point = maximum(indices, base_error)
                    if base_point is not None and (worst_baseline is None or base_point[2] > worst_baseline[1][2]):
                        worst_baseline = (title, base_point)
                    comparisons = [("Аналитика", base, base_point), (forecast_label, pred, point)]
                    if measured is not None:
                        _, measured_error = masked_errors(ref, measured, args.theta_min, args.theta_max, args.min_fwm_db)
                        comparisons.append(("Сумма измеренных парциальных ДН", measured, maximum(indices, measured_error)))
                    for label, curve, peak in comparisons:
                        validation_scores[label].append((float(np.abs(ref - curve).mean()), peak[2] if peak else np.nan))
            score = point[2] if point else -np.inf
            if winner is None or score > winner[0]:
                winner = (score, title, ref, pred, base, point, measured)
    _, title, ref, pred, base, point, measured = winner
    p = point[0] if args.worst and point else int(np.flatnonzero(PHI == args.phi)[0])
    print(title)
    if ref is not None:
        indices, error = masked_errors(ref, pred, args.theta_min, args.theta_max, args.min_fwm_db)
        _, base_error = masked_errors(ref, base, args.theta_min, args.theta_max, args.min_fwm_db)
        print(f"Поиск max |Δ| при FWM ≥ {args.min_fwm_db:g} дБ, "
              f"θ от {args.theta_min:g}° до {args.theta_max:g}°")
        report_comparison(ref, base, indices, base_error, p, "Аналитика")
        t = report_comparison(ref, pred, indices, error, p, forecast_label)
        if measured is not None:
            _, measured_error = masked_errors(ref, measured, args.theta_min, args.theta_max, args.min_fwm_db)
            report_comparison(ref, measured, indices, measured_error, p, "Сумма измеренных парциальных ДН")
        if args.worst:
            print(f"Проверенные отложенные конфигурации ({len(ids)}): {', '.join(ids)}")
            print_map_maximum(f"Худший случай {forecast_label} по отложенным конфигурациям ({title})", point)
            if worst_baseline is None:
                print_map_maximum("Худший случай аналитики по отложенным конфигурациям", None)
            else:
                base_title, base_point = worst_baseline
                print_map_maximum(f"Худший случай аналитики по отложенным конфигурациям ({base_title})", base_point)
            for label, values in validation_scores.items():
                if values:
                    scores = np.asarray(values)
                    peaks = scores[:, 1]
                    peak_text = f"{np.nanmax(peaks):.4f} дБ" if np.isfinite(peaks).any() else "не определён"
                    scope = (f"по всем отложенным конфигурациям ({len(ids)})" if args.kind == "total"
                             else f"по парциальным ДН отложенных конфигураций ({len(values)} элементов)")
                    print(f"{label}, {scope}: средняя MAE={scores[:, 0].mean():.4f} дБ, "
                          f"max |Δ|={peak_text}")
        if error_map and not args.no_show:
            plot_error_map(indices, error, title, args.min_fwm_db)
    if not args.no_show:
        if not error_map:
            if ref is not None:
                plt.plot(THETA, ref[p], color="black", label="FWM")
            plt.plot(THETA, base[p], label="Аналитика")
            label = "GPR (суммарная ДН, аналитический расчет фазирования)" if args.kind == "total" else "GPR"
            if args.kind == "total" and weight != 1.0:
                label += f", доля GPR {weight:g}"
            plt.plot(THETA, pred[p], label=label)
            if measured is not None:
                plt.plot(THETA, measured[p], ls="--", label="Сумма измеренных парциальных ДН")
            if ref is not None and t is not None:
                plt.plot([THETA[t]] * 2, [ref[p,t], pred[p,t]], "ro-",
                         label=f"Макс. |Δ|={abs(ref[p,t]-pred[p,t]):.3f} дБ при θ={THETA[t]:g}°")
            plt.title(f"{title}, φ={PHI[p]:g}°")
            plt.xlabel("θ, град")
            plt.ylabel("Нормированная ДН, дБ")
            plt.xlim(args.theta_min, args.theta_max)
            plt.grid()
            plt.legend()
            fig, ax = plt.subplots(layout="constrained")
            image = ax.pcolormesh(THETA, PHI, pred, shading="nearest", cmap="viridis")
            ax.set_yticks(np.arange(-90, 91, 30))
            ax.set(title=title + ", прогноз", xlabel="θ, град", ylabel="φ, град")
            fig.colorbar(image, ax=ax, label="Нормированная ДН, дБ")
        plt.show()


if __name__ == "__main__":
    main()
