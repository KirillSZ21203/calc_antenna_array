"""Повторный инференс всех элементов и три худших сравнения с FWM, без обучения."""

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if not __package__:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np

from antarray.ml.common.data import PatternPrediction
from antarray.ml.common.metrics import calculate_metrics, format_comparison
from antarray.ml.common.pattern_model import normalize_db
from antarray.ml.round32.round32_data import (
    ArrayConfiguration, load_array_geometry, load_farfield_curve, parse_round32_name,
)
from antarray.ml.round32.round32_experiment import HOLDOUT_IDS, default_model_filename, settings_for_cut
from antarray.ml.round32.round32_inference import Round32PatternCorrector


PHI_CUTS_DEG = [0.0, 45.0, 90.0]
# PHI_CUTS_DEG = [0.0]
CONFIG_IDS = list(HOLDOUT_IDS)  # Текущий набор проверки; None: holdout из артефакта модели
# CONFIG_IDS = ["seed14", "seed15"]
TSV_DIR = PROJECT_ROOT / "antarray/ml/round32/round32_tsv_files"
FARFIELD_ROOT = PROJECT_ROOT / "antarray/ml/fwm_exports/Farfield_Export_10GHz_32el_Random"
MODEL_DIR = PROJECT_ROOT / "antarray/ml/models"
MODEL_FILES = {phi: default_model_filename(settings_for_cut(phi)) for phi in PHI_CUTS_DEG}
MODEL_FILES[0.0] = "gpr_corrector_round32_phi0_r2.5lambda_n15_sincos_v2.joblib"
MODEL_FILES[45.0] = "gpr_corrector_round32_phi45_r2.5lambda_n15_sincos_v1.joblib"
MODEL_FILES[90.0] = "gpr_corrector_round32_phi90_r2.5lambda_n15_sincos_v1.joblib"
THETA_TICK_STEP = 15
THETA_MIN_DEG = -70.0
THETA_MAX_DEG = 70.0


@dataclass
class WorstCase:
    config_id: str
    element_id: int
    phi_cut_deg: float
    xy_mm: np.ndarray
    prediction: PatternPrediction
    reference_db: np.ndarray
    metrics: dict
    tsv_path: Path
    fwm_path: Path


def selected_configurations(tsv_dir, farfield_root, config_ids, settings):
    """Ищет только выбранные seed: лишние новые решётки не меняют проверочный набор."""
    ids = list(config_ids)
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Нужен непустой список seed без повторов")
    maps = []
    for directory, pattern, directories in (
        (Path(tsv_dir), "round32_*.tsv", False),
        (Path(farfield_root), "round32_*", True),
    ):
        if not directory.is_dir():
            raise FileNotFoundError(f"Каталог не найден: {directory}")
        found = {}
        for path in sorted(directory.glob(pattern)):
            if path.is_dir() != directories:
                continue
            data = parse_round32_name(path.name)
            key = data["config_id"]
            if key not in ids:
                continue
            if not np.isclose(data["diameter_m"], settings.aperture_diameter_m, rtol=0, atol=1e-12):
                raise ValueError(f"Диаметр не совпадает с моделью: {path}")
            if key in found:
                raise ValueError(f"Неоднозначная конфигурация {key}: {found[key]} и {path}")
            found[key] = path
        missing = set(ids) - found.keys()
        if missing:
            raise ValueError(f"В {directory} отсутствуют конфигурации: {sorted(missing)}")
        maps.append(found)
    return [ArrayConfiguration(key, maps[0][key], maps[1][key]) for key in sorted(ids)]


def find_worst_case(corrector, configurations, phi_cut_deg):
    """Для каждой геометрии один predict, затем цикл по Element=1...32."""
    if phi_cut_deg not in corrector.settings.phi_cuts_deg:
        raise ValueError(f"Модель не поддерживает phi={phi_cut_deg:g}°")
    theta = np.asarray(corrector.theta_grid)
    selected_indices = np.flatnonzero((theta >= THETA_MIN_DEG) & (theta <= THETA_MAX_DEG))
    if len(selected_indices) < 2:
        raise ValueError("В выбранном диапазоне theta должно быть не менее двух точек")
    worst = None
    curve_count = 0
    absolute_error_sum = 0.0
    point_count = 0
    for configuration in configurations:
        geometry = load_array_geometry(configuration.tsv_path, corrector.settings)
        predictions = corrector.predict_from_tsv(configuration.tsv_path, phi_cut_deg=phi_cut_deg)
        for index, element in enumerate(geometry.element_ids):
            # Имя формируем по данным выбранного TSV, не по настройкам одиночного инференса.
            prefix = configuration.tsv_path.name.split("_seed")[0]
            fwm_path = configuration.farfield_dir / (
                f"{prefix}_{configuration.config_id}_port{element:02d}_phi{phi_cut_deg:03g}.txt"
            )
            gain, _ = load_farfield_curve(fwm_path, phi_cut_deg, corrector.theta_grid)
            reference = normalize_db(gain)
            prediction = predictions[int(element)]
            if not np.array_equal(prediction.theta_deg, corrector.theta_grid):
                raise ValueError("Угловые сетки прогноза и FWM не совпадают")
            ref_selected = reference[selected_indices]
            predicted_selected = prediction.corrected_db[selected_indices]
            metrics = calculate_metrics(ref_selected, predicted_selected, theta_deg=theta[selected_indices])
            # Индекс нужен относительно полной сетки для отметки точки на графике.
            metrics["worst_angle_index"] = int(selected_indices[metrics["worst_angle_index"]])
            curve_count += 1
            absolute_error_sum += float(np.abs(ref_selected - predicted_selected).sum())
            point_count += len(selected_indices)
            if worst is None or metrics["max_abs_error_db"] > worst.metrics["max_abs_error_db"]:
                worst = WorstCase(
                    configuration.config_id, int(element), float(phi_cut_deg),
                    geometry.xy_m[index] * 1e3, prediction, reference, metrics,
                    configuration.tsv_path, fwm_path,
                )
        print(f"phi={phi_cut_deg:g}°: {configuration.config_id}, проверено {len(predictions)} элементов", flush=True)
    if worst is None:
        raise ValueError("Нет конфигураций для проверки")
    return worst, {"n_curves": curve_count, "mae_db": absolute_error_sum / point_count}


def plot_worst_case(case, settings):
    """Аналитика, точный FWM и GPR в одной шкале; худшая точка всегда видима."""
    prediction = case.prediction
    fig, ax = plt.subplots(figsize=(12, 7))
    label = (
        f"{case.config_id}, Element={case.element_id}, "
        f"x={case.xy_mm[0]:.3f}, y={case.xy_mm[1]:.3f} mm, phi={case.phi_cut_deg:g}°"
    )
    ax.plot(prediction.theta_deg, prediction.analytical_db, label=f"Аналитическая ДН: {label}")
    ax.plot(prediction.theta_deg, prediction.corrected_db, label=f"GPR: {label}")
    ax.plot(prediction.theta_deg, case.reference_db, label=f"FWM: {label}")
    index = case.metrics["worst_angle_index"]
    theta = case.metrics["worst_theta_deg"]
    ax.plot(
        [theta, theta], [case.reference_db[index], prediction.corrected_db[index]],
        "o-", color="tab:red", linewidth=2,
        label=f"Макс. |Δ|={case.metrics['max_abs_error_db']:.3f} дБ при theta={theta:g}°",
    )
    ax.text(
        0.02, 0.02, format_comparison(case.metrics, same_configuration=True),
        transform=ax.transAxes, fontsize=9, va="bottom",
        bbox=dict(facecolor="white", alpha=0.85),
    )
    ax.set(
        xlabel="Theta, град", ylabel="Нормированная ДН, дБ",
        title=(f"Config с наибольшим расхождением: {case.config_id}, Element={case.element_id}, phi={case.phi_cut_deg:g}°\n"
               f"Круглая ФАР: D={settings.aperture_diameter_m * 1e3:g} mm, N={settings.n_elements}, "
        f"f={settings.frequency_hz / 1e9:g} GHz; θ={THETA_MIN_DEG:g}…{THETA_MAX_DEG:g}°"),
    )
    visible = (prediction.theta_deg >= THETA_MIN_DEG) & (prediction.theta_deg <= THETA_MAX_DEG)
    lower = min(np.min(prediction.analytical_db[visible]), np.min(prediction.corrected_db[visible]), np.min(case.reference_db[visible]))
    ax.set_ylim(min(-30, float(lower) - 1), 0.5)
    ticks = np.arange(np.ceil(THETA_MIN_DEG / THETA_TICK_STEP) * THETA_TICK_STEP, THETA_MAX_DEG + 1e-9, THETA_TICK_STEP)
    ax.set_xticks(ticks)
    ax.set_xlim(THETA_MIN_DEG, THETA_MAX_DEG)
    ax.grid(True)
    ax.legend(fontsize="small")
    fig.tight_layout()
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-ids", nargs="+", default=CONFIG_IDS, help="Например seed11 seed12 seed13 seed14")
    parser.add_argument("--tsv-dir", type=Path, default=TSV_DIR)
    parser.add_argument("--farfield-root", type=Path, default=FARFIELD_ROOT)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--no-show", action="store_true", help="Пересчитать метрики без открытия окон")
    args = parser.parse_args()
    figures, results = [], []
    try:
        for phi in PHI_CUTS_DEG:
            model_path = args.model_dir / MODEL_FILES[phi]
            corrector = Round32PatternCorrector(model_path)
            # При CONFIG_IDS=None используется holdout, сохранённый в модели.
            ids = list(corrector.settings.holdout_ids if args.config_ids is None else args.config_ids)
            training_ids = set(corrector.artifact.get("training_info", {}).get("train_group_ids", []))
            overlap = set(ids) & training_ids
            if overlap:  # Проверка на перекрытие обучающей и тестовой выборок
                raise ValueError(f"Выбраны обучающие конфигурации {sorted(overlap)}; нужна проверка вне train")
            configurations = selected_configurations(args.tsv_dir, args.farfield_root, ids, corrector.settings)
            case, summary = find_worst_case(corrector, configurations, phi)
            angle = case.metrics["worst_angle_index"]
            print(
                f"\nМодель: {model_path}\nПроверены: {', '.join(ids)}; кривых: {summary['n_curves']}\n"
                f"Диапазон углов: theta={THETA_MIN_DEG:g}...{THETA_MAX_DEG:g}°\n"
                f"Худший случай: {case.config_id}, Element={case.element_id}, phi={phi:g}°, "
                f"theta={case.metrics['worst_theta_deg']:g}°\n"
                f"Макс. |Δ|={case.metrics['max_abs_error_db']:.6f} дБ; "
                f"FWM={case.reference_db[angle]:.6f} дБ; GPR={case.prediction.corrected_db[angle]:.6f} дБ\n"
                f"MAE всей проверенной выборки={summary['mae_db']:.6f} дБ; "
                f"MAE худшей кривой={case.metrics['mae_db']:.6f} дБ\n"
                f"TSV: {case.tsv_path}\nFWM: {case.fwm_path}\n",
                flush=True,
            )
            figures.append(plot_worst_case(case, corrector.settings))
            results.append(case)
        if not args.no_show:
            plt.show()  # Все три окна открываются после завершения поиска.
    finally:
        for fig in figures:
            plt.close(fig)
    return results


if __name__ == "__main__":
    main()
