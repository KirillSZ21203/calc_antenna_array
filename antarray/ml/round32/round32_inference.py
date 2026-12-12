"""Инференс парциальных ДН по полной геометрии TSV и сравнение с точным FWM."""

import argparse
from pathlib import Path
import sys

# Прямой запуск кнопкой Run в IDE, независимо от рабочего каталога.
PROJECT_ROOT = Path(__file__).resolve().parents[3]
if not __package__:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import matplotlib.pyplot as plt

from antarray.ml.common.data import PatternPrediction
from antarray.ml.common.metrics import calculate_metrics, format_comparison
from antarray.ml.common.pattern_model import _bounded_interpolate
from antarray.ml.common.pattern_model import analytical_pattern_db, apply_correction_db, normalize_db
from antarray.ml.round32.round32_data import features_for_cut, load_array_geometry, load_farfield_curve, parse_round32_name
from antarray.ml.round32.round32_experiment import (
    AVAILABLE_PHI_CUTS_DEG, Round32Settings, default_model_filename, feature_columns, settings_for_cut,
)


# Возможно переопределение этих аргументов через терминал
# "DEFAULT_..." - переменные, относящиеся к GPR

# Если нужно поменять номер конфигурации, например с seed11 на seed13, 
# меняем DEFAULT_TSV, DEFAULT_FWM_DIR
MODEL_DIR = PROJECT_ROOT / "antarray/ml/models"
MODEL_FILES = {phi: default_model_filename(settings_for_cut(phi)) for phi in AVAILABLE_PHI_CUTS_DEG}
DEFAULT_MODEL = None  # None: автоматический выбор по phi; можно задать свой Path.
DEFAULT_TSV = PROJECT_ROOT / "antarray/ml/round32/round32_tsv_files/round32_D150_seed13_2026-10-25_13.40.28.tsv"
DEFAULT_ELEMENT = 17
DEFAULT_PHI = 0.0
DEFAULT_FWM_DIR = (
    PROJECT_ROOT / "antarray/ml/fwm_exports/Farfield_Export_10GHz_32el_Random"
    / "round32_D150_seed13_2026-10-25_19.29.50"
)  # папка для выбора FWM-эталона ДН (инференс: seed 09-11, 14-15!)

# None: TSV эталона определяется по seed и каталогу FWM.
# При нескольких TSV одной конфигурации нужно задать нужный файл явно.
DEFAULT_FWM_TSV = None
DEFAULT_FWM_ELEMENT = 17  # None: тот же номер, что DEFAULT_ELEMENT / --element.
DEFAULT_FWM_PHI = None  # None: то же сечение, что DEFAULT_PHI / --phi.


def resolve_model_path(phi_cut_deg, model_path=None):
    """Явный путь имеет приоритет; автоматически выбирается модель своего phi."""
    if model_path is not None:
        return Path(model_path)
    if phi_cut_deg not in MODEL_FILES:
        raise ValueError("Автовыбор модели поддерживает только phi = 0°, 45°, 90°")
    return MODEL_DIR / MODEL_FILES[phi_cut_deg]


def resolve_fwm_reference(fwm_dir, prediction_tsv, *, fwm_tsv=None, element=1, phi=0.0):
    """Связывает эталон с его каталогом, независимо от геометрии прогноза."""
    directory = Path(fwm_dir)
    reference_data = parse_round32_name(directory.name)
    if fwm_tsv is None:
        candidates = []
        for path in sorted(Path(prediction_tsv).parent.glob("round32_*.tsv")):
            if parse_round32_name(path.name) == reference_data:
                candidates.append(path)
        if len(candidates) != 1:
            raise ValueError(
                f"Для FWM {reference_data['config_id']} найдено TSV: {len(candidates)}. "
                "Укажите соответствующий файл через DEFAULT_FWM_TSV или --fwm-tsv."
            )
        fwm_tsv = candidates[0]
    elif parse_round32_name(Path(fwm_tsv).name) != reference_data:
        raise ValueError("Каталог FWM и --fwm-tsv должны задавать одну конфигурацию/апертуру")
    prefix = f"round32_D{reference_data['diameter_m'] * 1e3:g}_{reference_data['config_id']}"
    filename = directory / f"{prefix}_port{element:02d}_phi{f'{phi:g}'.zfill(3)}.txt"
    if not filename.is_file():
        raise FileNotFoundError(f"Выбранный эталон FWM отсутствует: {filename}")
    return filename, Path(fwm_tsv)


class Round32PatternCorrector:
    def __init__(self, model_path):
        if not Path(model_path).is_file():
            raise FileNotFoundError(
                f"Модель не найдена: {model_path}. Обучите отдельную модель нужного сечения "
                "или укажите существующий файл через --model / DEFAULT_MODEL."
            )
        self.artifact = joblib.load(model_path)
        #if self.artifact.get("geometry") != "round32" or self.artifact.get("artifact_version") != 1:
        #    raise ValueError("Нужна модель round32 версии 1")
        target = self.artifact["target_definition"]
        stored_settings = dict(self.artifact["experiment_settings"])
        # Старые артефакты не содержат новых настроек и обучались без расстояния до края.
        stored_settings.setdefault("include_edge_distance", False)
        stored_settings.setdefault("neighbor_angle_encoding", "degrees")
        self.settings = Round32Settings(**stored_settings)
        if list(self.artifact["feature_cols"]) != feature_columns(self.settings):
            raise ValueError("Порядок признаков модели не соответствует настройкам")
        self.theta_grid = np.asarray(self.artifact["theta_grid"], dtype=float)
        if not np.array_equal(self.theta_grid, self.settings.theta_grid):
            raise ValueError("Угловая сетка модели не соответствует эксперименту")
        self.pipeline = self.artifact["pipeline"]
        self.floor_db = float(target["analytical_floor_db"])

    def predict_from_tsv(self, tsv_path, *, phi_cut_deg=0.0, theta_deg=None):
        """Возвращает словарь Element → прогноз. Наличие FWM-файла не требуется."""
        geometry = load_array_geometry(tsv_path, self.settings)
        X, _ = features_for_cut(geometry.xy_m, phi_cut_deg, self.settings)
        correction, std = self.pipeline.predict(X, return_std=True)
        correction, std = np.asarray(correction), np.asarray(std)
        expected = (self.settings.n_elements, len(self.theta_grid))
        if correction.shape != expected or std.shape != expected:
            raise ValueError("Размеры прогноза/неопределённости не соответствуют модели")
        if not np.isfinite(correction).all() or not np.isfinite(std).all():
            raise ValueError("Модель вернула NaN/inf")
        theta = self.theta_grid.copy() if theta_deg is None else np.asarray(theta_deg, dtype=float)
        if theta.ndim != 1 or not len(theta) or not np.isfinite(theta).all() or np.any(np.diff(theta) <= 0):
            raise ValueError("Нужна непустая конечная возрастающая сетка theta")
        if theta[0] < -90 or theta[-1] > 90:
            raise ValueError("Инференс поддерживает только переднюю полусферу −90…90°")
        base_train = analytical_pattern_db(self.theta_grid, self.floor_db)
        base = analytical_pattern_db(theta, self.floor_db)
        predictions = {}
        for index, element in enumerate(geometry.element_ids):
            corrected_train = apply_correction_db(base_train, correction[index])
            corrected = normalize_db(_bounded_interpolate(theta, self.theta_grid, corrected_train))
            predictions[int(element)] = PatternPrediction(
                theta_deg=theta.copy(), analytical_db=base.copy(), correction_db=corrected - base,
                corrected_db=corrected,
                correction_std_db=_bounded_interpolate(theta, self.theta_grid, std[index]),
            )
        return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--tsv", type=Path, default=DEFAULT_TSV)
    parser.add_argument("--element", type=int, default=DEFAULT_ELEMENT)
    parser.add_argument("--phi", type=float, default=DEFAULT_PHI)
    parser.add_argument("--fwm-txt", type=Path, help="Явно выбранный эталон FWM; отсутствие вызывает ошибку")
    parser.add_argument("--fwm-dir", type=Path, help="Каталог выбранной конфигурации FWM; по умолчанию DEFAULT_FWM_DIR")
    parser.add_argument("--no-fwm", action="store_true", help="Прогноз без эталона FWM")
    parser.add_argument("--fwm-tsv", type=Path, help="TSV эталона; по умолчанию DEFAULT_FWM_TSV или поиск по каталогу")
    parser.add_argument("--fwm-element", type=int, help="Элемент эталона; по умолчанию DEFAULT_FWM_ELEMENT или --element")
    parser.add_argument("--fwm-phi", type=float, help="Сечение эталона; по умолчанию DEFAULT_FWM_PHI или --phi")
    args = parser.parse_args()
    if args.no_fwm and (args.fwm_dir or args.fwm_txt or args.fwm_tsv or args.fwm_element is not None or args.fwm_phi is not None):
        parser.error("--no-fwm несовместим с параметрами эталона FWM")
    if args.fwm_txt and args.fwm_dir:
        parser.error("Выберите --fwm-txt или --fwm-dir")
    if not args.no_fwm:
        # Значения IDE применяем после проверки явно переданных параметров.
        # Независимые настройки эталона не должны мешать режиму --no-fwm.
        if args.fwm_tsv is None:
            args.fwm_tsv = DEFAULT_FWM_TSV
        if args.fwm_element is None:
            args.fwm_element = DEFAULT_FWM_ELEMENT
        if args.fwm_phi is None:
            args.fwm_phi = DEFAULT_FWM_PHI
    fwm_dir = args.fwm_dir or DEFAULT_FWM_DIR
    if args.fwm_txt is None and not args.no_fwm and fwm_dir is not None:
        reference_element = args.element if args.fwm_element is None else args.fwm_element
        reference_phi = args.phi if args.fwm_phi is None else args.fwm_phi
        args.fwm_txt, args.fwm_tsv = resolve_fwm_reference(
            fwm_dir, args.tsv, fwm_tsv=args.fwm_tsv,
            element=reference_element, phi=reference_phi,
        )
    if not args.fwm_txt and (args.fwm_tsv or args.fwm_element is not None or args.fwm_phi is not None):
        parser.error("Параметры эталона требуют --fwm-txt")
    try:
        model_path = resolve_model_path(args.phi, args.model)
    except ValueError as error:
        parser.error(str(error))
    corrector = Round32PatternCorrector(model_path)
    if args.phi not in corrector.settings.phi_cuts_deg:
        parser.error(
            f"Модель {model_path.name} поддерживает phi={corrector.settings.phi_cuts_deg}, "
            f"а запрошено phi={args.phi:g}°. Выберите модель этого сечения."
        )
    predictions = corrector.predict_from_tsv(args.tsv, phi_cut_deg=args.phi)
    if args.element not in predictions:
        parser.error("--element должен находиться в диапазоне от 1 до 32")
    prediction = predictions[args.element]
    geometry = load_array_geometry(args.tsv, corrector.settings)
    xy = geometry.xy_m[args.element - 1] * 1e3
    config_id = parse_round32_name(args.tsv.name)["config_id"]
    label = f"{config_id}, Element={args.element}, x={xy[0]:.3f}, y={xy[1]:.3f} mm, phi={args.phi:g}°"

    _, ax = plt.subplots()
    ax.plot(prediction.theta_deg, prediction.analytical_db, label=f"Аналитическая ДН: {label}")
    ax.plot(prediction.theta_deg, prediction.corrected_db, label=f"GPR: {label}")
    if args.fwm_txt:
        fwm_element = args.element if args.fwm_element is None else args.fwm_element
        fwm_phi = args.phi if args.fwm_phi is None else args.fwm_phi
        data = parse_round32_name(args.fwm_txt.name, farfield=True)
        if data["element_id"] != fwm_element or data["phi_cut_deg"] != fwm_phi:
            raise ValueError("Имя выбранного TXT не соответствует элементу/сечению FWM")
        fwm_tsv = args.fwm_tsv or args.tsv
        fwm_tsv_data = parse_round32_name(fwm_tsv.name)
        if data["config_id"] != fwm_tsv_data["config_id"] or not np.isclose(
            data["diameter_m"], corrector.settings.aperture_diameter_m, rtol=0, atol=1e-12,
        ) or not np.isclose(
            fwm_tsv_data["diameter_m"], corrector.settings.aperture_diameter_m, rtol=0, atol=1e-12,
        ):
            raise ValueError("Выбранному TXT требуется соответствующий TSV той же конфигурации/апертуры")
        fwm_geometry = load_array_geometry(fwm_tsv, corrector.settings)
        if not 1 <= fwm_element <= corrector.settings.n_elements:
            raise ValueError("Элемент FWM должен находиться в диапазоне от 1 до 32")
        gain, _ = load_farfield_curve(args.fwm_txt, fwm_phi, corrector.theta_grid)
        reference = normalize_db(gain)
        fwm_xy = fwm_geometry.xy_m[fwm_element - 1] * 1e3
        ax.plot(corrector.theta_grid, reference, label=(
            f"FWM: {data['config_id']}, Element={fwm_element}, x={fwm_xy[0]:.3f}, y={fwm_xy[1]:.3f} mm, phi={fwm_phi:g}°"
        ))
        same = (
            geometry.geometry_sha256 == fwm_geometry.geometry_sha256
            and fwm_element == args.element and fwm_phi == args.phi
        )
        metrics = calculate_metrics(reference, prediction.corrected_db, theta_deg=corrector.theta_grid)
        comparison_text = format_comparison(metrics, same_configuration=same)
        print(f"GPR: {args.tsv.stem}, {label}")
        print(
            f"FWM: {fwm_tsv.stem}, Element={fwm_element}, "
            f"x={fwm_xy[0]:.3f}, y={fwm_xy[1]:.3f} mm, phi={fwm_phi:g}°"
        )
        print(comparison_text)
        ax.text(0.02, 0.02, comparison_text, transform=ax.transAxes,
                fontsize=9, va="bottom", bbox=dict(facecolor="white", alpha=0.85))
        worst_index = metrics["worst_angle_index"]
        worst_theta = metrics["worst_theta_deg"]
        ax.plot(
            [worst_theta, worst_theta],
            [reference[worst_index], prediction.corrected_db[worst_index]],
            "o-", color="tab:red", linewidth=2,
            label=f"Макс. |Δ|={metrics['max_abs_error_db']:.3f} дБ при theta={worst_theta:g}°",
        )
    ax.set(xlabel="Theta, град", ylabel="Normalized gain, дБ", title=(
        f"Круглая ФАР: D={corrector.settings.aperture_diameter_m * 1e3:g} mm, N=32, f={corrector.settings.frequency_hz / 1e9:g} GHz\n"
        f"Каждая кривая нормирована к своему максимуму в передней полусфере | {args.tsv.stem}"
    ))
    ax.set_xlim(-90, 90)                    # Видимый диапазон углов
    ax.set_xticks(np.arange(-90, 91, 15))    # Метки по оси Х (углы)
    ax.grid(True)
    # На случай если N дБ скрывает худший угол - вводим параметр lowest
    N = -30.0
    lowest = min(float(np.min(prediction.analytical_db)), float(np.min(prediction.corrected_db)))
    if args.fwm_txt:
        lowest = min(lowest, float(np.min(reference)))
    ax.set_ylim(min(N, lowest + 10.0), 0.5)
    ax.set_yticks(np.arange(N, 1, 2))    # Метки по оси Y (Realized Gain)
    ax.legend(fontsize="small")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
