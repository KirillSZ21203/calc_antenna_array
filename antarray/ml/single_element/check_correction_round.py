"""Инференс нормированной ДН для круглой апертуры с одним излучателем."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from antarray.ml.common.metrics import calculate_metrics, format_comparison

if __package__:
    from antarray.ml.single_element.inference import GPRPatternCorrector, PatternPrediction
    from antarray.ml.single_element.feature_engineering import build_round_feature_row
    from antarray.ml.common.pattern_model import normalize_db
    from antarray.ml.common.txtfile_load_and_parse import extract_data_from_filename_round1el, parse_txtfile
else:  # Прямой запуск файла, в том числе кнопкой Run в IDE.
    from antarray.ml.single_element.inference import GPRPatternCorrector, PatternPrediction
    from antarray.ml.single_element.feature_engineering import build_round_feature_row
    from antarray.ml.common.pattern_model import normalize_db
    from antarray.ml.common.txtfile_load_and_parse import extract_data_from_filename_round1el, parse_txtfile


MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "gpr_corrector_round1el_v4.joblib"
REFERENCE_DIR = Path(__file__).resolve().parents[1] / "fwm_exports" / "Farfield_Export_10GHz_Round1el" / "INFERENCE"


def build_feature_row(
    delta_x_mm: float,
    delta_y_mm: float,
    phi_cut_deg: float,
    aperture_diameter_mm: float = 150.0,
) -> dict[str, float]:
    """Строит те же непрерывные признаки, что и новый обучающий контур."""
    return build_round_feature_row(
        delta_x_mm,
        delta_y_mm,
        phi_cut_deg,
        aperture_diameter_mm=aperture_diameter_mm,
    )


def find_reference_path(
    delta_x_mm: float,
    delta_y_mm: float,
    phi_cut_deg: float,
    reference_dir: Path = REFERENCE_DIR,
) -> Path | None:
    """Возвращает только точный файл FWM, не округляя произвольную координату."""
    for path in reference_dir.glob("*.txt"):
        try:
            dx, dy, phi = extract_data_from_filename_round1el(path.name)
        except ValueError:
            continue
        if (
            np.isclose(dx, delta_x_mm, atol=1e-9, rtol=0.0)
            and np.isclose(dy, delta_y_mm, atol=1e-9, rtol=0.0)
            and np.isclose(phi, phi_cut_deg, atol=1e-9, rtol=0.0)
        ):
            return path
    return None


def get_reference_filename(delta_x_mm: float, delta_y_mm: float, phi_cut_deg: float) -> Path:
    """Совместимый интерфейс: требует существования точного эталона."""
    path = find_reference_path(delta_x_mm, delta_y_mm, phi_cut_deg)
    if path is None:
        raise FileNotFoundError(
            "Точный эталон FWM отсутствует. Это не мешает инференсу, но не позволяет "
            f"проверить точку ({delta_x_mm:g}, {delta_y_mm:g}, {phi_cut_deg:g}°)."
        )
    return path


def load_reference_pattern(delta_x_mm: float, delta_y_mm: float, phi_cut_deg: float):
    path = get_reference_filename(delta_x_mm, delta_y_mm, phi_cut_deg)
    df = parse_txtfile(path)
    df = df[(df["theta_deg"] >= -90.0) & (df["theta_deg"] <= 90.0)].sort_values("theta_deg")
    return df["theta_deg"].to_numpy(dtype=float), normalize_db(df["gain_dbi"].to_numpy(dtype=float))


def load_round_model(model_path: Path | None = None) -> GPRPatternCorrector:
    return GPRPatternCorrector(model_path or MODEL_PATH)


def predict_correction_curve(
    delta_x_mm: float,
    delta_y_mm: float,
    phi_cut_deg: float,
    aperture_diameter_mm: float = 150.0,
    model_path: Path | None = None,
):
    """Возвращает сетку модели и поправку; диаметр проверяется по артефакту."""
    corrector = load_round_model(model_path)
    artifact_diameter = float(corrector.domain["aperture_diameter_mm"])
    if not np.isclose(aperture_diameter_mm, artifact_diameter):
        raise ValueError(
            f"Модель обучена для диаметра {artifact_diameter:g} мм, получено {aperture_diameter_mm:g} мм"
        )
    theta, correction, _ = corrector.get_correction_curve(
        delta_x_mm=delta_x_mm, delta_y_mm=delta_y_mm, phi_cut_deg=phi_cut_deg,
    )
    return theta, correction


def calculate_corrected_db(
    delta_x_mm: float,
    delta_y_mm: float,
    phi_cut_deg: float,
    aperture_diameter_mm: float = 150.0,
    *,
    theta_step_deg: float = 1.0,
    model_path: Path | None = None,
) -> PatternPrediction:
    corrector = load_round_model(model_path)
    artifact_diameter = float(corrector.domain["aperture_diameter_mm"])
    if not np.isclose(aperture_diameter_mm, artifact_diameter):
        raise ValueError(
            f"Модель обучена для диаметра {artifact_diameter:g} мм, получено {aperture_diameter_mm:g} мм"
        )
    theta = np.arange(-90.0, 90.0 + theta_step_deg / 2.0, theta_step_deg)
    return corrector.predict_pattern(
        theta, delta_x_mm=delta_x_mm, delta_y_mm=delta_y_mm, phi_cut_deg=phi_cut_deg,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    # INFERENCE/dx_dy_phi.txt
    parser.add_argument("--dx", type=float, default=-21.7, dest="delta_x_mm")
    parser.add_argument("--dy", type=float, default=13.4, dest="delta_y_mm")
    parser.add_argument("--phi", type=float, default=90.0, dest="phi_cut_deg")
    parser.add_argument("--fwm-dx", type=float, default=None, help="dx эталона FWM, мм; по умолчанию --dx")
    parser.add_argument("--fwm-dy", type=float, default=None, help="dy эталона FWM, мм; по умолчанию --dy")
    parser.add_argument("--fwm-phi", type=float, default=None, help="сечение эталона FWM, град; по умолчанию --phi")
    parser.add_argument("--diameter", type=float, default=150.0, dest="aperture_diameter_mm")
    parser.add_argument("--theta-step", type=float, default=1.0)
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--plot-floor", type=float, default=-40.0, help="нижний предел только для графика")
    parser.add_argument("--save-plot", type=Path)
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()
    if args.no_show:
        plt.switch_backend("Agg")

    corrector = load_round_model(args.model)
    prediction = calculate_corrected_db(
        args.delta_x_mm, args.delta_y_mm, args.phi_cut_deg, args.aperture_diameter_mm,
        theta_step_deg=args.theta_step, model_path=args.model,
    )
    fwm_dx = args.delta_x_mm if args.fwm_dx is None else args.fwm_dx
    fwm_dy = args.delta_y_mm if args.fwm_dy is None else args.fwm_dy
    fwm_phi = args.phi_cut_deg if args.fwm_phi is None else args.fwm_phi
    reference_path = find_reference_path(fwm_dx, fwm_dy, fwm_phi)
    if reference_path is None and any(value is not None for value in (args.fwm_dx, args.fwm_dy, args.fwm_phi)):
        parser.error(f"Эталон FWM для ({fwm_dx:g}, {fwm_dy:g}, {fwm_phi:g}°) не найден в {REFERENCE_DIR}")
    same_configuration = np.allclose(
        [fwm_dx, fwm_dy, fwm_phi],
        [args.delta_x_mm, args.delta_y_mm, args.phi_cut_deg], atol=1e-9, rtol=0.0,
    )

    print(
        f"Нормированная ДН: dx={args.delta_x_mm:g} мм, dy={args.delta_y_mm:g} мм, "
        f"phi={args.phi_cut_deg:g}°"
    )

    plt.figure(figsize=(12, 8))
    if reference_path is not None:
        theta_ref, reference_db = load_reference_pattern(
            fwm_dx, fwm_dy, fwm_phi,
        )
        print(f"Эталон FWM (Full-Wave Modeling): {reference_path.name}")
        ref_prediction = corrector.predict_pattern(
            theta_ref, delta_x_mm=args.delta_x_mm,
            delta_y_mm=args.delta_y_mm, phi_cut_deg=args.phi_cut_deg,
        )
        metrics = calculate_metrics(reference_db, ref_prediction.corrected_db, theta_deg=theta_ref)
        comparison_text = format_comparison(metrics, same_configuration=same_configuration)
        print(
            f"GPR: dx={args.delta_x_mm:g}, dy={args.delta_y_mm:g} мм, phi={args.phi_cut_deg:g}°; "
            f"FWM: dx={fwm_dx:g}, dy={fwm_dy:g} мм, phi={fwm_phi:g}°"
        )
        print(comparison_text)
        plt.gca().text(0.02, 0.02, comparison_text, transform=plt.gca().transAxes,
                       fontsize=9, va="bottom", bbox=dict(facecolor="white", alpha=0.85))
        plt.plot(theta_ref, reference_db, "--r", linewidth=2,
                 label=f"FWM: dx={fwm_dx:g}, dy={fwm_dy:g} мм, phi={fwm_phi:g}°")
    else:
        print(
            "Точного эталона FWM нет: инференс выполнен, но высокая точность именно этой "
            "координаты может быть подтверждена только новым полноволновым моделированием."
        )

    plt.plot(prediction.theta_deg, prediction.analytical_db, "-b", linewidth=2, label="Аналитика cos(theta), мощностная ДН")
    plt.plot(prediction.theta_deg, prediction.corrected_db, "-.g", linewidth=2,
             label=f"Аналитика + GPR: dx={args.delta_x_mm:g}, dy={args.delta_y_mm:g} мм, phi={args.phi_cut_deg:g}°")
    plt.fill_between(
        prediction.theta_deg,
        prediction.corrected_db - 3.0 * prediction.correction_std_db,
        prediction.corrected_db + 3.0 * prediction.correction_std_db,
        color="green", alpha=0.15, label="±3σ GPR",
    )
    plt.xlabel("Theta, град")
    plt.ylabel("Нормированный уровень, дБ")
    plt.xlim(-90.0, 90.0)
    plt.ylim(args.plot_floor, 3.0)
    plt.title(
        f"Круглая апертура D={args.aperture_diameter_mm:g} мм, один излучатель, 10 ГГц\n"
        "Каждая ДН нормирована к собственному максимуму"
    )
    plt.grid(True, alpha=0.3)
    plt.legend(loc="best")
    plt.tight_layout()
    if args.save_plot:
        plt.savefig(args.save_plot, dpi=180)
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
