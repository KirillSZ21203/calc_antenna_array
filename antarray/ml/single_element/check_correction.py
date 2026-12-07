"""Инференс нормированной ДН для прямоугольной апертуры с одним излучателем."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from antarray.ml.common.metrics import calculate_metrics, format_comparison

if __package__:
    from antarray.ml.single_element.inference import GPRPatternCorrector
    from antarray.ml.common.pattern_model import normalize_db
    from antarray.ml.common.txtfile_load_and_parse import extract_coord_from_filename, parse_txtfile
else:  # Прямой запуск файла, в том числе кнопкой Run в IDE.
    from antarray.ml.single_element.inference import GPRPatternCorrector
    from antarray.ml.common.pattern_model import normalize_db
    from antarray.ml.common.txtfile_load_and_parse import extract_coord_from_filename, parse_txtfile


ML_DIR = Path(__file__).resolve().parent.parent

BASE_DIR = (
    ML_DIR / "fwm_exports"
    / "Farfield_Export_10GHz_1el" / "INFERENCE"
)
MODEL_PATH = ML_DIR / "models" / "gpr_corrector_rect1el_v4.joblib"


def find_reference_path(x1_mm: float, reference_dir: Path = BASE_DIR) -> Path | None:
    """Ищет только точный эталон FWM; соседняя координата не подставляется."""
    for path in reference_dir.glob("*.txt"):
        try:
            coordinate = extract_coord_from_filename(path.name.replace(",", "."))
        except ValueError:
            continue
        if np.isclose(coordinate, x1_mm, atol=1e-9, rtol=0.0):
            return path
    return None


def load_reference_pattern(path: Path) -> tuple[np.ndarray, np.ndarray]:
    df = parse_txtfile(path)
    df = df[(df["theta_deg"] >= -90.0) & (df["theta_deg"] <= 90.0)].sort_values("theta_deg")
    return df["theta_deg"].to_numpy(dtype=float), normalize_db(df["gain_dbi"].to_numpy(dtype=float))


def run_inference(
    x1_mm: float,
    *,
    theta_step_deg: float = 1.0,
    model_path: Path = MODEL_PATH,
) -> tuple[GPRPatternCorrector, object]:
    theta = np.arange(-90.0, 90.0 + theta_step_deg / 2.0, theta_step_deg)
    corrector = GPRPatternCorrector(model_path)
    return corrector, corrector.predict_pattern(theta, x1_mm=x1_mm)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--x", type=float, default=16.7, dest="x1_mm", help="координата x1, мм")
    parser.add_argument("--fwm-x", type=float, default=None, help="координата эталона FWM, мм; по умолчанию --x")
    parser.add_argument("--theta-step", type=float, default=5.0, help="шаг вывода по theta, град")
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--plot-floor", type=float, default=-40.0, help="нижний предел только для графика")
    parser.add_argument("--save-plot", type=Path)
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()
    if args.no_show:
        plt.switch_backend("Agg")

    corrector, prediction = run_inference(
        args.x1_mm, theta_step_deg=args.theta_step, model_path=args.model,
    )
    fwm_x = args.x1_mm if args.fwm_x is None else args.fwm_x
    reference_path = find_reference_path(fwm_x)
    if reference_path is None and args.fwm_x is not None:
        parser.error(f"Эталон FWM для x1={fwm_x:g} мм не найден в {BASE_DIR}")
    same_configuration = np.isclose(fwm_x, args.x1_mm, atol=1e-9, rtol=0.0)

    print(f"Нормированная ДН для x1={args.x1_mm:g} мм")
    print(f"Модель: {args.model.resolve()}")
    print(f"Диапазон x1: {corrector.domain['x1_range_mm']} мм")

    plt.figure(figsize=(12, 8))
    if reference_path is not None:
        theta_ref, reference_db = load_reference_pattern(reference_path)
        print(f"Эталон FWM (Full-Wave Modeling): {reference_path.name}")
        reference_prediction = corrector.predict_pattern(theta_ref, x1_mm=args.x1_mm)
        metrics = calculate_metrics(reference_db, reference_prediction.corrected_db, theta_deg=theta_ref)
        comparison_text = format_comparison(metrics, same_configuration=same_configuration)
        print(f"GPR: x1={args.x1_mm:g} мм; FWM: x1={fwm_x:g} мм")
        print(comparison_text)
        plt.gca().text(0.02, 0.02, comparison_text, transform=plt.gca().transAxes,
                       fontsize=9, va="bottom", bbox=dict(facecolor="white", alpha=0.85))
        plt.plot(theta_ref, reference_db, "--r", linewidth=2, label=f"FWM: x1={fwm_x:g} мм")
    else:
        print("Точного эталона FWM для этой координаты нет; прогноз построен без подстановки соседнего файла.")

    plt.plot(prediction.theta_deg, prediction.analytical_db, "-b", linewidth=2, label="Аналитика cos(theta), мощность")
    plt.plot(prediction.theta_deg, prediction.corrected_db, "-.g", linewidth=2, label=f"Аналитика + GPR: x1={args.x1_mm:g} мм")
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
    plt.title("Прямоугольная апертура, один излучатель, 10 ГГц, phi=0°\nКаждая ДН нормирована к собственному максимуму")
    plt.grid(True, alpha=0.3)
    plt.legend(loc="best")
    plt.tight_layout()
    if args.save_plot:
        plt.savefig(args.save_plot, dpi=180)
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
