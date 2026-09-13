"""Инференс нормированной ДН для прямоугольной апертуры с одним излучателем."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from ml.inference import GPRPatternCorrector
from ml.pattern_model import normalize_db
from ml.txtfile_load_and_parse import extract_coord_from_filename, parse_txtfile


BASE_DIR = Path(__file__).resolve().parent / "ml" / "Farfield_Export_10GHz_1el" / "INFERENCE"
MODEL_PATH = Path(__file__).resolve().parent / "ml" / "models" / "gpr_corrector_rect1el_v2.joblib"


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


def calculate_metrics(reference_db: np.ndarray, predicted_db: np.ndarray) -> dict[str, float]:
    error = np.asarray(reference_db) - np.asarray(predicted_db)
    correlation = float(np.corrcoef(reference_db, predicted_db)[0, 1])
    return {
        "mae_db": float(np.mean(np.abs(error))),
        "rmse_db": float(np.sqrt(np.mean(error**2))),
        "pearson": correlation,
    }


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
    parser.add_argument("--x", type=float, default=68.6, dest="x1_mm", help="координата x1, мм")
    parser.add_argument("--theta-step", type=float, default=1.0, help="шаг вывода по theta, град")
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
    reference_path = find_reference_path(args.x1_mm)

    print(f"Нормированная ДН для x1={args.x1_mm:g} мм")
    print(f"Модель: {args.model.resolve()}")
    print(f"Интерполяционный диапазон x1: {corrector.domain['x1_range_mm']} мм")

    plt.figure(figsize=(12, 8))
    if reference_path is not None:
        theta_ref, reference_db = load_reference_pattern(reference_path)
        reference_prediction = corrector.predict_pattern(theta_ref, x1_mm=args.x1_mm)
        metrics = calculate_metrics(reference_db, reference_prediction.corrected_db)
        print(f"Эталон FWM (Full-Wave Modeling): {reference_path.name}")
        print(
            f"MAE={metrics['mae_db']:.4f} дБ; RMSE={metrics['rmse_db']:.4f} дБ; "
            f"r={metrics['pearson']:.6f}"
        )
        plt.plot(theta_ref, reference_db, "--r", linewidth=2, label="FWM, нормированная ДН")
    else:
        print("Точного эталона FWM для этой координаты нет; прогноз построен без подстановки соседнего файла.")

    plt.plot(prediction.theta_deg, prediction.analytical_db, "-b", linewidth=2, label="Аналитика cos(theta), мощность")
    plt.plot(prediction.theta_deg, prediction.corrected_db, "-.g", linewidth=2, label="Аналитика + GPR")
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
    plt.title(f"Прямоугольная апертура, один излучатель: x1={args.x1_mm:g} мм")
    plt.grid(True, alpha=0.3)
    plt.legend(loc="best")
    plt.tight_layout()
    if args.save_plot:
        plt.savefig(args.save_plot, dpi=180)
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
