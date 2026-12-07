"""Расхождение двух нормированных ДН в дБ на одной угловой сетке.
Возможен расчет метрик как одинаковых конфигураций (погрешность прогноза),
так и разных конфигураций (их расхождение)."""

import numpy as np


def calculate_metrics(reference_db, predicted_db, *, theta_deg=None) -> dict[str, float | int]:
    """Входы — согласованные по углам кривые; нормировка здесь не меняется.

    При постоянной кривой корреляция Пирсона не определена и возвращается NaN.
    Физический смысл сравнения выбирает вызывающий скрипт.
    """
    reference = np.asarray(reference_db, dtype=float)
    predicted = np.asarray(predicted_db, dtype=float)
    if reference.ndim != 1 or predicted.shape != reference.shape or reference.size < 2:
        raise ValueError("Нужны две одномерные кривые одинаковой длины, минимум два угла")
    if not np.isfinite(reference).all() or not np.isfinite(predicted).all():
        raise ValueError("Кривые должны содержать только конечные значения")
    theta = None if theta_deg is None else np.asarray(theta_deg, dtype=float)
    if theta is not None and (
        theta.shape != reference.shape or not np.isfinite(theta).all()
        or np.any(np.diff(theta) <= 0)
    ):
        raise ValueError("Сетка theta должна соответствовать кривым, быть конечной и возрастающей")
    error = reference - predicted
    worst_index = int(np.argmax(np.abs(error)))
    pearson = (
        float(np.corrcoef(reference, predicted)[0, 1])
        if np.std(reference) > 0 and np.std(predicted) > 0 else float("nan")
    )
    metrics = {
        "mae_db": float(np.mean(np.abs(error))),
        "rmse_db": float(np.sqrt(np.mean(error**2))),
        "pearson": pearson,
        "max_abs_error_db": float(abs(error[worst_index])),
        "worst_angle_index": worst_index,
    }
    if theta is not None:
        metrics["worst_theta_deg"] = float(theta[worst_index])
    return metrics


# Реализовать показ максимального расхождения кривых прямо на графике
def format_comparison(metrics: dict[str, float | int], *, same_configuration: bool) -> str:
    """Подписывает ошибку прогноза либо расхождение разных конфигураций."""
    label = (
        "Ошибка прогноза относительно FWM (для данного графика)"
        if same_configuration else "Расхождение выбранных кривых (для данного графика) - конфигурации различаются"
    )
    correlation = metrics["pearson"]
    pearson_text = f"{correlation:.4f}" if np.isfinite(correlation) else "не определена"
    text = (
        f"{label}\nMAE={metrics['mae_db']:.4f} дБ; "
        f"RMSE={metrics['rmse_db']:.4f} дБ; r={pearson_text}"
    )
    if "max_abs_error_db" in metrics:
        text += f"\nМакс. |Δ|={metrics['max_abs_error_db']:.4f} дБ"
        if "worst_theta_deg" in metrics:
            text += f" при theta={metrics['worst_theta_deg']:g}°"
    return text
