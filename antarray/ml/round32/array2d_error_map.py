"""Двумерный график абсолютной ошибки на угловой сетке FWM."""
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

from antarray.ml.round32.array2d_data import PHI, THETA

MIN_FWM_DB = -25.0


def masked_errors(reference, predicted, theta_min, theta_max, threshold):
    """Возвращает модули ошибок в диапазоне θ с маской по порогу FWM."""
    indices = np.flatnonzero((THETA >= theta_min) & (THETA <= theta_max))
    if len(indices) < 2 or not np.isfinite(threshold):
        raise ValueError("Проверьте диапазон theta и порог FWM")
    error = np.ma.masked_where(reference[:, indices] < threshold,
                               np.abs(predicted[:, indices] - reference[:, indices]))
    return indices, error


def maximum(indices, error):
    """Возвращает индекс φ, индекс θ и значение максимальной ошибки вне маски."""
    if not error.count():
        return None
    p, t = np.unravel_index(error.argmax(), error.shape)
    return int(p), int(indices[t]), float(error[p, t])


def total_error_scores(reference, predicted, theta_min=-70.0, theta_max=70.0, threshold=-23.0):
    """Возвращает MAE по всей угловой сетке и максимум в заданной области FWM."""
    indices, error = masked_errors(reference, predicted, theta_min, theta_max, threshold)
    point = maximum(indices, error)
    if point is None:
        raise ValueError("Нет точек для оценки максимума при заданном пороге FWM")
    return float(np.abs(reference - predicted).mean()), point[2]


def plot_error_map(indices, error, title, threshold):
    """Строит двумерный график ошибки с серой маской и маркером максимума."""
    fig, ax = plt.subplots(layout="constrained")
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("lightgray")
    point = maximum(indices, error)
    limit = point[2] if point and point[2] > 0 else 1.
    image = ax.pcolormesh(THETA[indices], PHI, error, cmap=cmap,
                          shading="nearest", vmin=0, vmax=limit)
    handles = [Patch(color="lightgray", label=f"FWM < {threshold:g} дБ (исключено)")]
    if point:
        p, t, value = point
        handles += ax.plot(THETA[t], PHI[p], "ro", label=f"Макс. {value:.3f} дБ при θ={THETA[t]:g}°, φ={PHI[p]:g}°")
    ax.set_yticks(np.arange(-90, 91, 30))
    ax.set(title=title, xlabel="θ, град", ylabel="φ, град")
    ax.legend(handles=handles)
    if point:
        fig.colorbar(image, ax=ax, label="|Прогноз − FWM|, дБ")
    else:
        ax.set_title(title + "\nНет точек на заданном уровне FWM")
    return fig


if __name__ == "__main__":
    from antarray.ml.round32.array2d_inference import main
    main(error_map=True)
