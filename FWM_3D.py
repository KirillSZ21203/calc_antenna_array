from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


def plot_fwm_theta_phi(filename, normalize=True, floor_db=-50):
    """Построение ДН fwm в координатах theta, phi, уровень."""
    data = np.loadtxt(filename, skiprows=2, usecols=(0, 1, 2))

    theta, theta_index = np.unique(data[:, 0], return_inverse=True)
    phi, phi_index = np.unique(data[:, 1], return_inverse=True)

    # Заполняем сетку по углам; отсутствующие точки оставляем пустыми.
    pattern_db = np.full((len(phi), len(theta)), fill_value=np.nan)
    pattern_db[phi_index, theta_index] = data[:, 2]

    if normalize:
        # Нормированная ДН: максимум равен 0 дБ.
        pattern_db -= np.nanmax(pattern_db)
        level_label = "Нормированная ДН, дБ"
    else:
        # Абсолютный Realized Gain из третьего столбца файла.
        level_label = "Realized Gain, dBi"

    # Ограничение снизу применяется только для отображения.
    pattern_plot = np.maximum(pattern_db, floor_db)
    theta_mesh, phi_mesh = np.meshgrid(theta, phi)

    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection="3d")

    surface = ax.plot_surface(
        theta_mesh,
        phi_mesh,
        pattern_plot,
        cmap="jet",
        linewidth=0.5,
        edgecolors="k",
    )

    ax.set_xlabel("Theta, град.")
    ax.set_ylabel("Phi, град.")
    ax.set_zlabel(level_label)
    ax.set_title("Диаграмма направленности fwm")
    ax.set_xlim(theta.min(), theta.max())
    ax.set_ylim(phi.min(), phi.max())

    ax.view_init(90, -90)

    fig.colorbar(surface, ax=ax, label=level_label, shrink=0.7)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # Ищем файл рядом со скриптом.
    fwm_file = Path(__file__).resolve().parent / (
        r'antarray/ml/fwm_exports/Farfield_Export_10GHz_32el_Random/3D_Patterns/'
        r'round32_D150_seed07_2026-09-22_11.12.51.txt'
    )

    plot_fwm_theta_phi(fwm_file, normalize=True, floor_db=-50)
