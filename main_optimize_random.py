from datetime import datetime
# import json
import numpy as np
import numpy.typing as npt
import matplotlib.pyplot as plt

from antarray.tools import (
    get_lambda,
    get_side_lobes,
    calc_F_theta_phi_norm,
    get_directivity_uv,
    calc_phases,
    plot_array,
    plot_surf_uv
)
from antarray import apertures
from antarray import arraygrid
from antarray.tsv import writeToTSV
from antarray.arrayfactor import PhaseCalculator


def goal_func_side_lobe(
    coord: npt.NDArray,
    freq: float,
    angles: list[tuple[float, float]],
    theta_mesh: npt.NDArray,
    phi_mesh: npt.NDArray,
) -> float:
    """Целевая функция для минимизации УБЛ."""
    max_val = -np.inf

    coord_x = coord[:, 0]
    coord_y = coord[:, 1]
    A0 = np.ones_like(coord_x)
    phase_calculator = PhaseCalculator(coord_x, coord_y, freq)

    for theta_0, phi_0 in angles:
        phases_rad = phase_calculator.getPhase(phi_0, theta_0)

        F = calc_F_theta_phi_norm(coord, freq, theta_mesh, phi_mesh, A0, phases_rad)
        side_lobes = get_side_lobes(F)
        main_lobe = side_lobes[0][2]
        first_lobe = side_lobes[1][2]
        side_lobe_level = first_lobe / main_lobe
        if side_lobe_level > max_val:
            max_val = side_lobe_level
    return max_val


def goal_func_directivity(
    coord: npt.NDArray,
    freq: float,
    angles: list[tuple[float, float]],
    theta_mesh: npt.NDArray,
    phi_mesh: npt.NDArray,
    u_mesh: npt.NDArray,
    v_mesh: npt.NDArray,
    step_u: float,
    step_v: float,
) -> float:
    """Целевая функция для максимизации КНД."""
    max_val = np.inf

    coord_x = coord[:, 0]
    coord_y = coord[:, 1]
    A0 = np.ones_like(coord_x)
    phase_calculator = PhaseCalculator(coord_x, coord_y, freq)

    for theta_0, phi_0 in angles:
        phases_rad = phase_calculator.getPhase(phi_0, theta_0)

        F_norm = calc_F_theta_phi_norm(
            coord, freq, theta_mesh, phi_mesh, A0, phases_rad
        )
        directivity = get_directivity_uv(F_norm, u_mesh, v_mesh, step_u, step_v)
        if directivity < max_val:
            max_val = directivity
    return -max_val


if __name__ == "__main__":
    random_seed = 13
    np.random.seed(random_seed)
    freq = 10e9
    wavelength = get_lambda(freq)

    # Углы отклонения луча, при которых оценивается целевая функция.
    # Список кортежей (theta, phi). Углы в градусах.
    # angles = [(60.0, 0.0), (60.0, 45.0), (60.0, 90.0), (60.0, 135.0)]
    # angles = [(45.0, 0.0), (45.0, 90.0), (45.0, 45.0)]
    angles = [(45.0, 0.0), (45.0, 90.0), (0.0, 0.0), (45.0, 45.0)]  # модуль УБЛ д.б >= 12
    validation_angles = [(15.0, 22.5), (30.0, 67.5), (45.0, 112.5)]
    # angles = [(0.0, 0.0)]


    # Количество элементов в антенной решетке
    # x_count = 12
    # y_count = 12
    # x_count = 8
    # y_count = 4

    # element_count = x_count * y_count
    element_count = 32
    # element_count = 116

    # Размеры антенной решетки (в метрах)
    # size_x = 300e-3
    # size_y = 300e-3
    # size_x = 240e-3
    # size_y = 240e-3
    # size_x = 2 * 122e-3
    # size_x = 2 * 90e-3
    size_x = 148e-3  # Во избежание проблем при FWM
    size_y = size_x

    # Минимальный зазор между элементами
    # min_gap_x = 0.35 * wavelength
    # min_gap_y = 0.35 * wavelength
    # min_gap_x = 16.5e-3
    # min_gap_y = 9e-3
    min_gap_x = 19e-3
    min_gap_y = 11e-3
    # min_gap_x = 19e-3
    # min_gap_y = 15e-3

    # Начальный шаг случайного смещения элементов
    # max_shift_x = 1.5 * wavelength
    # max_shift_y = 1.5 * wavelength
    max_shift_x = 0.7 * wavelength # было по 0,5   
    max_shift_y = 0.7 * wavelength

    # Критерии останова оптимизации
    # Максимальное количество итераций при оптимизации
    max_iter = 350 # было 150
    # max_iter = 550

    # Минимальный шаг случайного смещения элементов
    max_shift_stop = 0.1e-3
    # max_shift_stop = 0.08e-3

    # Коэффициент сжатия максимального смещения
    max_shift_change = 0.96 # было 0,95

    # Форма апертуры
    # aperture = apertures.RectAperture(size_x, size_y)
    aperture = apertures.RoundAperture(
        size_x - np.hypot(min_gap_x, min_gap_y)
    )  # Чтобы излучатели за края апертуры не заходили

    start_time = datetime.now()

    # Имя файла для сохранения положения излучателей лучшего решения
    coord_fname_out = (
        f"round32_D150_seed{random_seed:02d}_"
        f"{start_time:%Y-%m-%d_%H.%M.%S}.tsv"
    )
    # coord_fname_out = "main_optimize_random_out.tsv"

    # Вывод исходных данных
    print(f"Частота: {freq / 1e9} ГГц")
    print(f"Длина волны: {wavelength / 1e-3:.3f} мм")
    print(f"Размеры: {size_x / 1e-3} x {size_y / 1e-3} мм")
    print(
        f"Минимальное расстояние между элементами: {min_gap_x / 1e-3:.3f} x {min_gap_y / 1e-3:.3f} мм"
    )
    print(f"Число элементов: {element_count}")
    print(f"Файл с результатом оптимизации: {coord_fname_out}")
    print()

    # Будем использовать систему координат u-v.
    u_min = -1
    u_max = 1
    v_min = -1
    v_max = 1

    # Шаги сетки в системе координат u-v
    step_u = 0.02  # Было 0.02
    step_v = 0.02

    u = np.arange(u_min, u_max + step_u, step_u)
    v = np.arange(v_min, v_max + step_v, step_v)
    u_mesh, v_mesh = np.meshgrid(u, v)

    # Расчет двумерных массивов с узлами сетки theta-phi, соответствующие узлам сетки u-v
    uv2 = u_mesh**2 + v_mesh**2
    uv2[uv2 > 1] = np.nan
    theta_mesh = np.rad2deg(np.arcsin(np.sqrt(uv2)))
    phi_mesh = np.rad2deg(np.arctan2(v_mesh, u_mesh))

    print(f"Старт оптимизации: {start_time:%Y-%m-%d %X}")

    # Оптимизация методом случайного поиска
    best_goal = np.inf
    best_coord = None
    first_iterations = 15 # было 15
    n = 0
    # Проверка критериев останова
    while (
        n < max_iter and max_shift_x > max_shift_stop and max_shift_y > max_shift_stop
    ):
        if best_coord is None or n <= first_iterations:
            coord = arraygrid.random_with_gap(
                aperture, element_count, min_gap_x, min_gap_y
            )
        else:
            coord = arraygrid.random_with_gap_with_initial_random_count(
                aperture,
                best_coord.copy(),
                max_shift_x,
                max_shift_y,
                min_gap_x,
                min_gap_y,
            )

            # Сужение области перемещения элементов
            max_shift_x *= max_shift_change
            max_shift_y *= max_shift_change

        # Выбор целевой функции
        # Минимум УБЛ
        goal = goal_func_side_lobe(coord, freq, angles, theta_mesh, phi_mesh)

        # Максимум КНД
        # goal = goal_func_directivity(
        #     coord, freq, angles, theta_mesh, phi_mesh, u_mesh, v_mesh, step_u, step_v
        # )

        # Проверка, появилось ли лушчее решение?
        if goal < best_goal:
            best_goal = goal
            best_coord = coord

        n += 1

        print(
            f"Итерация {n:03g}:    {best_goal:.5f}    ({goal:.5f})    max_shift = {max_shift_x / 1e-3:.5f} мм"
        )

    end_time = datetime.now()
    print(f"Завершение оптимизации: {end_time:%Y-%m-%d %X}")

    delta_time = end_time - start_time
    print(f"Время оптимизации: {delta_time.total_seconds() / 60:.2f} мин.")

    # Создание файла TSV с координатами на основе лучшего решения
    x = best_coord[:, 0]
    y = best_coord[:, 1]
    z = np.zeros_like(x)
    mag = np.ones_like(x)
    phase = np.zeros_like(x)
    writeToTSV(coord_fname_out, x, y, z, mag, phase, freq)

    '''
    metadata_path = f"{coord_fname_out}.json"
    with open(metadata_path, "w", encoding="utf-8") as stream:
        json.dump(
            {
                "random_seed": random_seed,
                "frequency_hz": freq,
                "element_count": element_count,
                "aperture_size_m": [size_x, size_y],
                "minimum_gap_m": [min_gap_x, min_gap_y],
                "optimization_angles_deg": angles,
                "validation_angles_deg": validation_angles,
                "iterations": n,
                "best_side_lobe_ratio": best_goal,
            },
            stream,
            ensure_ascii=False,
            indent=2,
        )
    '''

    # Нарисуем ДН для лучшего решения на заданных углах отклонения луча
    print(f"Число элементов: {best_coord.shape[0]}")
    # Нарисовать графики на заданных углах + по нормали
    evaluation_angles = list(dict.fromkeys(angles + validation_angles))
    for theta_0, phi_0 in evaluation_angles:
        print(f"theta_0={theta_0}, phi_0={phi_0}")

        phases_rad = calc_phases(x, y, freq, theta_0, phi_0)

        F_norm = calc_F_theta_phi_norm(
            best_coord, freq, theta_mesh, phi_mesh, mag, phases_rad
        )
        F_norm_dB = 10 * np.log10(F_norm)

        directivity = get_directivity_uv(F_norm, u_mesh, v_mesh, step_u, step_v)
        directivity_dB = 10 * np.log10(directivity)

        print(f"    КНД: {directivity_dB:.3f} дБ")

        side_lobes = get_side_lobes(F_norm_dB)
        main_lobe = side_lobes[0][2]
        first_lobe = side_lobes[1][2]
        print(f"    Первый боковой лепесток: {first_lobe - main_lobe:.3f} дБ")

        F_norm_dB[F_norm_dB < -50] = -50

        fig = plt.figure()
        axes_uv = fig.add_subplot(1, 1, 1, projection="3d")
        plot_surf_uv(u_mesh, v_mesh, F_norm_dB, axes_uv)

    # Нарисуем сетку располжоения излучателей для лучшего решения
    coord_axes = plot_array(best_coord, min_gap_x, min_gap_y)
    apertures.RoundAperture(size_x).plot(coord_axes)  # !!!
    plt.show()
