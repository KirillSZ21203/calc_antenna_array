import matplotlib.pyplot as plt
import numpy as np

from antarray import arraygrid
from antarray import apertures
from antarray.data import CalcResults
from antarray.actions import (
    main_theta_phi_1d,
    main_theta_phi_2d,
    main_uv_2d,
    main_write_coord_to_file,
    main_plot_array,
)
from antarray.tools import get_lambda, calc_phases


if __name__ == "__main__":
    # np.random.seed(100)
    freq = 10e9
    wavelength = get_lambda(freq)
    # size_x = 300e-3
    # size_y = 300e-3
    size_x = 240e-3
    size_y = 240e-3

    # dx = 21.0e-3
    # dy = 21.0e-3
    # dx = 16.5e-3
    # dy = 16.5e-3
    # dx = 0.55 * wavelength
    # dy = 0.55 * wavelength
    aperture_d = 2 * 71e-3
    # aperture_d = 0.3
    theta_0_deg = 60.0
    phi_0_deg = 135.0
    fname_coord_output = "coord_out.tsv"
    # fname_coord_output = None

    fname_dir_1d_output = "dir_1d_out.txt"
    # fname_dir_1d_output = None

    # fname_dir_2d_theta_phi_output = "dir_2d_theta_phi_out.txt"
    fname_dir_2d_theta_phi_output = None

    # x_count = int(size_x / dx)
    # y_count = int(size_y / dy)
    # count = x_count * y_count

    count = 120

    min_gap_x = 16.5e-3
    min_gap_y = 9e-3

    # Параметры сетки u-v
    step_u = 0.01
    step_v = 0.01

    # Параметры двумерной сетки theta - phi
    theta_min = 0
    theta_max = 90
    phi_min = 0
    phi_max = 360

    # theta_min = -90
    # theta_max = 90
    # phi_min = 0
    # phi_max = 180

    step_theta_2d = 0.5
    step_phi_2d = 0.5

    # Шаг расчета по theta для одномерного графика
    step_theta_1d = 0.1

    # Какие действия нужно выполнить
    # Отображение сетки размещения элементов
    action_plot_array = True
    # Расчет двумерной ДН в системе координат u-v
    action_uv_2d = True
    # Расчет двумерной ДН в системе координат theta-phi
    action_theta_phi_2d = True
    # Расчет одномерной ДН в системе координат theta-phi
    action_theta_phi_1d = True
    # Запись координат излучателей в файл tsv
    action_write_coord = True

    # aperture = apertures.RectAperture(size_x, size_y)
    aperture = apertures.RoundAperture(aperture_d)

    # coord = arraygrid.rect_regular(x_count, y_count, dx, dy)
    # coord = arraygrid.rect_random(x_count, y_count, dx, dy, 0.3 * wavelength, 0.3 * wavelength)
    # coord = arraygrid.rect_random_symmetry(
    #     x_count, y_count, dx, dy, 0.3 * wavelength, 0.3 * wavelength
    # )
    # coord = np.array([0.0, 0.0], ndmin=2)
    # coord = arraygrid.random_symmetry_size(x_count * y_count, size_x, size_y, 11e-3, 9e-3)
    # coord = arraygrid.random_symmetry_size(32, 240e-3, 240e-3, 11e-3, 9e-3)

    # coord = arraygrid.rect_random_symmetry(
    #     x_count, y_count, dx, dy, 0.3 * wavelength, 0.3 * wavelength
    # )

    # coord = arraygrid.rect_random_symmetry_with_gap(
    #     x_count,
    #     y_count,
    #     dx,
    #     dy,
    #     size_x,
    #     size_y,
    #     0.3 * wavelength,
    #     0.3 * wavelength,
    #     11e-3,
    #     9e-3,
    # )

    # coord = arraygrid.rect_random_symmetry_with_gap(
    #     8, 4, 30e-3, 60e-3,
    #     size_x, size_y,
    #     1.0 * wavelength, 1.0 * wavelength,
    #     11e-3, 9e-3
    # )

    coord, mag_tsv, phase_deg_tsv = arraygrid.load_from_tsv(
        "examples/main_optimize_X_10_tmp.tsv"
    )
    # coord = arraygrid.load_from_tsv("examples/001/patch_for_array_rect_2_14x14.tsv")

    # coord = arraygrid.random_symmetry_with_gap(aperture, count, min_gap_x, min_gap_y)
    # coord = arraygrid.random_with_gap(aperture, count, min_gap_x, min_gap_y)

    coord_x = coord[:, 0]
    coord_y = coord[:, 1]

    # Амплитудное распределение
    # mag = np.ones_like(coord_x)
    mag = mag_tsv
    # mag = np.array([1, 2, 3.5])

    # Фазовое распределение
    # phases_deg = np.rad2deg(calc_phases(coord_x, coord_y, freq, theta_0_deg, phi_0_deg))
    phases_deg = phase_deg_tsv

    print(f"Частота: {freq / 1e9} ГГц")
    print(f"Длина волны: {wavelength / 1e-3:.3f} мм")
    print(f"Число элементов: {coord.shape[0]}")
    print(f"Направление фазирования: theta={theta_0_deg} phi={phi_0_deg} град.")
    print("N        x, м        y, м         Ампл.         Фаза, град")
    for n, (x, y, A, phase) in enumerate(zip(coord_x, coord_y, mag, phases_deg)):
        print(f"{n:<8d}{x:< 13.5f}{y:< 13.5f}{A:<13.5f}{phase:< 13.5f}")

    results = CalcResults()

    if action_plot_array:
        main_plot_array(coord, aperture, min_gap_x, min_gap_y)

    if action_uv_2d:
        main_uv_2d(results, coord, freq, step_u, step_v, mag, phases_deg)

    if action_theta_phi_2d:
        main_theta_phi_2d(
            results,
            coord,
            freq,
            theta_min,
            theta_max,
            phi_min,
            phi_max,
            step_theta_2d,
            step_phi_2d,
            mag,
            phases_deg,
            fname_dir_2d_theta_phi_output,
        )

    if action_theta_phi_1d:
        main_theta_phi_1d(
            results,
            coord,
            freq,
            phi_0_deg,
            step_theta_1d,
            mag,
            phases_deg,
            fname_dir_1d_output,
        )

    if action_write_coord:
        main_write_coord_to_file(fname_coord_output, coord, freq, mag, phases_deg)

    plt.show()
