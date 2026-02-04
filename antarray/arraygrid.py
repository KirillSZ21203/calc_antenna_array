import numpy as np
import numpy.typing as npt

from .apertures import ApertureBase


def create_symmetry(q1: npt.NDArray) -> npt.NDArray:
    """Создает полную антенную решетку по координатам излучателей одной четверти.

        q1 - координаты излучателей в одной четверти. Двумерынй массив.
    Количество строк равно количеству излучателей. Количество столбцов = 2.
    """
    q2 = np.array([(-x_i, y_i) for x_i, y_i in q1])
    q3 = np.array([(-x_i, -y_i) for x_i, y_i in q1])
    q4 = np.array([(x_i, -y_i) for x_i, y_i in q1])
    return np.concatenate((q1, q2, q3, q4))


def rect_regular(nx: int, ny: int, dx: float, dy: float) -> npt.NDArray:
    """Создает прямоугольную регулярную сетку.

    nx - количество элементов по оси X.
    ny - количество элементов по оси Y.
    dx - шаг по оси X.
    dy - шаг по оси Y.
    """
    x = np.arange(nx) * dx - (nx - 1) * dx / 2
    y = np.arange(ny) * dy - (ny - 1) * dy / 2
    return np.array([(x_i, y_i) for x_i in x for y_i in y])


def rect_random(
    nx: int, ny: int, dx: float, dy: float, max_shift_x: float, max_shift_y: float
) -> npt.NDArray:
    """Создает нерегулярную сетку на основе прямоугольной регулярной, добавляя случайные отклонения.

    Не используется симметрия.

    nx - количество элементов по оси X.
    ny - количество элементов по оси Y.
    dx - шаг по оси X.
    dy - шаг по оси Y.
    max_shift_x - максимальное случайное отклонение по оси X.
    max_shift_y - максимальное случайное отклонение по оси Y.
    """
    array = rect_regular(nx, ny, dx, dy)
    shift_x = np.random.uniform(-max_shift_x, max_shift_x, array.shape[0])
    shift_y = np.random.uniform(-max_shift_y, max_shift_y, array.shape[0])
    array[:, 0] += shift_x
    array[:, 1] += shift_y
    return array


def rect_random_symmetry(
    nx: int, ny: int, dx: float, dy: float, max_shift_x: float, max_shift_y: float
) -> npt.NDArray:
    """Создает нерегулярную сетку на основе прямоугольной регулярной, добавляя случайные отклонения.

    Используется симметрия.

    nx - количество элементов по оси X.
    ny - количество элементов по оси Y.
    dx - шаг по оси X.
    dy - шаг по оси Y.
    max_shift_x - максимальное случайное отклонение по оси X.
    max_shift_y - максимальное случайное отклонение по оси Y.
    """
    x = np.arange(nx // 2) * dx - (nx - 1) * dx / 2
    y = np.arange(ny // 2) * dy - (ny - 1) * dy / 2

    q1 = np.array([(x_i, y_i) for x_i in x for y_i in y])
    shift_x = np.random.uniform(-max_shift_x, max_shift_x, q1.shape[0])
    shift_y = np.random.uniform(-max_shift_y, max_shift_y, q1.shape[0])

    q1[:, 0] += shift_x
    q1[:, 1] += shift_y

    return create_symmetry(q1)


def rect_random_symmetry_with_gap(
    nx: int,
    ny: int,
    dx: float,
    dy: float,
    size_x: float,
    size_y: float,
    max_shift_x: float,
    max_shift_y: float,
    min_gap_x: float,
    min_gap_y: float,
) -> npt.NDArray:
    """Создает нерегулярную сетку на основе прямоугольной регулярной, добавляя случайные сдвиги.

    Используется симметрия.
    Используется коррекция координат слишком близко расположенных элементов.

    nx - количество элементов по оси X.
    ny - количество элементов по оси Y.
    dx - шаг по оси X.
    dy - шаг по оси Y.
    size_x - размер апертуры по оси X.
    size_y - размер апертуры по оси Y.
    max_shift_x - максимальное случайное отклонение по оси X.
    max_shift_y - максимальное случайное отклонение по оси Y.
    min_gap_x - минимально допустимое расстояние между элементами по оси X.
    min_gap_y - минимально допустимое расстояние между элементами по оси Y.
    """
    x = np.arange(nx // 2) * dx - (nx - 1) * dx / 2
    y = np.arange(ny // 2) * dy - (ny - 1) * dy / 2

    q1 = np.array([(x_i, y_i) for x_i in x for y_i in y])
    shift_x = np.random.uniform(-max_shift_x, max_shift_x, q1.shape[0])
    shift_y = np.random.uniform(-max_shift_y, max_shift_y, q1.shape[0])

    q1[:, 0] += shift_x
    q1[:, 1] += shift_y

    _correct_position_rect(q1, -size_x / 2, 0, -size_y / 2, 0)
    _correct_min_dist(
        q1,
        min_gap_x,
        min_gap_y,
        -size_x / 2 + min_gap_x / 2,
        -min_gap_x / 2,
        -size_y / 2 + min_gap_y / 2,
        -min_gap_y / 2,
    )
    return create_symmetry(q1)


def random_symmetry_with_gap_with_initial(
    aperture: ApertureBase,
    q1: npt.NDArray,
    max_shift_x: float,
    max_shift_y: float,
    min_gap_x: float,
    min_gap_y: float,
) -> npt.NDArray:
    """Создает сетку на основе заданного расположения излучателей в одной четверти,
    добавляя случайные сдвиги.

    Используется симметрия.
    Используется коррекция координат слишком близко расположенных элементов.

    aperture - экземпляр класса ApertureBase, описывающий форму апертуры
    max_shift_x - максимальное случайное отклонение по оси X.
    max_shift_y - максимальное случайное отклонение по оси Y.
    min_gap_x - минимально допустимое расстояние между элементами по оси X.
    min_gap_y - минимально допустимое расстояние между элементами по оси Y.
    """
    shift_x = np.random.uniform(-max_shift_x, max_shift_x, q1.shape[0])
    shift_y = np.random.uniform(-max_shift_y, max_shift_y, q1.shape[0])

    q1[:, 0] += shift_x
    q1[:, 1] += shift_y
    _correct_element_positions(
        aperture,
        q1[:, 0],
        q1[:, 1],
        aperture.xmin,
        -min_gap_x / 2,
        aperture.ymin,
        -min_gap_y / 2,
        min_gap_x,
        min_gap_y,
    )
    return create_symmetry(q1)


def random_symmetry_with_gap_with_initial_single(
    aperture: ApertureBase,
    q1: npt.NDArray,
    max_shift_x: float,
    max_shift_y: float,
    min_gap_x: float,
    min_gap_y: float,
) -> npt.NDArray:
    """Создает сетку на основе заданного расположения излучателей в одной четверти,
    добавляя случайный сдвиг к случайному элементу.

    Используется симметрия.
    Используется коррекция координат слишком близко расположенных элементов.

    aperture - экземпляр класса ApertureBase, описывающий форму апертуры
    max_shift_x - максимальное случайное отклонение по оси X.
    max_shift_y - максимальное случайное отклонение по оси Y.
    min_gap_x - минимально допустимое расстояние между элементами по оси X.
    min_gap_y - минимально допустимое расстояние между элементами по оси Y.
    """
    n = np.random.randint(0, q1.shape[0])
    shift_x = np.random.uniform(-max_shift_x, max_shift_x)
    shift_y = np.random.uniform(-max_shift_y, max_shift_y)

    q1[n, 0] += shift_x
    q1[n, 1] += shift_y

    _correct_element_positions(
        aperture,
        q1[:, 0],
        q1[:, 1],
        aperture.xmin,
        -min_gap_x / 2,
        aperture.ymin,
        -min_gap_y / 2,
        min_gap_x,
        min_gap_y,
    )
    return create_symmetry(q1)


def random_symmetry_with_gap_with_initial_random_count(
    aperture: ApertureBase,
    q1: npt.NDArray,
    max_shift_x: float,
    max_shift_y: float,
    min_gap_x: float,
    min_gap_y: float,
) -> npt.NDArray:
    """Создает сетку на основе заданного расположения излучателей в одной четверти,
    добавляя случайный сдвиг к случайному количеству элементов.

    Используется симметрия.
    Используется коррекция координат слишком близко расположенных элементов.

    aperture - экземпляр класса ApertureBase, описывающий форму апертуры
    q1 - первоначальное расположение излучателей в одной четверти.
    max_shift_x - максимальное случайное отклонение по оси X.
    max_shift_y - максимальное случайное отклонение по оси Y.
    min_gap_x - минимально допустимое расстояние между элементами по оси X.
    min_gap_y - минимально допустимое расстояние между элементами по оси Y.
    """
    count = np.random.randint(1, q1.shape[0] + 1)
    not_shifted_elements = np.random.choice(q1.shape[0], count)
    shift_x = np.random.uniform(-max_shift_x, max_shift_x, q1.shape[0])
    shift_y = np.random.uniform(-max_shift_y, max_shift_y, q1.shape[0])

    shift_x[not_shifted_elements] = 0
    shift_y[not_shifted_elements] = 0

    q1[:, 0] += shift_x
    q1[:, 1] += shift_y

    _correct_element_positions(
        aperture,
        q1[:, 0],
        q1[:, 1],
        aperture.xmin,
        -min_gap_x / 2,
        aperture.ymin,
        -min_gap_y / 2,
        min_gap_x,
        min_gap_y,
    )
    return create_symmetry(q1)


def random_with_gap_with_initial_random_count(
    aperture: ApertureBase,
    coord: npt.NDArray,
    max_shift_x: float,
    max_shift_y: float,
    min_gap_x: float,
    min_gap_y: float,
) -> npt.NDArray:
    """Создает сетку на основе заданного расположения излучателей,
    добавляя случайный сдвиг к случайному количеству элементов.

    Не используется симметрия.
    Используется коррекция координат слишком близко расположенных элементов.

    aperture - экземпляр класса ApertureBase, описывающий форму апертуры
    coord - первоначальное расположение излучателей.
    max_shift_x - максимальное случайное отклонение по оси X.
    max_shift_y - максимальное случайное отклонение по оси Y.
    min_gap_x - минимально допустимое расстояние между элементами по оси X.
    min_gap_y - минимально допустимое расстояние между элементами по оси Y.
    """
    count = np.random.randint(1, coord.shape[0] + 1)
    not_shifted_elements = np.random.choice(coord.shape[0], count)
    shift_x = np.random.uniform(-max_shift_x, max_shift_x, coord.shape[0])
    shift_y = np.random.uniform(-max_shift_y, max_shift_y, coord.shape[0])

    shift_x[not_shifted_elements] = 0
    shift_y[not_shifted_elements] = 0

    coord[:, 0] += shift_x
    coord[:, 1] += shift_y

    _correct_element_positions(
        aperture,
        coord[:, 0],
        coord[:, 1],
        aperture.xmin,
        aperture.xmax,
        aperture.ymin,
        aperture.ymax,
        min_gap_x,
        min_gap_y,
    )
    return coord


def random_symmetry_size(
    count: int, size_x: float, size_y: float, gap_x: float = 0, gap_y: float = 0
) -> npt.NDArray:
    """Создает случайную сетку.

    Используется симметрия.
    Используется коррекция координат слишком близко расположенных элементов.

    count - количество излучателей.
    size_x - размер апертуры по оси X.
    size_y - размер апертуры по оси Y.
    gap_x - минимально допустимое расстояние между элементами по оси X.
    gap_y - минимально допустимое расстояние между элементами по оси Y.
    """
    x_min = -size_x / 2 + gap_x / 2
    x_max = -gap_x / 2
    y_min = -size_y / 2 + gap_y / 2
    y_max = -gap_y / 2

    q_count = count // 4

    x = np.random.uniform(x_min, x_max, q_count)
    y = np.random.uniform(y_min, y_max, q_count)
    q1 = np.column_stack((x, y))
    _correct_min_dist(
        q1,
        gap_x,
        gap_y,
        x_min,
        x_max,
        y_min,
        y_max,
    )
    return create_symmetry(q1)


def load_from_tsv(filename: str) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray]:
    """Загрузить сетку из файла .tsv.

    filename - имя файла для загрузки.
    """
    x, y, mag, phase_deg = np.loadtxt(filename, unpack=True, usecols=(1, 2, 4, 5))
    return (np.column_stack((x, y)), mag, phase_deg)


def _correct_position_rect(
    coord: npt.NDArray,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
):
    """Коррекция координат излучателей, которые не попали в заданную прямоугольную область."""
    for n in range(coord.shape[0]):
        changed = False
        x, y = coord[n]
        if x < x_min:
            x = x_min
            changed = True
        if x > x_max:
            x = x_max
            changed = True
        if y < y_min:
            y = y_min
            changed = True
        if y > y_max:
            y = y_max
            changed = True

        if changed:
            coord[n] = (x, y)


def _correct_min_dist(
    coord: npt.NDArray,
    min_gap_x: float,
    min_gap_y: float,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
):
    """Коррекция координат слишком близко расположенных элементов.
    Такие элементы передвигаются в случайное место внутри заданной области."""
    finished = False
    while not finished:
        finished = True
        for n in range(coord.shape[0]):
            if not finished:
                break

            x1, y1 = coord[n]
            if abs(x1) < min_gap_x / 2:
                coord[n][0] = np.random.uniform(x_min, x_max)
                finished = False
                break

            if abs(y1) < min_gap_y / 2:
                coord[n][1] = np.random.uniform(y_min, y_max)
                finished = False
                break

            if x1 < x_min:
                coord[n][0] = np.random.uniform(x_min, x_max)
                finished = False
                break

            if y1 < y_min:
                coord[n][1] = np.random.uniform(y_min, y_max)
                finished = False
                break

            for m in range(n + 1, coord.shape[0]):
                x2, y2 = coord[m]
                if abs(x1 - x2) < min_gap_x and abs(y1 - y2) < min_gap_y:
                    # print(f"Координаты элементов {n} и {m} слишком близки. Коррекция.")
                    coord[n] = (
                        np.random.uniform(x_min, x_max),
                        np.random.uniform(y_min, y_max),
                    )
                    finished = False
                    break


def _check_dist(
    index: int,
    x_all: npt.NDArray,
    y_all: npt.NDArray,
    min_gap_x: float,
    min_gap_y: float,
):
    """Проверка расстояний между элементом с заданным индексом и остальными элементами."""
    x = x_all[index]
    y = y_all[index]
    dist_x = np.abs(x - x_all) < min_gap_x
    dist_y = np.abs(y - y_all) < min_gap_y
    dist = dist_x & dist_y

    # Расстояние между самим собой игнорируем
    dist[index] = False
    return not np.any(dist)


def _check_boundary_dist(
    x: float,
    y: float,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
):
    """Проверка того, что излучатели умещаются в заданные прямоугольные пределы.
    Используется, например, для того, чтобы проверить, что излучатели не оказались
    слишком близко к центру в симметричной решетке."""
    return x >= x_min and x <= x_max and y >= y_min and y <= y_max


def _correct_element_positions(
    aperture: ApertureBase,
    x_all: npt.NDArray,
    y_all: npt.NDArray,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    min_gap_x: float,
    min_gap_y: float,
):
    """Коррекция положений излучателей в одной четверти с учетом формы апертуры и минимального расстояния между элементами."""
    assert len(x_all) == len(y_all)
    count = len(x_all)

    for n in range(count):
        x = x_all[n]
        y = y_all[n]
        while not (
            aperture.check_coord(x, y)
            and _check_boundary_dist(x, y, x_min, x_max, y_min, y_max)
            and _check_dist(n, x_all, y_all, min_gap_x, min_gap_y)
        ):
            x = np.random.uniform(x_min, x_max)
            y = np.random.uniform(y_min, y_max)
            x_all[n] = x
            y_all[n] = y


def random_symmetry_with_gap(
    aperture: ApertureBase,
    count: int,
    min_gap_x: float,
    min_gap_y: float,
) -> npt.NDArray:
    # Количество элементов в одной четверти
    q_count = count // 4

    # Интервал случайных координат в одной четверти
    x_min_q1 = aperture.xmin
    x_max_q1 = -min_gap_x / 2
    y_min_q1 = aperture.ymin
    y_max_q1 = -min_gap_y / 2

    x_all = np.random.uniform(x_min_q1, x_max_q1, q_count)
    y_all = np.random.uniform(y_min_q1, y_max_q1, q_count)
    _correct_element_positions(
        aperture,
        x_all,
        y_all,
        x_min_q1,
        x_max_q1,
        y_min_q1,
        y_max_q1,
        min_gap_x,
        min_gap_y,
    )
    q1 = np.column_stack((x_all, y_all))
    return create_symmetry(q1)


def random_with_gap(
    aperture: ApertureBase,
    count: int,
    min_gap_x: float,
    min_gap_y: float,
) -> npt.NDArray:
    # Интервал случайных координат
    x_min = aperture.xmin
    x_max = aperture.xmax
    y_min = aperture.ymin
    y_max = aperture.ymax

    x_all = np.random.uniform(x_min, x_max, count)
    y_all = np.random.uniform(y_min, y_max, count)
    _correct_element_positions(
        aperture, x_all, y_all, x_min, x_max, y_min, y_max, min_gap_x, min_gap_y
    )
    return np.column_stack((x_all, y_all))
