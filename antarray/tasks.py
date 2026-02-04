from abc import ABCMeta, abstractmethod
import os
from typing import Any, Dict

import numpy as np
from numpy.typing import NDArray

from . import arraygrid
from .actions import main_plot_array, main_uv_2d, main_theta_phi_2d, main_theta_phi_1d, main_write_coord_to_file
from .apertures import ApertureBase, RectAperture, RoundAperture
from .data import CalcResults
from .tools import calc_phases


class TOMLError(Exception): ...


class TaskBase(metaclass=ABCMeta):
    @abstractmethod
    def run(self, results: CalcResults) -> None: ...

    @property
    @abstractmethod
    def name(self) -> str: ...

    def print_elements(self, coord: NDArray, mag: NDArray, phases_deg: NDArray):
        coord_x = coord[:, 0]
        coord_y = coord[:, 1]
        print("    N        x, м        y, м         Ампл.         Фаза, град")
        for n, (x, y, A, phase) in enumerate(zip(coord_x, coord_y, mag, phases_deg)):
            print(f"    {n:<8d}{x:< 13.5f}{y:< 13.5f}{A:<13.5f}{phase:< 13.5f}")


class TaskPlotArray(TaskBase):
    def __init__(
        self,
        coord: NDArray,
        aperture: ApertureBase,
        element_sx: float,
        element_sy: float,
    ) -> None:
        self.coord = coord
        self.aperture = aperture
        self.element_sx = element_sx
        self.element_sy = element_sy

    def run(self, results: CalcResults):
        main_plot_array(self.coord, self.aperture, self.element_sx, self.element_sy)
        results.show_graph = True

    @property
    def name(self) -> str:
        return "Отображение апертуры антенной решетки"


class TaskSaveTSV(TaskBase):
    def __init__(self, coord: NDArray, freq: float, mag: NDArray, phases_deg: NDArray, tsv_fname_out: str) -> None:
        self.coord = coord
        self.freq = freq
        self.mag = mag
        self.phases_deg = phases_deg
        self.tsv_fname_out = tsv_fname_out

    def run(self, results: CalcResults):
        print(f"    Сохранение в файл {self.tsv_fname_out}")
        self.print_elements(self.coord, self.mag, self.phases_deg)
        main_write_coord_to_file(self.tsv_fname_out, self.coord, self.freq, self.mag, self.phases_deg)

    @property
    def name(self) -> str:
        return "Сохранение координат излучателей и параметров возбуждения в файл tsv"


class TaskUV2D(TaskBase):
    def __init__(
        self,
        coord: NDArray,
        freq: float,
        mag: NDArray,
        phases_deg: NDArray,
        step_u: float,
        step_v: float,
    ) -> None:
        self.coord = coord
        self.freq = freq
        self.mag = mag
        self.phases_deg = phases_deg
        self.step_u = step_u
        self.step_v = step_v

    def run(self, results: CalcResults):
        self.print_elements(self.coord, self.mag, self.phases_deg)

        main_uv_2d(
            results,
            self.coord,
            self.freq,
            self.step_u,
            self.step_v,
            self.mag,
            self.phases_deg,
        )
        results.show_graph = True

    @property
    def name(self) -> str:
        return "Обработка ДН в системе координат u-v"


class TaskThetaPhi2D(TaskBase):
    def __init__(
        self,
        coord: NDArray,
        freq: float,
        mag: NDArray,
        phases_deg: NDArray,
        theta_min: float,
        theta_max: float,
        theta_step: float,
        phi_min: float,
        phi_max: float,
        phi_step: float,
        fname_out: str | None,
    ) -> None:
        self.coord = coord
        self.freq = freq
        self.mag = mag
        self.phases_deg = phases_deg
        self.theta_min = theta_min
        self.theta_max = theta_max
        self.theta_step = theta_step
        self.phi_min = phi_min
        self.phi_max = phi_max
        self.phi_step = phi_step
        self.fname_out = fname_out

    def run(self, results: CalcResults):
        if self.fname_out:
            print(f"    Результат сохраняется в файл: {self.fname_out}")
        self.print_elements(self.coord, self.mag, self.phases_deg)

        main_theta_phi_2d(
            results,
            self.coord,
            self.freq,
            self.theta_min,
            self.theta_max,
            self.phi_min,
            self.phi_max,
            self.theta_step,
            self.phi_step,
            self.mag,
            self.phases_deg,
            self.fname_out,
        )
        results.show_graph = True

    @property
    def name(self) -> str:
        return "Обработка ДН в системе координат theta - phi"


class TaskThetaPhi1D(TaskBase):
    def __init__(
        self,
        coord: NDArray,
        freq: float,
        mag: NDArray,
        phases_deg: NDArray,
        phi: float,
        theta_step: float,
        fname_out: str | None,
    ) -> None:
        self.coord = coord
        self.freq = freq
        self.mag = mag
        self.phases_deg = phases_deg
        self.phi = phi
        self.theta_step = theta_step
        self.fname_out = fname_out

    def run(self, results: CalcResults):
        print(f"    Строится сечение в плоскости phi = {self.phi} град.")
        print(f"    Шаг по углу theta = {self.theta_step} град.")

        if self.fname_out:
            print(f"    Результат сохраняется в файл: {self.fname_out}")
        self.print_elements(self.coord, self.mag, self.phases_deg)

        main_theta_phi_1d(
            results,
            self.coord,
            self.freq,
            self.phi,
            self.theta_step,
            self.mag,
            self.phases_deg,
            self.fname_out,
        )
        results.show_graph = True

    @property
    def name(self) -> str:
        return "Отображение сечения ДН в системе координат theta - phi"


class Tasks:
    SECTION_GENERAL = "general"
    SECTION_TASKS = "tasks"

    # General
    TASK_NAME = "task"
    PARAM_FREQUENCY = "frequency"
    PARAM_COORD_X = "coord_x"
    PARAM_COORD_Y = "coord_y"
    PARAM_MAGNITUDES = "mag"
    PARAM_MAGNITUDES_TSV = "mag_tsv"
    PARAM_PHASES = "phases"
    PARAM_PHASES_TSV = "phases_tsv"
    PARAM_GEOMETRY_TSV = "coord_tsv"
    PARAM_TASKS = "tasks"
    PARAM_SCAN_PHI = "scan_phi"
    PARAM_SCAN_THETA = "scan_theta"

    # Task "plot_array"
    TASK_PLOT_ARRAY_NAME = "plot_array"
    TASK_PLOT_ARRAY_ELEMENT_SX = "element_sx"
    TASK_PLOT_ARRAY_ELEMENT_SY = "element_sy"
    TASK_PLOT_ARRAY_SHAPE = "shape"
    TASK_PLOT_ARRAY_DIAMETER = "diameter"
    TASK_PLOT_ARRAY_RECT_SX = "rect_sx"
    TASK_PLOT_ARRAY_RECT_SY = "rect_sy"
    APERTURE_SHAPE_ROUND = "round"
    APERTURE_SHAPE_RECT = "rect"

    # Task "uv_2d"
    TASK_UV_2D_NAME = "uv_2d"
    TASK_UV_2D_STEP_U = "step_u"
    TASK_UV_2D_STEP_V = "step_v"

    # Task "theta_phi_1d"
    TASK_THETA_PHI_1D_NAME = "theta_phi_1d"
    TASK_THETA_PHI_1D_PHI = "phi"
    TASK_THETA_PHI_1D_THETA_STEP = "theta_step"
    TASK_THETA_PHI_1D_FNAME_OUT = "fname_out"

    # Task "theta_phi_2d"
    TASK_THETA_PHI_2D_NAME = "theta_phi_2d"
    TASK_THETA_PHI_2D_THETA_MIN = "theta_min"
    TASK_THETA_PHI_2D_THETA_MAX = "theta_max"
    TASK_THETA_PHI_2D_THETA_STEP = "theta_step"
    TASK_THETA_PHI_2D_PHI_MIN = "phi_min"
    TASK_THETA_PHI_2D_PHI_MAX = "phi_max"
    TASK_THETA_PHI_2D_PHI_STEP = "phi_step"
    TASK_THETA_PHI_2D_FNAME_OUT = "fname_out"

    # Task "save_coord"
    TASK_SAVE_TSV_NAME = "save_tsv"
    TASK_SAVE_COORD_TSV_OUT = "tsv_out"

    def __init__(self, toml_dict: Dict[str, Any], workdir: str) -> None:
        self._toml_dict = toml_dict
        self._workdir = workdir

        if self.SECTION_GENERAL not in self._toml_dict:
            raise TOMLError(f'Отсутствует раздел "{self.SECTION_GENERAL}"')

        if self.SECTION_TASKS not in self._toml_dict:
            raise TOMLError(f'Отсутствует раздел "{self.SECTION_TASKS}"')

        self._section_general: dict[str, Any] = self._toml_dict[self.SECTION_GENERAL]
        self._section_tasks: list[Dict[str, Any]] = self._toml_dict[self.SECTION_TASKS]

        self._coord: NDArray | None = None
        self._magnitudes_general: NDArray | None = None
        self._phases_general: NDArray | None = None

        self._tasks: list[TaskBase] = []

    def _get_value(self, subdict: dict[str, Any], key: str) -> Any:
        if key not in subdict:
            raise TOMLError(f"Отсутствует обязательный параметр: {key}")
        return subdict[key]

    @property
    def frequency(self) -> float:
        if self.PARAM_FREQUENCY not in self._section_general:
            raise TOMLError(f"Отсутствует параметр {self.PARAM_FREQUENCY}")

        return self._section_general[self.PARAM_FREQUENCY]

    def _get_coord_xy(self):
        try:
            x = np.array(self._section_general[self.PARAM_COORD_X])
            y = np.array(self._section_general[self.PARAM_COORD_Y])
            return np.column_stack((x, y))
        except ValueError:
            raise TOMLError("Ошибка задания геометрии расположения излучателей")

    @property
    def coord(self) -> NDArray:
        if self._coord is not None:
            return self._coord

        print("Чтение координат излучателя")
        if self.PARAM_GEOMETRY_TSV in self._section_general:
            if (
                self.PARAM_COORD_X in self._section_general
                or self.PARAM_COORD_Y in self._section_general
            ):
                raise TOMLError(
                    "Неоднозначное задание геометрии расположения излучателей"
                )

            tsv_fname = os.path.join(
                self._workdir, self._section_general[self.PARAM_GEOMETRY_TSV]
            )
            self._coord = arraygrid.load_from_tsv(tsv_fname)[0]
        elif (
            self.PARAM_COORD_X in self._section_general
            and self.PARAM_COORD_Y in self._section_general
        ):
            self._coord = self._get_coord_xy()
        else:
            raise TOMLError("Не задана геометрия расположения излучателей")

        return self._coord

    @property
    def elements_count(self):
        return self.coord.shape[0]

    def _get_mag_from_param(self, mag_section: Dict[str, Any]) -> NDArray:
        """Получение массива амплитуд из файла TOML"""
        if self.PARAM_MAGNITUDES_TSV in mag_section:
            raise TOMLError("Неоднозначное задание амплитуд")

        mag_list = mag_section.get(self.PARAM_MAGNITUDES)
        if len(mag_list) != self.elements_count:
            raise TOMLError("Неправильная длина массива амплитуд")

        try:
            return np.array(mag_list)
        except ValueError:
            raise TOMLError("Ошибка задания амплитуд")

    def _get_phases_from_array(self, phase_section: Dict[str, Any]):
        """Получение массива фаз из файла TOML"""
        if self.PARAM_PHASES_TSV in phase_section:
            raise TOMLError("Неоднозначное задание фаз")

        phase_list = phase_section.get(self.PARAM_PHASES)
        if len(phase_list) != self.elements_count:
            raise TOMLError("Неправильная длина массива фаз")

        try:
            return np.array(phase_list)
        except ValueError:
            raise TOMLError("Ошибка задания фаз")

    def _get_magnitudes_from_section(self, section_dict: dict[str, Any] | None) -> NDArray | None:
        mag = None
        if section_dict is not None:
            if self.PARAM_MAGNITUDES in section_dict:
                mag = self._get_mag_from_param(section_dict)
            elif self.PARAM_MAGNITUDES_TSV in section_dict:
                tsv_fname = os.path.join(self._workdir, section_dict[self.PARAM_MAGNITUDES_TSV])
                mag = arraygrid.load_from_tsv(tsv_fname)[1]

        return mag

    def _get_phases_scan(self, section_dict: dict[str, Any] | None, coord: NDArray, freq: float) -> NDArray | None:
        phases_deg = None
        if section_dict is not None:
            coord_x = coord[:, 0]
            coord_y = coord[:, 1]
            phi_scan_deg = self._get_value(section_dict, self.PARAM_SCAN_PHI)
            theta_scan_deg = self._get_value(section_dict, self.PARAM_SCAN_THETA)
            phases_deg = np.rad2deg(calc_phases(coord_x, coord_y, freq, theta_scan_deg, phi_scan_deg))
            print(f"    Отклонение луча: theta = {theta_scan_deg:.5f} град.    phi = {phi_scan_deg:.5f} град.")
        return phases_deg

    def _get_phases_from_section(self, section_dict: dict[str, Any] | None) -> NDArray | None:
        phases = None

        if section_dict is not None:
            if self.PARAM_PHASES in section_dict:
                phases = self._get_phases_from_array(section_dict)
            elif self.PARAM_PHASES_TSV in section_dict:
                tsv_fname = os.path.join(self._workdir, section_dict[self.PARAM_PHASES_TSV])
                phases = arraygrid.load_from_tsv(tsv_fname)[2]
            elif self.PARAM_SCAN_PHI in section_dict and self.PARAM_SCAN_THETA in section_dict:
                phases = self._get_phases_scan(section_dict, self.coord, self.frequency)

        return phases

    @property
    def magnitudes_general(self) -> NDArray | None:
        if self._magnitudes_general is not None:
            return self._magnitudes_general

        print("Чтение амплитуд возбуждения")
        self._magnitudes_general = self._get_magnitudes_from_section(self._section_general)
        if self._magnitudes_general is None:
            self._magnitudes_general = np.ones(self.elements_count)

        return self._magnitudes_general

    @property
    def phases_general(self) -> NDArray | None:
        if self._phases_general is not None:
            return self._phases_general

        print("Чтение фаз возбуждения")
        self._phases_general = self._get_phases_from_section(self._section_general)

        if self._phases_general is None:
            self._phases_general = np.zeros(self.elements_count)

        return self._phases_general

    @property
    def tasks(self) -> list[TaskBase]:
        if not self._tasks:
            print("Поиск задач для расчета")
            self._tasks = self._get_tasks()

        return self._tasks

    def _get_tasks(self) -> list[TaskBase]:
        result: list[TaskBase] = []
        for task_dict in self._section_tasks:
            name = task_dict.get(self.TASK_NAME)
            print(f"    Обнаружена задача: {name}")
            if name is None:
                print("    [W] Обнаружена задача без имени")
                continue
            elif name == self.TASK_PLOT_ARRAY_NAME:
                task = self._get_plot_array_task(task_dict)
                result.append(task)
            elif name == self.TASK_UV_2D_NAME:
                task = self._get_uv_2d_task(task_dict)
                result.append(task)
            elif name == self.TASK_THETA_PHI_2D_NAME:
                task = self._get_theta_phi_2d_task(task_dict)
                result.append(task)
            elif name == self.TASK_THETA_PHI_1D_NAME:
                task = self._get_theta_phi_1d_task(task_dict)
                result.append(task)
            elif name == self.TASK_SAVE_TSV_NAME:
                task = self._get_task_save_tsv(task_dict)
                result.append(task)
        return result

    def _get_aperture(self, task_dict: dict[str, Any]) -> ApertureBase:
        shape: str = self._get_value(task_dict, self.TASK_PLOT_ARRAY_SHAPE)
        if shape == self.APERTURE_SHAPE_ROUND:
            diameter = self._get_value(task_dict, self.TASK_PLOT_ARRAY_DIAMETER)
            return RoundAperture(diameter)
        if shape == self.APERTURE_SHAPE_RECT:
            sx = self._get_value(task_dict, self.TASK_PLOT_ARRAY_RECT_SX)
            sy = self._get_value(task_dict, self.TASK_PLOT_ARRAY_RECT_SY)
            return RectAperture(sx, sy)
        else:
            raise TOMLError(f"Неизвестная форма апертуры: {shape}")

    def _get_magnitudes(self, task_dict: dict[str, Any]) -> NDArray | None:
        mag_from_task = self._get_magnitudes_from_section(task_dict)
        return mag_from_task if mag_from_task is not None else self.magnitudes_general

    def _get_phases_deg(self, task_dict: dict[str, Any]) -> NDArray | None:
        phases_from_task = self._get_phases_from_section(task_dict)
        return phases_from_task if phases_from_task is not None else self.phases_general

    def _get_plot_array_task(self, task_dict: dict[str, Any]) -> TaskPlotArray:
        coord = self.coord
        aperture = self._get_aperture(task_dict)
        element_sx = self._get_value(task_dict, self.TASK_PLOT_ARRAY_ELEMENT_SX)
        element_sy = self._get_value(task_dict, self.TASK_PLOT_ARRAY_ELEMENT_SY)
        return TaskPlotArray(coord, aperture, element_sx, element_sy)

    def _get_task_save_tsv(self, task_dict: dict[str, Any]) -> TaskSaveTSV:
        coord = self.coord
        freq = self.frequency
        mag = self._get_magnitudes(task_dict)
        phases_deg = self._get_phases_deg(task_dict)
        tsv_fname_out = self._get_value(task_dict, self.TASK_SAVE_COORD_TSV_OUT)
        return TaskSaveTSV(coord, freq, mag, phases_deg, tsv_fname_out)

    def _get_uv_2d_task(self, task_dict: dict[str, Any]) -> TaskUV2D:
        coord = self.coord
        freq = self.frequency
        mag = self._get_magnitudes(task_dict)
        phases_deg = self._get_phases_deg(task_dict)
        step_u = self._get_value(task_dict, self.TASK_UV_2D_STEP_U)
        step_v = self._get_value(task_dict, self.TASK_UV_2D_STEP_V)
        return TaskUV2D(coord, freq, mag, phases_deg, step_u, step_v)

    def _get_theta_phi_2d_task(self, task_dict: dict[str, Any]) -> TaskThetaPhi2D:
        coord = self.coord
        freq = self.frequency
        mag = self._get_magnitudes(task_dict)
        phases_deg = self._get_phases_deg(task_dict)

        theta_min = self._get_value(task_dict, self.TASK_THETA_PHI_2D_THETA_MIN)
        theta_max = self._get_value(task_dict, self.TASK_THETA_PHI_2D_THETA_MAX)
        theta_step = self._get_value(task_dict, self.TASK_THETA_PHI_2D_THETA_STEP)
        phi_min = self._get_value(task_dict, self.TASK_THETA_PHI_2D_PHI_MIN)
        phi_max = self._get_value(task_dict, self.TASK_THETA_PHI_2D_PHI_MAX)
        phi_step = self._get_value(task_dict, self.TASK_THETA_PHI_2D_PHI_STEP)
        fname_out = self._get_value(task_dict, self.TASK_THETA_PHI_2D_FNAME_OUT)

        return TaskThetaPhi2D(
            coord,
            freq,
            mag,
            phases_deg,
            theta_min,
            theta_max,
            theta_step,
            phi_min,
            phi_max,
            phi_step,
            fname_out,
        )

    def _get_theta_phi_1d_task(self, task_dict: dict[str, Any]) -> TaskThetaPhi1D:
        coord = self.coord
        freq = self.frequency
        mag = self._get_magnitudes(task_dict)
        phases_deg = self._get_phases_deg(task_dict)

        theta_step = self._get_value(task_dict, self.TASK_THETA_PHI_1D_THETA_STEP)
        phi = self._get_value(task_dict, self.TASK_THETA_PHI_1D_PHI)
        fname_out = self._get_value(task_dict, self.TASK_THETA_PHI_1D_FNAME_OUT)

        return TaskThetaPhi1D(coord, freq, mag, phases_deg, phi, theta_step, fname_out)
