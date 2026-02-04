from abc import ABCMeta, abstractmethod
import math

import matplotlib.patches as patches


class ApertureBase(metaclass=ABCMeta):
    @abstractmethod
    def plot(self, axes): ...

    @abstractmethod
    def check_coord(self, x: float, y: float) -> bool: ...

    @property
    @abstractmethod
    def xmin(self) -> float: ...

    @property
    @abstractmethod
    def xmax(self) -> float: ...

    @property
    @abstractmethod
    def ymin(self) -> float: ...

    @property
    @abstractmethod
    def ymax(self) -> float: ...


class RoundAperture(ApertureBase):
    def __init__(self, diameter_m: float) -> None:
        self._diameter_m = diameter_m
        self._xmin = -diameter_m / 2
        self._xmax = diameter_m / 2
        self._ymin = -diameter_m / 2
        self._ymax = diameter_m / 2

    def plot(self, axes):
        patch = patches.Circle(
            (0.0, 0.0),
            self._diameter_m / 2,
            edgecolor="black",
            linewidth=1,
            linestyle="--",
            fill=False,
        )
        axes.add_patch(patch)

    @property
    def xmin(self) -> float:
        return self._xmin

    @property
    def xmax(self) -> float:
        return self._xmax

    @property
    def ymin(self) -> float:
        return self._ymin

    @property
    def ymax(self) -> float:
        return self._ymax

    @property
    def diameter(self) -> float:
        return self._diameter_m

    def check_coord(self, x: float, y: float) -> bool:
        return math.hypot(x, y) <= self._diameter_m / 2


class RectAperture(ApertureBase):
    def __init__(self, size_x_m: float, size_y_m: float) -> None:
        self._size_x_m = size_x_m
        self._size_y_m = size_y_m
        self._xmin = -size_x_m / 2
        self._xmax = size_x_m / 2
        self._ymin = -size_y_m / 2
        self._ymax = size_y_m / 2

    def plot(self, axes):
        patch = patches.Rectangle(
            (-self._size_x_m / 2, -self._size_y_m / 2),
            self._size_x_m,
            self._size_y_m,
            edgecolor="black",
            linewidth=1,
            linestyle="--",
            fill=False,
        )
        axes.add_patch(patch)

    @property
    def xmin(self) -> float:
        return self._xmin

    @property
    def xmax(self) -> float:
        return self._xmax

    @property
    def ymin(self) -> float:
        return self._ymin

    @property
    def ymax(self) -> float:
        return self._ymax

    @property
    def size_x(self) -> float:
        return self._size_x_m

    @property
    def size_y(self) -> float:
        return self._size_y_m

    def check_coord(self, x: float, y: float) -> bool:
        return (
            x >= self._xmin and x <= self._xmax and y >= self._ymin and y <= self._ymax
        )
