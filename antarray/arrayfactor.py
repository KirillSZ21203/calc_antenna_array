#!/usr/bin/python
# -*- coding: utf-8 -*-
"""
Версия 1.3 (19.08.2025)
    * Добавление type hints.
    * Фазы излучателей рассчитываются вне класса ArrayFactor.

Версия 1.2.2 (28.10.2024)
    * Переписывание устаревшего кода.

Версия 1.2.1 (08.02.2019)
    * Форматирование кода.

Версия 1.2 (22.01.2016)
    * Исправление ошибок.

Версия 1.1 (13.01.2016)
    * Добавлен метод getPhase.

Версия 1.2 (14.01.2016)
    * ArrayFactor разделен на несколько классов.
"""

__version__ = "1.3"


from collections.abc import Iterable

import numpy as np
from numpy.typing import NDArray
from scipy.constants import c


class PhaseCalculator:
    """Класс для расчета фаз в излучателях при сканировании."""

    def __init__(self, x: Iterable, y: Iterable, freq: float):
        self.x = np.array(x)
        self.y = np.array(y)
        self.freq = freq

    def getPhase(self, phi_0_deg: float, theta_0_deg: float) -> NDArray:
        """
        Возвращает фазу элементов в радианах.
        phi, theta - направление фазирования решетки (в градусах)
        """
        k = 2.0 * np.pi * self.freq / c
        phi_0_rad = np.radians(phi_0_deg)
        theta_0_rad = np.radians(theta_0_deg)

        phases_rad = (
            -k
            * (self.x * np.cos(phi_0_rad) + self.y * np.sin(phi_0_rad))
            * np.sin(theta_0_rad)
        )
        return phases_rad


class ArrayFactor:
    """Базовый класс для расчета ДН."""

    def __init__(self, x: Iterable, y: Iterable, freq: float, A0: Iterable):
        self.x = np.array(x)
        self.y = np.array(y)
        self.freq = freq
        self.A0 = np.array(A0)

    def getNormFactor(self):
        """Возвращает число, на которое будет нормироваться поле в
        дальней зоне."""
        return np.sum(self.A0)

    def _get_a(self, phi, theta):
        """
        Расчет проекции расстояния на ось, задаваемую (phi, theta).
        Углы задаются в градусах.
        """
        R = np.sqrt(self.x**2 + self.y**2)
        alpha = np.radians(phi) - np.arctan2(self.y, self.x)
        R1 = R * np.cos(alpha)
        a = R1 * np.sin(np.radians(theta))
        return a

    def getFactor(self, phi_deg: float, theta_deg: float, phases_rad: NDArray):
        """
        Возвращает значение множителя решетки в направлении
        phi_deg, theta_deg - угол наблюдения (в градусах)
        phases_rad - фазы излучателей (в радианах)
        """
        k = 2.0 * np.pi * self.freq / c

        # Для расчета направления phi, theta
        a = self._get_a(phi_deg, theta_deg)

        # АФР
        A = self.A0 * np.exp(1j * phases_rad)

        # На что нормировать поле в дальней зоне
        norm = self.getNormFactor()

        f = np.sum(A * np.exp(1j * k * a)) / norm
        F0 = np.abs(f) ** 2

        return F0
