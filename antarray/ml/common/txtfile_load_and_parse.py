"""Строгое чтение FWM-таблиц и геометрии из имён файлов."""

from pathlib import Path
import re

import numpy as np
import pandas as pd


def parse_txtfile(filepath):
    """Читает theta, phi, Realized Gain; повреждённые строки не отбрасываются молча."""
    path = Path(filepath)
    try:
        df = pd.read_csv(
            path, sep=r'\s+', skiprows=2, usecols=[0, 1, 2],
            names=['theta_deg', 'phi_deg', 'gain_dbi'], engine='python', dtype=float,
        )
    except (ValueError, pd.errors.ParserError) as error:
        raise ValueError(f"Некорректный FWM-экспорт: {path}") from error
    if df.empty or not np.isfinite(df.to_numpy()).all():
        raise ValueError(f"Пустой или повреждённый FWM-экспорт: {path}")
    return df


def extract_coord_from_filename(filename):
    pattern = r'^(\d+\.?\d*)\.txt$'  # pattern для названий имен файлов ('целое или дробное число, которое может нач-ся с нулей.txt')
    match = re.search(pattern, Path(filename).name)
    if not match:
        raise ValueError(f'Не удалось выполнить парсинг имени txt-файла: {filename}')
    return float(match.group(1))  # Извлекает содержимое первых скобок из pattern


def extract_data_from_filename_round1el(filename):
    """Парсит имя файла, возвращает delta_x, delta_y, phi_cut.
    Ожидаемый формат имени: AA_BB_CCC.txt
    Координаты могут быть целыми или дробными, со знаком минус.
    Примеры: 00_05_090.txt, -12.6_33.4_000.txt
    """
    pattern = r'^(-?\d+(?:\.\d+)?)_(-?\d+(?:\.\d+)?)_(\d{3})\.txt$'
    match = re.search(pattern, Path(filename).name)
    if not match:
        raise ValueError(f'Не удалось выполнить парсинг имени txt-файла '
                         f'RoundAperture1el: {filename}')

    delta_x = float(match.group(1))
    delta_y = float(match.group(2))
    phi_cut = int(match.group(3))
    return delta_x, delta_y, phi_cut


def extract_coord_from_filename_round1el(filename):
    """Обратносовместимое имя функции разбора круглого набора."""
    return extract_data_from_filename_round1el(filename)


def extract_data_from_filename_rect2el(filename):
    """Возвращает x1, x_el (зазор между краями), phi_cut, port_number."""
    pattern = r'(\d+(?:\.\d+)?)_(\d+(?:\.\d+)?)_(\d{3})_([12])\.txt'
    match = re.fullmatch(pattern, Path(filename).name)

    if not match:
        raise ValueError(
            f'Не удалось выполнить парсинг имени txt-файла '
            f'RectAperture2el: {filename}'
        )

    x1 = float(match.group(1))
    x_el = float(match.group(2))
    phi_cut = int(match.group(3))
    port_number = int(match.group(4))

    return x1, x_el, phi_cut, port_number
