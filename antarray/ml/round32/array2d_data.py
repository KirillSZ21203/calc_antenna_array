"""Парциальные ДН и суммарные ДН на угловой сетке."""
from dataclasses import replace
from pathlib import Path
import re
import numpy as np
from scipy.constants import c

from antarray.arrayfactor import PhaseCalculator
from antarray.ml.round32.round32_data import parse_round32_name
from antarray.ml.round32.round32_experiment import (
    PROJECT_ROOT, default_settings,
)

SCAN_DIRECTIONS = tuple((theta, phi) for theta in (0, 45) for phi in (0, 45, 90))
PHI_STEP = 1
PHI = np.arange(-90., 91., PHI_STEP)
THETA = np.arange(-90., 91.)
TSV_DIR = PROJECT_ROOT / "antarray/ml/round32/round32_tsv_files"
FWM_DIR = PROJECT_ROOT / "antarray/ml/fwm_exports/Farfield_Export_10GHz_32el_Random/2D_Summary_Patterns"
PARTIAL_PATTERN_FOLDER = "2D_Partial_Patterns"

TRAIN_IDS = tuple(f"seed{i:02d}" for i in (1, 2, 3, 4, 5, 7, 8, 9, 10, 11))
HOLDOUT_IDS = tuple(f"seed{i:02d}" for i in range(12, 15))

MODEL_KIND = "round32_partials_2d_extended_v2"
MODEL_PATH = PROJECT_ROOT / "antarray/ml/models" / f"{MODEL_KIND}.joblib"
SETTINGS = replace(default_settings(), train_ids=TRAIN_IDS, holdout_ids=HOLDOUT_IDS)
FLOOR_DB = -50.0
PORT_HEADER = re.compile(r"\s*Theta\s*\[deg\.\]\s+Phi\s*\[deg\.\]\s+Abs\(Grlz\)\s*\[dBi\s*\]")


def find_port_map_root(fwm_root):
    """Возвращает путь к папке двумерных парциальных ДН в экспортах FWM."""
    folder = fwm_root / PARTIAL_PATTERN_FOLDER
    if folder.is_dir():
        return folder
    raise FileNotFoundError(
        f"Нет двумерных портовых экспортов в {folder}. "
        "Экспортируйте их макросом FarfieldExport_Round32_PartialPattern_2D.bas."
    )


def read_port_map(path, theta=THETA, phi=PHI):
    """Читает Abs(Grlz) одного порта и переносит данные на сетку со знаковым θ."""
    with path.open(encoding="utf-8-sig") as file:
        if not PORT_HEADER.match(file.readline()):
            raise ValueError(f"В первых трёх столбцах нужны Theta, Phi и Abs(Grlz) [dBi]: {path}")
        values = np.loadtxt(file, skiprows=1, usecols=(0, 1, 2), ndmin=2)
    angles = values[:, :2]
    if not np.isfinite(values).all() or not np.allclose(angles, np.rint(angles), rtol=0, atol=1e-7):
        raise ValueError(f"Ожидаются конечное усиление и целые углы с шагом 1°: {path}")
    t, p = np.rint(angles).astype(int).T
    if np.any((t < 0) | (t > 180) | (p < 0) | (p > 360)):
        raise ValueError(f"Нужен сферический экспорт с theta=0...180° и phi=0...360°: {path}")
    # При наличии замыкающей строки phi = 360° используем исходный phi = 0°
    keep = (t <= 90) & (p < 360)
    t, p = t[keep], p[keep]
    if len(np.unique(t * 360 + p)) != len(t):
        raise ValueError(f"Повторяющиеся угловые узлы: {path}")
    source = np.full((91, 360), np.nan)
    source[t, p] = values[keep, 2]
    t_signed = np.asarray(theta, dtype=int)[None, :]
    p_signed = np.asarray(phi, dtype=int)[:, None]
    gain = source[abs(t_signed), (p_signed + 180 * (t_signed < 0)) % 360]
    if np.isnan(gain).any():
        row, col = np.argwhere(np.isnan(gain))[0]
        raise ValueError(f"Нет узла theta={theta[col]:g}°, phi={phi[row]:g}° в {path}")
    return gain


def read_port_gain(config):
    """Собирает двумерные ДН всех портов заданной конфигурации по Abs(Grlz) в дБи."""
    diameter = SETTINGS.aperture_diameter_m * 1e3
    return np.stack([
        read_port_map(config.farfield_dir / f"round32_D{diameter:g}_{config.config_id}_port{port:02d}_2d.txt")
        for port in range(1, SETTINGS.n_elements + 1)
    ])


def normalize_pattern(gain_db):
    """Нормирует каждую ДН к максимуму по обеим угловым осям."""
    return gain_db - gain_db.max(axis=(-2, -1), keepdims=True)


def blend_total_pattern(analytical_db, gpr_db, weight):
    """Смешивает нормированные двумерные ДН в дБ и нормирует результат к 0 дБ."""
    return normalize_pattern(analytical_db + weight * (gpr_db - analytical_db))


def scan_tag(theta_0, phi_0):
    """Проверяет углы фазирования и формирует суффикс имени суммарного TXT."""
    if not 0 <= theta_0 <= 90 or not -90 <= phi_0 <= 90:
        raise ValueError("Углы сканирования должны быть в диапазонах theta_0=0...90°, phi_0=−90...90°")
    return f"scan_theta{theta_0:g}_phi{phi_0:g}"


def _array_phase(xy, theta, phi, theta_0, phi_0, frequency_hz):
    """Вычисляет сумму геометрической фазы и фазы возбуждения в радианах."""
    xy = np.asarray(xy, float)
    t, p = np.meshgrid(np.deg2rad(theta), np.deg2rad(phi))
    u, v = np.sin(t) * np.cos(p), np.sin(t) * np.sin(p)
    phase = (2 * np.pi * frequency_hz / c) * (u[..., None] * xy[:, 0] + v[..., None] * xy[:, 1])
    return phase + PhaseCalculator(*xy.T, frequency_hz).getPhase(phi_0, theta_0)


def analytical_map(xy, theta=THETA, phi=PHI, *, theta_0=0, phi_0=0):
    """Строит нормированную суммарную ДН с множителем мощности cos(θ)."""
    phase = _array_phase(xy, theta, phi, theta_0, phi_0, SETTINGS.frequency_hz)
    power = np.abs(np.exp(1j * phase).mean(axis=-1)) ** 2 * np.clip(np.cos(np.deg2rad(theta)), 0, None)
    db = 10 * np.log10(np.maximum(power, 10 ** (FLOOR_DB / 10)))
    return db - db.max()


def scalar_sum_pattern(gain_dbi, xy, frequency_hz, scan):
    """Строит суммарную ДН из парциальных усилений и аналитически заданных фаз."""
    if tuple(scan) not in SCAN_DIRECTIONS:
        raise ValueError(f"Допустимые направления фазирования: {SCAN_DIRECTIONS}")
    phase = _array_phase(xy, THETA, PHI, *scan, frequency_hz)
    # Один общий сдвиг сохраняет относительные уровни портов и итоговую форму.
    amplitude = 10**((gain_dbi - gain_dbi.max()) / 20)
    field = np.sum(amplitude.transpose(1, 2, 0) * np.exp(1j * phase), axis=-1)
    power = np.abs(field)**2
    return normalize_pattern(10 * np.log10(np.maximum(power, np.finfo(float).tiny)))


def read_fwm_map(path, theta=THETA, phi=PHI):
    """Читает Abs(Dir.) суммарной ДН на заданной сетке и нормирует к максимуму."""
    path = Path(path)
    with path.open(encoding="utf-8-sig") as file:
        fields = re.findall(r"([^\[]+)\[([^\]]+)\]", file.readline())
    by_name = {"".join(name.split()): (i, unit.strip().lower()) for i, (name, unit) in enumerate(fields)}
    if "Abs(Dir.)" not in by_name or by_name["Abs(Dir.)"][1] != "dbi":
        raise ValueError(f"В экспорте нужен столбец Abs(Dir.) в дБи: {path}")
    columns = (0, 1, by_name["Abs(Dir.)"][0])
    values = np.loadtxt(path, skiprows=2, usecols=columns, ndmin=2)
    if not np.isfinite(values).all():
        raise ValueError(f"NaN/inf в {path}")
    # Все Abs только целые градусы; дубли не допускаются
    angles = values[:, :2]
    if not np.allclose(angles, np.rint(angles), rtol=0, atol=1e-7):
        raise ValueError(f"Угловая сетка не целочисленная: {path}")
    gain_db = values[:, 2]
    lookup = {}
    for (t, p), gain in zip(np.rint(angles).astype(int), gain_db):
        if (t, p) in lookup:
            raise ValueError(f"Повторяющиеся угловые точки в {path}")
        lookup[t, p] = gain
    out = np.empty((len(phi), len(theta)))
    for i, cut in enumerate(phi):
        p = int(cut)
        for j, angle in enumerate(theta):
            t = int(angle)
            if (t, p) not in lookup:
                raise ValueError(f"Нет theta={t}, phi={p} в {path}")
            out[i, j] = lookup[t, p]
    return out - out.max()


def find_files(tsv_dir=TSV_DIR, fwm_dir=FWM_DIR, ids=TRAIN_IDS + HOLDOUT_IDS, *,
               theta_0=0, phi_0=0):
    """Подбирает геометрию по seed и суммарный FWM-эталон по seed и углам фазирования."""
    tag = scan_tag(theta_0, phi_0)
    fwm_dir = Path(fwm_dir)
    tsv_dir = Path(tsv_dir)
    for directory in (tsv_dir, fwm_dir):
        if not directory.is_dir():
            raise FileNotFoundError(f"Нет папки для {tag}: {directory}")
    result = {}
    for seed in ids:
        prefix = f"round32_D150_{seed}_*"
        seed_dir = fwm_dir / f"{seed}_scans"
        tagged = prefix + f"_{tag}.txt"
        patterns = [*seed_dir.glob(tagged), *fwm_dir.glob(tagged)]
        patterns.extend(p for p in (fwm_dir / tag).glob(prefix + ".txt") if "_scan_" not in p.stem)
        if not patterns and (theta_0, phi_0) == (0, 0):
            # Первые экспорты по нормали лежат в корне без углов в имени
            patterns = [p for p in fwm_dir.glob(prefix + ".txt") if "_scan_" not in p.stem]
        result[seed] = {}
        for extension, paths in ((".tsv", list(tsv_dir.glob(prefix + ".tsv"))), (".txt", patterns)):
            if len(paths) > 1:
                raise ValueError(f"Несколько {extension} для {seed}, {tag}: " + ", ".join(map(str, paths)))
            if paths:
                path = paths[0]
                parse_round32_name(path.stem.removesuffix(f"_{tag}"))
                result[seed][extension] = path
    missing = [
        f"{seed}: {ext} в {directory}"
        for seed in ids
        for ext, directory in ((".tsv", tsv_dir), (".txt", fwm_dir))
        if ext not in result[seed]
    ]
    if missing:
        raise FileNotFoundError(f"Не хватает данных для {tag}: " + ", ".join(missing))
    return result
