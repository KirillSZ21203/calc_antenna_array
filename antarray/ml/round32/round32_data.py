"""Разбор TSV/TXT, признаки окружения и фиксированный holdout нескольких ФАР."""

from dataclasses import dataclass
from hashlib import sha256
from io import StringIO
from pathlib import Path
from os.path import relpath
import re

import numpy as np

from antarray.ml.common.pattern_model import correction_target_db
from antarray.ml.common.data import PreparedData
from antarray.ml.round32.round32_experiment import PROJECT_ROOT, Round32Settings, default_settings, feature_columns
from antarray.ml.common.txtfile_load_and_parse import parse_txtfile


_BASE = r"round32_D(?P<diameter>\d+(?:\.\d+)?)_seed(?P<seed>\d+)"
_DATED = re.compile(_BASE + r"_\d{4}-\d{2}-\d{2}_\d{2}\.\d{2}\.\d{2}(?:\.tsv)?$")
_FARFIELD = re.compile(_BASE + r"_port(?P<port>\d+)_phi(?P<phi>-?\d+(?:\.\d+)?)\.txt$")


def parse_round32_name(name: str, *, farfield: bool = False) -> dict:
    """Дата — время сохранения, а не ключ связи TSV с результатом FWM."""
    match = (_FARFIELD if farfield else _DATED).fullmatch(Path(name).name)
    if match is None:
        raise ValueError(f"Неизвестное имя round32: {name}")
    data = {
        "config_id": f"seed{int(match['seed']):02d}",
        "diameter_m": float(match["diameter"]) * 1e-3,
    }
    if farfield:
        data.update(element_id=int(match["port"]), phi_cut_deg=float(match["phi"]))
    return data


@dataclass(frozen=True)
class ArrayConfiguration:
    config_id: str
    tsv_path: Path
    farfield_dir: Path


@dataclass(frozen=True)
class ArrayGeometry:
    element_ids: np.ndarray
    xy_m: np.ndarray
    source_sha256: str
    geometry_sha256: str


def _check_diameter(data: dict, settings: Round32Settings):
    if not np.isclose(data["diameter_m"], settings.aperture_diameter_m, rtol=0, atol=1e-12):
        raise ValueError("Диаметр в имени файла не соответствует параметрам эксперимента")


def discover_configurations(
    tsv_dir: str | Path, farfield_root: str | Path, settings: Round32Settings | None = None,
) -> list[ArrayConfiguration]:
    settings = settings or default_settings()
    tsv_dir, farfield_root = Path(tsv_dir), Path(farfield_root)
    for directory in (tsv_dir, farfield_root):
        if not directory.is_dir():
            raise FileNotFoundError(f"Каталог не найден: {directory}")
    selected = None if settings.train_ids is None else set(settings.train_ids) | set(settings.holdout_ids)

    def collect(paths):
        found = {}
        for path in sorted(paths):
            data = parse_round32_name(path.name)
            key = data["config_id"]
            if selected is not None and key not in selected:
                continue
            _check_diameter(data, settings)
            if key in found:
                raise ValueError(f"Неоднозначная конфигурация {key}: {found[key]} и {path}")
            found[key] = path.resolve()
        return found

    geometries = collect(tsv_dir.glob("round32_*.tsv"))
    exports = collect(path for path in farfield_root.glob("round32_*") if path.is_dir())
    if not geometries or set(geometries) != set(exports):
        raise ValueError(
            "Нет однозначного соответствия TSV/FWM: "
            f"без FWM={sorted(set(geometries) - set(exports))}; "
            f"без TSV={sorted(set(exports) - set(geometries))}"
        )
    missing = set(settings.holdout_ids) - set(geometries)
    if missing:
        raise ValueError(f"Отсутствуют согласованные holdout-конфигурации: {sorted(missing)}")
    if settings.train_ids is not None:
        missing = set(settings.train_ids) - set(geometries)
        if missing:
            raise ValueError(f"Отсутствуют согласованные обучающие конфигурации: {sorted(missing)}")
    return [ArrayConfiguration(key, geometries[key], exports[key]) for key in sorted(geometries)]


def load_array_geometry(path: str | Path, settings: Round32Settings | None = None) -> ArrayGeometry:
    settings = settings or default_settings()
    contents = Path(path).read_bytes()
    text = contents.decode("utf-8-sig")
    unit = re.search(r"^#\s*unit:\s*(\w+)\s*$", text, re.MULTILINE | re.IGNORECASE)
    frequency = re.search(r"^#\s*design frequency:\s*([\d.eE+-]+)\s+Hz", text, re.MULTILINE)
    if unit is None or unit[1].lower() != "meters":
        raise ValueError(f"TSV должен явно задавать метры: {path}")
    if frequency is None or not np.isclose(float(frequency[1]), settings.frequency_hz, rtol=1e-9):
        raise ValueError(f"Частота TSV не соответствует эксперименту: {path}")
    table = np.loadtxt(StringIO(text), comments="#", ndmin=2)
    if table.shape != (settings.n_elements, 9) or not np.isfinite(table).all():
        raise ValueError(f"Нужны 32 строки и 9 конечных числовых столбцов TSV: {path}")
    table = table[np.argsort(table[:, 0])]
    if not np.array_equal(table[:, 0], np.arange(1, settings.n_elements + 1)):
        raise ValueError(f"Element должен содержать номера 1...32 без повторений: {path}")
    if not np.allclose(table[:, 3], 0, rtol=0, atol=1e-12):
        raise ValueError("Поддерживается плоская решётка в z=0")
    if not np.allclose(table[:, 6:9], 0, rtol=0, atol=1e-12):
        raise ValueError("Текущий эксперимент предполагает одинаковую нулевую ориентацию элементов")
    xy = table[:, 1:3].copy()
    _validate_xy(xy, settings)
    return ArrayGeometry(
        table[:, 0].astype(int), xy, sha256(contents).hexdigest(),
        sha256(xy.astype("<f8").tobytes()).hexdigest(),
    )


def _validate_xy(xy_m, settings):
    xy = np.asarray(xy_m, dtype=float)
    if xy.ndim != 2 or xy.shape[1] != 2 or len(xy) == 0 or not np.isfinite(xy).all():
        raise ValueError("Нужен конечный массив координат формы (N, 2)")
    if len(np.unique(xy, axis=0)) != len(xy):
        raise ValueError("Найдены совпадающие центры элементов")
    if np.any(np.linalg.norm(xy, axis=1) > settings.aperture_diameter_m / 2 + 1e-12):
        raise ValueError("Центр элемента находится вне круглой апертуры")
    return xy


def build_environment_features(xy_m, settings: Round32Settings | None = None):
    """Координаты в метрах, направления в градусах или как sin/cos относительно оси X."""
    settings = settings or default_settings()
    xy = _validate_xy(xy_m, settings)
    slot_size = 3 if settings.neighbor_angle_encoding == "sincos" else 2
    X = np.zeros((len(xy), 2 + slot_size * settings.n_neighbors))
    X[:, :2] = xy
    counts = np.zeros(len(xy), dtype=int)
    for index in range(len(xy)):
        delta = xy - xy[index]
        radius = np.linalg.norm(delta, axis=1)
        angle = np.degrees(np.arctan2(delta[:, 1], delta[:, 0]))
        candidates = np.flatnonzero((radius > 0) & (radius <= settings.neighbor_radius_m))
        counts[index] = len(candidates)
        # Сначала расстояние, затем направление: порядок не зависит от строк TSV
        selected = candidates[np.lexsort((angle[candidates], radius[candidates]))][:settings.n_neighbors]
        slots = X[index, 2:].reshape(settings.n_neighbors, slot_size)
        slots[:len(selected), 0] = 1.0 / radius[selected]
        if settings.neighbor_angle_encoding == "sincos":
            radians = np.deg2rad(angle[selected])
            slots[:len(selected), 1] = np.sin(radians)
            slots[:len(selected), 2] = np.cos(radians)
        else:
            slots[:len(selected), 1] = angle[selected]
    if settings.include_edge_distance:
        # Кратчайшее расстояние от центра элемента до окружности апертуры
        edge_distance = settings.aperture_diameter_m / 2 - np.linalg.norm(xy, axis=1)
        X = np.column_stack((X, np.maximum(edge_distance, 0.0)))
    return X, counts


def features_for_cut(xy_m, phi_cut_deg, settings: Round32Settings):
    if phi_cut_deg not in settings.phi_cuts_deg:
        raise ValueError(f"Сечение phi={phi_cut_deg} не выбрано в эксперименте")
    X, counts = build_environment_features(xy_m, settings)
    if len(settings.phi_cuts_deg) > 1:
        cut = np.deg2rad(phi_cut_deg)
        X = np.column_stack([X, np.full(len(X), np.sin(cut)), np.full(len(X), np.cos(cut))])
    return X, counts


def read_farfield_gain(path, phi_cut_deg, theta_grid):
    """Берёт только реальные узлы передней полусферы, без интерполяции меток."""
    frame = parse_txtfile(path)
    if not np.allclose(frame.phi_deg, phi_cut_deg, rtol=0, atol=1e-8):
        raise ValueError(f"Сечение внутри TXT отличается от имени: {path}")
    theta = frame.theta_deg.to_numpy()
    if np.any(np.diff(theta) <= 0):
        raise ValueError(f"Повторяющиеся или неупорядоченные theta в {path}")
    front = frame[frame.theta_deg.between(-90.0, 90.0)]
    if len(front) != len(theta_grid) or not np.allclose(front.theta_deg, theta_grid, rtol=0, atol=1e-8):
        raise ValueError(f"Неполная реальная сетка theta −90...90° с шагом 1°: {path}")
    return front.gain_dbi.to_numpy()


def load_farfield_curve(path, phi_cut_deg, theta_grid):
    return read_farfield_gain(path, phi_cut_deg, theta_grid), sha256(Path(path).read_bytes()).hexdigest()


def prepare_data_round32(tsv_dir, farfield_root, *, settings: Round32Settings | None = None):
    settings = settings or default_settings()
    configurations = discover_configurations(tsv_dir, farfield_root, settings)
    rows, targets, ids, source_hashes, holdout_hashes = [], [], [], {}, {}
    geometry_owners, registry, neighbor_counts = {}, {}, []
    for configuration in configurations:
        key = configuration.config_id
        geometry = load_array_geometry(configuration.tsv_path, settings)
        if geometry.geometry_sha256 in geometry_owners:
            raise ValueError(f"Одна геометрия имеет разные seed: {geometry_owners[geometry.geometry_sha256]} и {key}")
        geometry_owners[geometry.geometry_sha256] = key
        hashes = holdout_hashes if key in settings.holdout_ids else source_hashes
        hashes[str(configuration.tsv_path)] = geometry.source_sha256
        registry[key] = {
            # Относительно корня проекта, независимо от рабочего каталога запуска.
            "tsv_path": Path(relpath(configuration.tsv_path, PROJECT_ROOT)).as_posix(),
            "farfield_dir": Path(relpath(configuration.farfield_dir, PROJECT_ROOT)).as_posix(),
        }
        files = {}
        for path in sorted(configuration.farfield_dir.glob("round32_*_port*_phi*.txt")):
            data = parse_round32_name(path.name, farfield=True)
            _check_diameter(data, settings)
            if data["config_id"] != key:
                raise ValueError(f"TXT относится к другой конфигурации: {path}")
            if data["phi_cut_deg"] not in settings.phi_cuts_deg:
                continue
            curve_key = (data["element_id"], data["phi_cut_deg"])
            if curve_key in files:
                raise ValueError(f"Повторный экспорт кривой {key}, {curve_key}")
            files[curve_key] = path
        expected = {(int(element), phi) for element in geometry.element_ids for phi in settings.phi_cuts_deg}
        if set(files) != expected:
            raise ValueError(f"Неполный набор FWM {key}: отсутствуют {sorted(expected - set(files))}; лишние {sorted(set(files) - expected)}")
        for phi in settings.phi_cuts_deg:
            X, counts = features_for_cut(geometry.xy_m, phi, settings)
            neighbor_counts.extend(counts.tolist())
            for index, element in enumerate(geometry.element_ids):
                path = files[(int(element), phi)]
                gain, file_hash = load_farfield_curve(path, phi, settings.theta_grid)
                rows.append(X[index])
                targets.append(correction_target_db(gain, settings.theta_grid))
                ids.append((key, int(element), float(phi)))
                hashes[str(path.resolve())] = file_hash

    X, y = np.asarray(rows), np.asarray(targets)
    curve_ids = np.empty(len(ids), dtype=object)
    curve_ids[:] = ids
    groups = np.array([item[0] for item in ids])
    test = np.isin(groups, settings.holdout_ids)
    if len(set(groups[~test])) < 2:
        raise ValueError("Для групповой кросс-валидации нужны минимум две обучающие решётки")
    prepared = PreparedData(
        X_train=X[~test], X_test=X[test], y_train=y[~test], y_test=y[test], X_all=X, y_all=y,
        feature_cols=feature_columns(settings), theta_grid=settings.theta_grid,
        train_group_ids=groups[~test], test_group_ids=groups[test], all_group_ids=groups,
        all_curve_ids=curve_ids, train_curve_ids=curve_ids[~test], test_curve_ids=curve_ids[test],
        position_size=1, random_state=settings.random_state, test_size=float(test.mean()),
    )
    prepared.validate_split()
    summary = {
        "n_configurations": len(configurations), "train_ids": sorted(set(groups[~test])),
        "holdout_ids": sorted(set(groups[test])), "X_train_shape": list(prepared.X_train.shape),
        "y_train_shape": list(prepared.y_train.shape), "X_holdout_shape": list(prepared.X_test.shape),
        "y_holdout_shape": list(prepared.y_test.shape), "phi_cuts_deg": list(settings.phi_cuts_deg),
        "neighbor_radius_mm": settings.neighbor_radius_m * 1e3,
        "neighbors_in_radius_min": min(neighbor_counts), "neighbors_in_radius_max": max(neighbor_counts),
        "curves_with_padding": sum(count < settings.n_neighbors for count in neighbor_counts),
        "configuration_registry": registry,
    }
    return prepared, summary
