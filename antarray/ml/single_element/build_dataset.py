"""Чтение обучающих FWM-экспортов с защитой отдельного набора INFERENCE."""

from hashlib import sha256
from pathlib import Path
import warnings

import pandas as pd

if __package__:
    from antarray.ml.common.txtfile_load_and_parse import (
        extract_coord_from_filename, extract_data_from_filename_round1el, parse_txtfile,
    )
else:
    from antarray.ml.common.txtfile_load_and_parse import (
        extract_coord_from_filename, extract_data_from_filename_round1el, parse_txtfile,
    )


def _build_dataset(file_list, base_dir, *, coordinate_parser, curve_cols, position_size):
    base_dir = Path(base_dir).resolve()
    paths = [(base_dir / name).resolve() for name in file_list]
    if not paths or len(paths) != len(set(paths)):
        raise ValueError("Нужен непустой список уникальных обучающих файлов")
    if any(path.parent != base_dir or path.suffix.lower() != ".txt" for path in paths):
        raise ValueError("Обучающие файлы должны лежать непосредственно в base_dir; INFERENCE исключён")
    if base_dir.name.upper() == "INFERENCE":
        raise ValueError("INFERENCE зарезервирован для внешней проверки, а не обучения")

    # Имена и хеши проверяем без использования ответов внешнего набора в обучении.
    external = sorted((base_dir / "INFERENCE").glob("*.txt"))
    reserved_positions = {tuple(coordinate_parser(p.name))[:position_size] for p in external}
    external_hashes = {p.name: sha256(p.read_bytes()).hexdigest() for p in external}
    source_hashes = {}
    invalid_positions = set()
    for path in paths:
        try:
            coordinates = tuple(coordinate_parser(path.name))
        except ValueError as error:
            raise ValueError(f"Некорректное имя FWM-файла: {path}") from error

        try:
            parse_txtfile(path)
        except ValueError:
            invalid_positions.add(coordinates[:position_size])
    if invalid_positions:
        warnings.warn(
            f"Исключены физические позиции с повреждёнными FWM-файлами: {sorted(invalid_positions)}",
            RuntimeWarning,
            stacklevel=2,
        )
    curves = set()
    frames = []
    for path in paths:
        coordinates = tuple(coordinate_parser(path.name))
        if coordinates[:position_size] in invalid_positions:
            continue
        if coordinates[:position_size] in reserved_positions:
            raise ValueError(f"Утечка данных: позиция {coordinates[:position_size]} есть в INFERENCE ({path.name})")
        if coordinates in curves:
            raise ValueError(f"Одна FWM-конфигурация записана под разными именами: {path.name}")
        curves.add(coordinates)
        df = parse_txtfile(path)
        digest = sha256(path.read_bytes()).hexdigest()
        if digest in external_hashes.values() or digest in source_hashes.values():
            raise ValueError(f"Повтор содержимого FWM под другим именем: {path.name}; проверьте происхождение")
        source_hashes[path.name] = digest
        for column, value in zip(curve_cols, coordinates):
            df[column] = value
        df["source_file"] = path.name
        frames.append(df)

    if not frames:
        raise ValueError("После исключения повреждённых FWM-файлов не осталось данных")
    result = pd.concat(frames, ignore_index=True)
    result.attrs = {
        "source_sha256": source_hashes, "external_reference_sha256": external_hashes,
        "excluded_positions": sorted(invalid_positions),
    }
    return result


def build_dataset(file_list, base_dir):
    """Прямоугольная апертура: x1 — расстояние от левого края, мм."""
    return _build_dataset(
        file_list, base_dir, coordinate_parser=lambda name: (extract_coord_from_filename(name),),
        curve_cols=["x1"], position_size=1,
    )


def build_dataset_round1el(file_list, base_dir):
    """Круглая апертура: все phi одной позиции защищаются совместно."""
    return _build_dataset(
        file_list, base_dir, coordinate_parser=extract_data_from_filename_round1el,
        curve_cols=["delta_x", "delta_y", "phi_cut"], position_size=2,
    )
    
