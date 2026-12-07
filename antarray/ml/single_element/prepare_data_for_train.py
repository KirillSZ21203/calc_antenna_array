"""Подготовка FWM-кривых: фиксированные реальные углы и разделение по позициям."""

from __future__ import annotations

from pathlib import Path
from antarray.ml.common.data import PreparedData, _group_ids

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

if __package__:
    from antarray.ml.single_element.build_dataset import build_dataset, build_dataset_round1el
    from antarray.ml.single_element.feature_engineering import (
        RECT_FEATURE_COLS, ROUND_FEATURE_COLS, add_features_round1el, add_features_short,
    )
    from antarray.ml.single_element.target_engineering import make_target_function
else:
    from antarray.ml.single_element.build_dataset import build_dataset, build_dataset_round1el
    from antarray.ml.single_element.feature_engineering import (
        RECT_FEATURE_COLS, ROUND_FEATURE_COLS, add_features_round1el, add_features_short,
    )
    from antarray.ml.single_element.target_engineering import make_target_function


def _make_wide(
    df: pd.DataFrame, *, curve_cols: list[str], split_cols: list[str],
    feature_cols: list[str], test_size: float, random_state: int,
) -> PreparedData:
    if curve_cols[:len(split_cols)] != split_cols:
        raise ValueError("Позиционные ключи должны стоять первыми в ключе кривой")
    if df.empty or not np.isfinite(df[curve_cols + feature_cols + ["theta_deg", "correction_dB"]].to_numpy()).all():
        raise ValueError("Пустой набор или NaN/inf в FWM-данных")
    curve_angles = [set(np.round(group["theta_deg"].to_numpy(dtype=float), 8))
                    for _, group in df.groupby(curve_cols, sort=False)]
    if not curve_angles:
        raise ValueError("Нет FWM-кривых для подготовки")
    theta_grid = np.array(sorted(set.intersection(*curve_angles)), dtype=float)
    if theta_grid.size < 2:
        raise ValueError("У кривых нет общей реальной угловой сетки")
    selected = df[df["theta_deg"].round(8).isin(theta_grid)].copy()
    selected["theta_deg"] = selected["theta_deg"].round(8)
    if selected[curve_cols].drop_duplicates().shape[0] != df[curve_cols].drop_duplicates().shape[0]:
        raise ValueError("FWM-кривая не содержит углы заданной сетки")

    duplicate_cols = curve_cols + ["theta_deg"]
    duplicates = selected.duplicated(duplicate_cols, keep=False)
    if duplicates.any():
        spread = selected.loc[duplicates].groupby(duplicate_cols)["correction_dB"].agg(
            lambda values: float(np.ptp(values.to_numpy(dtype=float)))
        )
        if (spread > 1e-9).any():
            raise ValueError("Для одной конфигурации и угла найдены разные значения FWM")
    feature_table = selected[curve_cols + feature_cols].drop_duplicates()
    if feature_table.duplicated(curve_cols).any():
        raise ValueError("Признаки одной кривой FWM не являются постоянными")
    selected = selected.drop_duplicates(duplicate_cols)
    wide = selected.pivot(index=curve_cols, columns="theta_deg", values="correction_dB")
    wide = wide.reindex(columns=theta_grid)
    if wide.isna().any().any():
        missing = wide.index[wide.isna().any(axis=1)].tolist()
        raise ValueError(f"Нет реальных FWM-значений на сетке −90…90° с шагом 5°: {missing[:5]}")
    wide = wide.reset_index().merge(feature_table, on=curve_cols, how="left", validate="one_to_one")

    curve_ids = wide[curve_cols].apply(tuple, axis=1).to_numpy(dtype=object)
    groups = _group_ids(curve_ids, len(split_cols))
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(splitter.split(wide, groups=groups))
    X_all, y_all = wide[feature_cols].to_numpy(dtype=float), wide[theta_grid].to_numpy(dtype=float)
    prepared = PreparedData(
        X_train=X_all[train_idx], X_test=X_all[test_idx],
        y_train=y_all[train_idx], y_test=y_all[test_idx], X_all=X_all, y_all=y_all,
        feature_cols=list(feature_cols), theta_grid=theta_grid,
        train_group_ids=groups[train_idx], test_group_ids=groups[test_idx], all_group_ids=groups,
        all_curve_ids=curve_ids, train_curve_ids=curve_ids[train_idx], test_curve_ids=curve_ids[test_idx],
        position_size=len(split_cols), random_state=random_state, test_size=test_size,
        source_sha256=dict(df.attrs.get("source_sha256", {})),
        external_reference_sha256=dict(df.attrs.get("external_reference_sha256", {})),
        excluded_positions=list(df.attrs.get("excluded_positions", [])),
    )
    prepared.validate_split()
    return prepared


def prepare_data_rect1el(
    file_list, base_dir: str | Path, *, aperture_width_mm: float = 100.0,
    test_size: float = 0.2, random_state: int = 42,
) -> PreparedData:
    df = add_features_short(build_dataset(file_list, base_dir), aperture_width=aperture_width_mm)
    return _make_wide(
        make_target_function(df), curve_cols=["x1"], split_cols=["x1"],
        feature_cols=RECT_FEATURE_COLS, test_size=test_size, random_state=random_state,
    )


def prepare_data_round1el(
    file_list, base_dir: str | Path, *, aperture_diameter_mm: float = 150.0,
    test_size: float = 0.2, random_state: int = 42,
) -> PreparedData:
    df = add_features_round1el(
        build_dataset_round1el(file_list, base_dir), aperture_diameter=aperture_diameter_mm,
    )
    # Для круглой апертуры научный протокол использует только полные FWM-кривые
    # с шагом 1°. Старые экспорты с 5° не интерполируются и исключаются целиком
    # по физической позиции (вместе со всеми её phi-сечениями).
    required_theta = set(np.arange(-90.0, 91.0, 1.0))
    curve_cols = ["delta_x", "delta_y", "phi_cut"]
    position_cols = ["delta_x", "delta_y"]
    valid_curves = (
        df[df["theta_deg"].between(-90.0, 90.0)]
        .groupby(curve_cols)["theta_deg"]
        .apply(lambda values: set(np.round(values.to_numpy(dtype=float), 8)) == required_theta)
    )
    valid_positions = {
        tuple(position)
        for position, group in valid_curves.groupby(level=position_cols)
        if bool(group.all())
    }
    all_positions = set(map(tuple, df[position_cols].drop_duplicates().to_numpy()))
    excluded = sorted(all_positions - valid_positions)
    if excluded:
        df.attrs["excluded_positions"] = list(df.attrs.get("excluded_positions", [])) + excluded
        df = df[df[position_cols].apply(tuple, axis=1).isin(valid_positions)].copy()
    if df.empty:
        raise ValueError("В круглом наборе нет полных FWM-кривых с шагом 1°")
    return _make_wide(
        make_target_function(df), curve_cols=["delta_x", "delta_y", "phi_cut"],
        split_cols=["delta_x", "delta_y"], feature_cols=ROUND_FEATURE_COLS,
        test_size=test_size, random_state=random_state,
    )
