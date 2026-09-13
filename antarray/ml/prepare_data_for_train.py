"""Подготовка данных с разделением по физическим конфигурациям."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

try:
    from .build_dataset import build_dataset, build_dataset_round1el
    from .feature_engineering import (
        RECT_FEATURE_COLS,
        ROUND_FEATURE_COLS,
        add_features_round1el,
        add_features_short,
    )
    from .target_engineering import make_target_function
except ImportError:  # pragma: no cover - запуск файла как скрипта
    from build_dataset import build_dataset, build_dataset_round1el
    from feature_engineering import (
        RECT_FEATURE_COLS,
        ROUND_FEATURE_COLS,
        add_features_round1el,
        add_features_short,
    )
    from target_engineering import make_target_function


@dataclass(frozen=True)
class PreparedData:
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    X_all: np.ndarray
    y_all: np.ndarray
    feature_cols: list[str]
    theta_grid: np.ndarray
    train_group_ids: np.ndarray
    test_group_ids: np.ndarray
    all_group_ids: np.ndarray
    all_curve_ids: np.ndarray
    train_curve_ids: np.ndarray
    test_curve_ids: np.ndarray
    source_files: list[str]


def _common_theta_grid(df: pd.DataFrame, curve_cols: list[str]) -> np.ndarray:
    """Выбирает углы, реально присутствующие в каждой кривой FWM."""
    angle_sets = [
        set(np.round(group["theta_deg"].to_numpy(dtype=float), 8))
        for _, group in df.groupby(curve_cols, sort=False)
    ]
    if not angle_sets:
        raise ValueError("После фильтрации не осталось кривых FWM")
    theta_grid = np.array(sorted(set.intersection(*angle_sets)), dtype=float)
    if theta_grid.size < 2:
        raise ValueError("Не удалось построить общую угловую сетку без интерполяции FWM")
    return theta_grid


def _make_wide(
    df: pd.DataFrame,
    *,
    curve_cols: list[str],
    split_cols: list[str],
    feature_cols: list[str],
    test_size: float,
    random_state: int,
) -> PreparedData:
    theta_grid = _common_theta_grid(df, curve_cols)
    selected = df[df["theta_deg"].round(8).isin(theta_grid)].copy()
    selected["theta_deg"] = selected["theta_deg"].round(8)

    duplicate_cols = curve_cols + ["theta_deg"]
    duplicates = selected.duplicated(duplicate_cols, keep=False)
    if duplicates.any():
        spread = selected.loc[duplicates].groupby(duplicate_cols)["correction_dB"].agg(
            lambda values: float(np.ptp(values.to_numpy(dtype=float)))
        )
        if (spread > 1e-9).any():
            raise ValueError("Для одной конфигурации и угла найдены разные значения FWM")
        selected = selected.drop_duplicates(duplicate_cols)

    feature_table = selected[curve_cols + feature_cols].drop_duplicates()
    if feature_table.duplicated(curve_cols).any():
        raise ValueError("Признаки одной кривой FWM не являются постоянными")

    wide = selected.pivot(index=curve_cols, columns="theta_deg", values="correction_dB")
    wide = wide.reindex(columns=theta_grid)
    if wide.isna().any().any():
        raise ValueError("Общая theta_grid содержит пропуски; значения FWM не интерполировались")
    wide = wide.reset_index().merge(feature_table, on=curve_cols, how="left", validate="one_to_one")

    split_groups = wide[split_cols].astype(str).agg("|".join, axis=1).to_numpy()
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(splitter.split(wide, groups=split_groups))
    if set(split_groups[train_idx]) & set(split_groups[test_idx]):
        raise AssertionError("Физические конфигурации пересекаются между train и test")

    X_all = wide[feature_cols].to_numpy(dtype=float)
    y_all = wide[theta_grid].to_numpy(dtype=float)
    curve_ids = wide[curve_cols].apply(tuple, axis=1).to_numpy(dtype=object)

    return PreparedData(
        X_train=X_all[train_idx], X_test=X_all[test_idx],
        y_train=y_all[train_idx], y_test=y_all[test_idx],
        X_all=X_all, y_all=y_all,
        feature_cols=list(feature_cols), theta_grid=theta_grid,
        train_group_ids=split_groups[train_idx], test_group_ids=split_groups[test_idx],
        all_group_ids=split_groups,
        all_curve_ids=curve_ids,
        train_curve_ids=curve_ids[train_idx], test_curve_ids=curve_ids[test_idx],
        source_files=sorted(str(name) for name in df["source_file"].dropna().unique()),
    )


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
    return _make_wide(
        make_target_function(df), curve_cols=["delta_x", "delta_y", "phi_cut"],
        split_cols=["delta_x", "delta_y"], feature_cols=ROUND_FEATURE_COLS,
        test_size=test_size, random_state=random_state,
    )


if __name__ == "__main__":
    try:
        from .routes import farfield_export_10ghz_round1el_dir, farfield_export_10ghz_round1el_filenames
    except ImportError:
        from routes import farfield_export_10ghz_round1el_dir, farfield_export_10ghz_round1el_filenames
    prepared = prepare_data_round1el(
        farfield_export_10ghz_round1el_filenames(), farfield_export_10ghz_round1el_dir(),
    )
    print(f"Train: {prepared.X_train.shape}, test: {prepared.X_test.shape}")
    print(f"Theta grid: {prepared.theta_grid}")
