"""Целевая поправка к нормированной форме ДН, в дБ."""

import numpy as np

if __package__:
    from antarray.ml.common.pattern_model import DEFAULT_POWER_FLOOR_DB, correction_target_db
else:
    from antarray.ml.common.pattern_model import DEFAULT_POWER_FLOOR_DB, correction_target_db


def make_target_function(df, analytical_floor_db=DEFAULT_POWER_FLOOR_DB):
    """Нормирует каждую FWM-кривую отдельно в передней полусфере."""
    group_cols = ["delta_x", "delta_y", "phi_cut"] if "delta_x" in df else ["x1"]
    original_curves = df[group_cols].drop_duplicates().shape[0]
    df = df[df["theta_deg"].between(-90.0, 90.0)].copy()
    if df[group_cols].drop_duplicates().shape[0] != original_curves or df.empty:
        raise ValueError("У одной или нескольких FWM-кривых отсутствует передняя полусфера")
    df["correction_dB"] = np.nan
    for _, indices in df.groupby(group_cols, sort=False).groups.items():
        idx = list(indices)
        df.loc[idx, "correction_dB"] = correction_target_db(
            df.loc[idx, "gain_dbi"].to_numpy(dtype=float),
            df.loc[idx, "theta_deg"].to_numpy(dtype=float),
            floor_db=analytical_floor_db,
        )
    return df
