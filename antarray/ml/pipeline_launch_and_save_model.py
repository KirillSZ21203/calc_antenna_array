"""Обучение с фиксированным seed и сохранение моделей коррекции."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib

try:
    from .pattern_model import DEFAULT_POWER_FLOOR_DB, TARGET_TRANSFORM_VERSION
    from .prepare_data_for_train import prepare_data_rect1el, prepare_data_round1el
    from .routes import (
        farfield_export_10ghz_1el_dir,
        farfield_export_10ghz_1el_filenames,
        farfield_export_10ghz_round1el_dir,
        farfield_export_10ghz_round1el_filenames,
        return_model_path,
    )
    from .train_and_eval import train_and_evaluate
except ImportError:  # pragma: no cover - запуск файла как скрипта
    from pattern_model import DEFAULT_POWER_FLOOR_DB, TARGET_TRANSFORM_VERSION
    from prepare_data_for_train import prepare_data_rect1el, prepare_data_round1el
    from routes import (
        farfield_export_10ghz_1el_dir,
        farfield_export_10ghz_1el_filenames,
        farfield_export_10ghz_round1el_dir,
        farfield_export_10ghz_round1el_filenames,
        return_model_path,
    )
    from train_and_eval import train_and_evaluate


RANDOM_STATE = 42


def _common_artifact(geometry, prepared, result, domain) -> dict:
    best_kernel = result.grid_search.best_params_["gpr__kernel"]
    return {
        "artifact_version": 2,
        "geometry": geometry,
        "pipeline": result.final_pipeline,
        "feature_cols": prepared.feature_cols,
        "theta_grid": prepared.theta_grid,
        "target_definition": {
            "version": TARGET_TRANSFORM_VERSION,
            "quantity": "normalized power pattern",
            "analytical_pattern": "cos(theta) on the front hemisphere",
            "analytical_floor_db": DEFAULT_POWER_FLOOR_DB,
            "correction_scale": "dB",
            "output_clipping": None,
        },
        "training_domain": domain,
        "training_info": {
            **result.metrics,
            "random_state": RANDOM_STATE,
            "split_unit": "physical position",
            "n_train_curves_evaluation": int(prepared.X_train.shape[0]),
            "n_test_curves_evaluation": int(prepared.X_test.shape[0]),
            "n_final_fit_curves": int(prepared.X_all.shape[0]),
            "test_group_ids": prepared.test_group_ids.tolist(),
            "test_curve_ids": [list(item) for item in prepared.test_curve_ids],
            "selected_kernel_start": str(best_kernel),
            "evaluation_kernel_fitted": result.fitted_kernel,
            "training_warnings": result.warnings,
            "elapsed_seconds": result.elapsed_seconds,
            "final_model_fit_scope": "all development curves after one untouched outer-test evaluation",
        },
    }


def train_rect1el_artifact() -> dict:
    base_dir = farfield_export_10ghz_1el_dir()
    filenames = list(farfield_export_10ghz_1el_filenames())
    prepared = prepare_data_rect1el(filenames, base_dir, random_state=RANDOM_STATE)
    result = train_and_evaluate(prepared, random_state=RANDOM_STATE)
    positions = sorted(float(item[0]) for item in prepared.all_curve_ids)
    domain = {
        "aperture_width_mm": 100.0,
        "x1_range_mm": [min(positions), max(positions)],
        "training_positions_mm": positions,
    }
    return _common_artifact("rect1el", prepared, result, domain)


def train_round1el_artifact() -> dict:
    base_dir = farfield_export_10ghz_round1el_dir()
    filenames = list(farfield_export_10ghz_round1el_filenames())
    prepared = prepare_data_round1el(filenames, base_dir, random_state=RANDOM_STATE)
    result = train_and_evaluate(prepared, random_state=RANDOM_STATE)
    positions = sorted({(float(item[0]), float(item[1])) for item in prepared.all_curve_ids})
    phi_cuts = sorted({float(item[2]) for item in prepared.all_curve_ids})
    domain = {
        "aperture_diameter_mm": 150.0,
        "training_positions_mm": [list(item) for item in positions],
        "phi_cut_values_deg": phi_cuts,
        "phi_cut_range_deg": [min(phi_cuts), max(phi_cuts)],
    }
    return _common_artifact("round1el", prepared, result, domain)


def save_model(artifacts: dict, output_filename: str, *, overwrite: bool = False) -> Path:
    """Сохраняет новую модель, не перезаписывая существующий артефакт молча."""
    model_dir = return_model_path()
    model_dir.mkdir(parents=True, exist_ok=True)
    output_path = model_dir / output_filename
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"Модель уже существует: {output_path}")
    joblib.dump(artifacts, output_path)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("geometry", choices=("rect1el", "round1el", "all"), default="all", nargs="?")
    parser.add_argument("--overwrite", action="store_true", help="разрешить перезапись только v2-файлов")
    args = parser.parse_args()

    jobs = []
    if args.geometry in ("rect1el", "all"):
        jobs.append((train_rect1el_artifact, "gpr_corrector_rect1el_v2.joblib"))
    if args.geometry in ("round1el", "all"):
        jobs.append((train_round1el_artifact, "gpr_corrector_round1el_v2.joblib"))

    for build, filename in jobs:
        artifact = build()
        path = save_model(artifact, filename, overwrite=args.overwrite)
        print(json.dumps(artifact["training_info"], ensure_ascii=False, indent=2, default=str))
        print(f"Модель сохранена: {path.resolve()}")


if __name__ == "__main__":
    main()
