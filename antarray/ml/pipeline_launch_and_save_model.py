"""Обучение с фиксированным seed и сохранение моделей коррекции."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import joblib

from antarray.ml.common.pattern_model import DEFAULT_POWER_FLOOR_DB
from antarray.ml.single_element.prepare_data_for_train import prepare_data_rect1el, prepare_data_round1el
from antarray.ml.common.routes import (
    farfield_export_10ghz_1el_dir,
    farfield_export_10ghz_1el_filenames,
    farfield_export_10ghz_round1el_dir,
    farfield_export_10ghz_round1el_filenames,
    return_model_path,
)
from antarray.ml.common.train_and_eval import train_and_evaluate

RANDOM_STATE = 42


def _common_artifact(geometry, prepared, result, domain) -> dict:
    best_kernel = result.grid_search.best_params_["gpr__kernel"]
    return {
        "geometry": geometry,
        "artifact_version": 4,
        "pipeline": result.pipeline,
        "feature_cols": prepared.feature_cols,
        "theta_grid": prepared.theta_grid,
        "target_definition": {
            "version": "normalized-power-cos-v2",
            "analytical_pattern": "cos(theta) on the front hemisphere",
            "analytical_floor_db": DEFAULT_POWER_FLOOR_DB,
            "correction_scale": "dB",
        },
        "training_domain": domain,
        "training_info": {
            **result.metrics,
            "random_state": prepared.random_state,
            "test_size": prepared.test_size,
            "saved_fit_scope": "train_only",
            "metrics_scope": "held_out_positions_same_saved_pipeline",
            "cv_splits": result.grid_search.cv.get_n_splits(),
            "frequency_ghz": 10.0,
            "theta_policy": (
                "real_FWM_angles_1deg_no_label_interpolation"
                if len(prepared.theta_grid) == 181
                else "real_FWM_angles_5deg_no_label_interpolation"
            ),
            "n_train_curves_evaluation": int(prepared.X_train.shape[0]),
            "n_test_curves_evaluation": int(prepared.X_test.shape[0]),
            "n_saved_fit_curves": int(prepared.X_train.shape[0]),
            "train_group_ids": sorted(set(prepared.train_group_ids)),
            "train_curve_ids": [list(item) for item in prepared.train_curve_ids],
            "test_group_ids": prepared.test_group_ids.tolist(),
            "test_curve_ids": [list(item) for item in prepared.test_curve_ids],
            "selected_kernel_start": str(best_kernel),
            "evaluation_kernel_fitted": result.fitted_kernel,
            "training_warnings": result.warnings,
            "elapsed_seconds": result.elapsed_seconds,
            "source_sha256": prepared.source_sha256,
            "external_reference_sha256": prepared.external_reference_sha256,
            "code_sha256": {
                str(path.relative_to(Path(__file__).parent)): sha256(path.read_bytes()).hexdigest()
                for path in sorted(Path(__file__).parent.rglob("*.py"))
            },
        },
    }


def train_rect1el_artifact() -> dict:
    base_dir = farfield_export_10ghz_1el_dir()
    filenames = list(farfield_export_10ghz_1el_filenames())
    prepared = prepare_data_rect1el(filenames, base_dir, random_state=RANDOM_STATE)
    result = train_and_evaluate(prepared, random_state=RANDOM_STATE)

    # Область допустимого инференса описывает весь набор разработки. Это
    # метаданные области применимости, а не данные, на которых обучается GPR.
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
    phi_cuts = sorted({float(item[2]) for item in prepared.train_curve_ids})
    domain = {
        "aperture_diameter_mm": 150.0,
        "training_positions_mm": [list(item) for item in positions],
        "phi_cut_values_deg": phi_cuts,
        "phi_cut_range_deg": [min(phi_cuts), max(phi_cuts)],
    }
    return _common_artifact("round1el", prepared, result, domain)


def save_model(artifacts: dict, output_filename: str) -> Path:
    """Сохраняет новую модель, не перезаписывая существующий артефакт молча."""
    model_dir = return_model_path()
    model_dir.mkdir(parents=True, exist_ok=True)
    output_path = model_dir / output_filename
    if output_path.exists():
        raise FileExistsError(f"Модель уже существует: {output_path}")
    joblib.dump(artifacts, output_path)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    # parser.add_argument("geometry", choices=("rect1el", "round1el", "round32", "all"), default="round32", nargs="?")
    parser.add_argument("geometry", choices=("rect1el", "round1el", "round32", "all"), default="all", nargs="?")
    parser.add_argument("--output", help="новое имя .joblib для одной выбранной геометрии")
    parser.add_argument("--check-data", action="store_true", help="round32: проверить данные без обучения и сохранения")
    parser.add_argument("--no-progress", action="store_true", help="round32: отключить индикатор прогресса")
    parser.add_argument("--tsv-dir", type=Path, help="round32: каталог исходных TSV")
    parser.add_argument("--farfield-root", type=Path, help="round32: каталог конфигураций FWM")
    args = parser.parse_args()
    if args.output and (args.geometry == "all" or Path(args.output).name != args.output or not args.output.endswith(".joblib")):
        parser.error("--output требует одну геометрию и имя файла .joblib без пути")

    if args.geometry != "round32" and (args.check_data or args.no_progress or args.tsv_dir or args.farfield_root):
        parser.error("--check-data, --no-progress, --tsv-dir и --farfield-root доступны только для round32")
    if args.geometry == "round32":
        from antarray.ml.round32.round32_data import prepare_data_round32
        from antarray.ml.round32.round32_experiment import PROJECT_ROOT, default_model_filename, default_settings
        from antarray.ml.round32.round32_training import train_round32_artifact

        settings = default_settings()
        filename = args.output or default_model_filename(settings)
        if not args.check_data and (return_model_path() / filename).exists():
            parser.error(f"Модель {filename} уже существует; выберите новое имя через --output")
        prepared, summary = prepare_data_round32(
            args.tsv_dir or PROJECT_ROOT / "tsv files",
            args.farfield_root or PROJECT_ROOT / "antarray/ml/fwm_exports/Farfield_Export_10GHz_32el_Random",
            settings=settings,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
        if args.check_data:
            print("Проверка завершена. Обучение и сохранение модели не выполнялись.")
            return
        artifact = train_round32_artifact(prepared, summary, settings=settings, progress=not args.no_progress)
        path = save_model(artifact, filename)
        print(json.dumps(artifact["training_info"], ensure_ascii=False, indent=2, default=str))
        print(f"Модель сохранена: {path.resolve()}")
        return

    jobs = []
    if args.geometry in ("rect1el", "all"):
        jobs.append((train_rect1el_artifact, args.output or "gpr_corrector_rect1el_v4.joblib"))
    if args.geometry in ("round1el", "all"):
        jobs.append((train_round1el_artifact, args.output or "gpr_corrector_round1el_v4.joblib"))

    for _, filename in jobs:
        if (return_model_path() / filename).exists():
            parser.error(f"Модель {filename} уже существует; выберите новое имя через --output")

    for build, filename in jobs:
        artifact = build()
        path = save_model(artifact, filename)
        print(json.dumps(artifact["training_info"], ensure_ascii=False, indent=2, default=str))
        print(f"Модель сохранена: {path.resolve()}")


if __name__ == "__main__":
    main()
