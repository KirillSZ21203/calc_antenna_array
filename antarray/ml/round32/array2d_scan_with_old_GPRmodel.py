"""Проверка переноса поправки GPR для луча по нормали на другое фазирование."""
import argparse
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np

from antarray.ml.round32.array2d_data import (
    FLOOR_DB, FWM_DIR, PHI, SETTINGS, THETA, analytical_map, find_files,
    geometry_features, load_array_geometry, model_data_options, read_fwm_map, scan_tag,
)
from antarray.ml.round32.array2d_error_map import find_max_error
from antarray.ml.round32.array2d_inference import plot_maps
from antarray.ml.round32.array2d_train import normalize_maps


DEFAULT_MODEL = Path(__file__).resolve().parents[1] / "models/gpr_round32_total2d_phi1_v4_min_max_delta.joblib"
INFERENCE_SEED = "seed01"
THETA_0, PHI_0 = 45, 90
INFERENCE_PHI = None  # По умолчанию сечение проходит через направление фазирования.
MIN_FWM_DB = -25.0
THETA_MIN_DEG, THETA_MAX_DEG = -80, 80


def compare_scan(artifact, seed, theta_0, phi_0):
    # Фазирование относится к аналитике. Поправку берём из модели луча по нормали.
    options = model_data_options(artifact, 0, 0)
    if (artifact["frequency_hz"] != SETTINGS.frequency_hz
            or artifact["analytical_floor_db"] != FLOOR_DB
            or artifact["features"] != "sorted x,y in m"):
        raise ValueError("Модель использует другую частоту, признаки или нижнюю границу аналитической ДН")
    tag = scan_tag(theta_0, phi_0)
    seed_dir = FWM_DIR / f"{seed}_scans"
    directory = FWM_DIR
    if (theta_0, phi_0) != (0, 0):
        pattern = f"round32_D150_{seed}_*_{tag}.txt"
        if any(seed_dir.glob(pattern)):
            if any(FWM_DIR.glob(pattern)) or any((FWM_DIR / tag).glob(f"round32_D150_{seed}_*.txt")):
                raise ValueError(f"Экспорт {seed} для {tag} найден в нескольких каталогах")
            directory = seed_dir
    files = find_files(fwm_dir=directory, ids=(seed,), theta_0=theta_0, phi_0=phi_0)[seed]
    geometry = load_array_geometry(files[".tsv"], SETTINGS)
    baseline = analytical_map(geometry.xy_m, theta_0=theta_0, phi_0=phi_0)
    features = geometry_features(geometry.xy_m)[None, :]
    correction = artifact["pipeline"].predict(features)
    if correction.shape != (1, baseline.size) or not np.isfinite(correction).all():
        raise ValueError("Размер или значения поправки несовместимы с картой ДН")
    corrected = normalize_maps(baseline + correction.reshape(baseline.shape))
    reference = read_fwm_map(files[".txt"], use_components=options["use_components"])
    return baseline, corrected, reference, files[".txt"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--seed", default=INFERENCE_SEED)
    parser.add_argument("--theta-0", type=int, default=THETA_0)
    parser.add_argument("--phi-0", type=int, default=PHI_0)
    parser.add_argument("--phi", type=int, default=INFERENCE_PHI)
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()
    phi = args.phi_0 if args.phi is None else args.phi
    if phi not in PHI:
        parser.error("Выберите сечение phi на сетке модели от −90 до 90°")
    artifact = joblib.load(args.model)
    baseline, corrected, reference, path = compare_scan(artifact, args.seed, args.theta_0, args.phi_0)
    cut = np.flatnonzero(PHI == phi).item()
    indices = np.flatnonzero((THETA >= THETA_MIN_DEG) & (THETA <= THETA_MAX_DEG))
    group = "геометрия входила в обучение" if args.seed in artifact["train_ids"] else "геометрия вне обучения"
    title = f"{args.seed}, сканирование ({args.theta_0}°, {args.phi_0}°)"
    print(f"{title}, {group}\nМодель: {args.model}\nЭталон: {path}")
    print(f"Максимум по карте при FWM ≥ {MIN_FWM_DB:g} дБ и θ от {THETA_MIN_DEG}° до {THETA_MAX_DEG}°")
    for label, prediction in (("Аналитика", baseline), ("Аналитика + поправка GPR", corrected)):
        error = np.abs(prediction - reference)
        point = find_max_error(error, indices, reference, MIN_FWM_DB)
        maximum = "нет точек выше порога"
        if point is not None:
            p, t = point
            maximum = f"{error[p, t]:.4f} дБ при φ={PHI[p]:g}°, θ={THETA[t]:g}°"
        print(f"{label}: MAE всей карты={error.mean():.4f} дБ, "
              f"MAE сечения φ={phi}° (θ в заданных границах)={error[cut, indices].mean():.4f} дБ, "
              f"макс. |Δ|={maximum}")
    if not args.no_show:
        fig, ax = plt.subplots(layout="constrained")
        ax.plot(THETA, reference[cut], color="black", label="FWM")
        ax.plot(THETA, baseline[cut], label="Аналитика")
        ax.plot(THETA, corrected[cut], label="Аналитика + поправка GPR для луча по нормали")
        ax.set(title=f"{title}\nКруглая ФАР, 32 элемента, 10 ГГц, сечение φ={phi}°",
               xlabel="θ, град", ylabel="Нормированная ДН, дБ", xlim=(THETA_MIN_DEG, THETA_MAX_DEG))
        ax.grid()
        ax.legend()
        plot_maps(corrected, title)
        plt.show()


if __name__ == "__main__":
    main()
