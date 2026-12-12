"""Обучение модели парциального реализованного усиления."""
import argparse
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

from time import perf_counter

import joblib
import numpy as np
from scipy.spatial.distance import pdist
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.gaussian_process.kernels import Matern
from sklearn.model_selection import GroupKFold

from antarray.ml.common.train_and_eval import _build_estimator
from antarray.ml.round32.array2d_data import (
    FWM_DIR, MODEL_KIND, MODEL_PATH, PHI, SCAN_DIRECTIONS, SETTINGS, THETA, TSV_DIR,
    analytical_map, blend_total_pattern, find_files, find_port_map_root, normalize_pattern,
    read_fwm_map, read_port_gain, scalar_sum_pattern,
)
from antarray.ml.round32.array2d_error_map import total_error_scores
from antarray.ml.round32.round32_data import build_environment_features, load_array_geometry
from antarray.ml.round32.round32_worst_cases import selected_configurations


@dataclass(frozen=True)
class KernelCandidate:
    """Параметры модели для одного прогона групповой проверки."""

    factor: float | None
    nu: float = 1.5
    alpha: float = 1e-5
    components: int | None = None


def estimator(X, factor, *, nu=1.5, alpha=1e-5, components=None, scale_targets=None):
    """Собирает GPR с фиксированным общим масштабом ядра."""
    pipeline = _build_estimator(X.shape[1], 42).set_params(gpr__optimizer=None, gpr__alpha=alpha)
    if components is not None:
        pipeline.steps.insert(1, ("pca", PCA(n_components=components, svd_solver="full")))
    scaled = clone(pipeline[:-1]).fit_transform(X)
    distance = float(np.median(pdist(scaled)))
    if factor is None:
        # Ищем масштаб на прореженной угловой сетке, затем обучаемся на полном выходе.
        proxy = clone(pipeline).set_params(
            gpr__kernel=Matern(distance, (0.25 * distance, 4.0 * distance), nu),
            gpr__optimizer="fmin_l_bfgs_b",
            gpr__n_restarts_optimizer=1,
        )
        proxy.fit(X, scale_targets)
        length_scale = proxy.named_steps["gpr"].kernel_.length_scale
    else:
        length_scale = factor * distance
    return pipeline.set_params(gpr__kernel=Matern(length_scale, "fixed", nu))


def fit_candidate(X, y, candidate):
    """Обучает кандидата на всех угловых точках переданной части данных."""
    proxy_targets = None
    if candidate.factor is None:
        proxy_targets = y.reshape(-1, len(PHI), len(THETA))[:, ::15, ::15].reshape(len(X), -1)
    return estimator(X, **asdict(candidate), scale_targets=proxy_targets).fit(X, y)


def select_total_parameters(X, y, groups, geometries, settings, *, extended=False):
    """Подбирает ядро и вес GPR по суммарным ДН внутри CV."""
    seeds = tuple(geometries)
    references, baselines, baseline_scores = {}, {}, {}
    for scan in SCAN_DIRECTIONS:
        files = find_files(ids=seeds, theta_0=scan[0], phi_0=scan[1])
        for seed in seeds:
            key = (seed, scan)
            references[key] = read_fwm_map(files[seed][".txt"])
            baselines[key] = analytical_map(geometries[seed], theta_0=scan[0], phi_0=scan[1])
        scores = np.array([total_error_scores(references[seed, scan], baselines[seed, scan]) for seed in seeds])
        baseline_scores[scan] = (float(scores[:, 0].mean()), float(scores[:, 1].max()))

    weights = (0.25, 0.5, 0.75, 1.0)
    groups = np.asarray(groups)
    candidates = []
    grid = [KernelCandidate(factor) for factor in (0.25, 0.5, 1.0, 2.0, 4.0)]
    if extended:
        more = (KernelCandidate(*params) for params in product(
            (0.5, 1., 2.), (0.5, 1.5, 2.5), (1e-5, 1e-2), (None, 16),
        ))
        grid.extend(candidate for candidate in more if candidate not in grid)
        grid.extend(KernelCandidate(None, components=n) for n in (None, 16))
    for number, candidate in enumerate(grid, 1):
        scores = {scan: {weight: [] for weight in weights} for scan in SCAN_DIRECTIONS}
        for tr, val in GroupKFold(5).split(X, groups=groups):
            pipeline = fit_candidate(X[tr], y[tr], candidate)
            gain = pipeline.predict(X[val]).reshape(len(val), len(PHI), len(THETA))
            for seed in np.unique(groups[val]):
                port_gain = gain[groups[val] == seed]
                for scan in SCAN_DIRECTIONS:
                    ref, base = references[seed, scan], baselines[seed, scan]
                    gpr = scalar_sum_pattern(port_gain, geometries[seed], settings.frequency_hz, scan)
                    for weight in weights:
                        prediction = blend_total_pattern(base, gpr, weight)
                        scores[scan][weight].append(total_error_scores(ref, prediction))
        rankings = {}
        for scan, by_weight in scores.items():
            base_mae, base_max = baseline_scores[scan]
            rankings[scan] = {}
            for weight, values in by_weight.items():
                values = np.asarray(values)
                mae, peak = float(values[:, 0].mean()), float(values[:, 1].max())
                improves_both = mae < base_mae and peak < base_max
                rankings[scan][weight] = (not improves_both, peak / base_max, mae / base_mae, weight, mae, peak)

        # При theta_0=0 фазы возбуждения одинаковы для всех phi_0.
        broadside = [scan for scan in SCAN_DIRECTIONS if scan[0] == 0]
        broadside_weight = min(weights, key=lambda weight: (
            sum(rankings[scan][weight][0] for scan in broadside),
            max(rankings[scan][weight][1] for scan in broadside),
            np.mean([rankings[scan][weight][2] for scan in broadside]),
        ))
        chosen = {
            scan: by_weight[broadside_weight] if scan in broadside else min(by_weight.values())
            for scan, by_weight in rankings.items()
        }
        ranks = list(chosen.values())
        key = (sum(rank[0] for rank in ranks),
               max(rank[1] for rank in ranks), np.mean([rank[2] for rank in ranks]))
        candidates.append((key, asdict(candidate), chosen))
        print(f"CV {number}/{len(grid)} {candidate}: обе метрики лучше аналитики для "
              f"{len(SCAN_DIRECTIONS) - key[0]} из {len(SCAN_DIRECTIONS)} пар", flush=True)

    _, params, chosen = min(candidates, key=lambda candidate: candidate[0])
    total_weights = {scan: rank[3] for scan, rank in chosen.items()}
    for scan, (_, _, _, weight, mae, peak) in chosen.items():
        base_mae, base_max = baseline_scores[scan]
        print(f"CV {scan}, w={weight:g}: MAE {base_mae:.4f} → {mae:.4f} дБ, "
              f"max |Δ| {base_max:.4f} → {peak:.4f} дБ")
    return KernelCandidate(**params), total_weights, candidates


def main():
    """Проверяет парциальные ДН или обучает и сохраняет модель усиления излучателей."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-data", action="store_true")
    parser.add_argument("--select-total", action="store_true",
                        help="Подбирать параметры по суммарным ДН на проверочных разбиениях")
    parser.add_argument("--extended", action="store_true", help="Расширенный поиск параметров по MAE и max |Δ| суммарных ДН")
    parser.add_argument("--output", type=Path, default=MODEL_PATH)
    args = parser.parse_args()
    started = perf_counter()
    settings = SETTINGS
    configs = selected_configurations(TSV_DIR, find_port_map_root(FWM_DIR.parent), settings.train_ids, settings)
    if not args.check_data and args.output.exists():
        parser.error(f"Модель уже существует. Укажите новый --output: {args.output}")
    features, targets, groups, hashes, geometries = [], [], [], {}, {}
    for cfg in configs:
        geo = load_array_geometry(cfg.tsv_path, settings)
        if geo.geometry_sha256 in hashes:
            raise ValueError(f"Повтор обучающей геометрии: {cfg.config_id}")
        hashes[geo.geometry_sha256] = cfg.config_id
        geometries[cfg.config_id] = geo.xy_m
        gain = read_port_gain(cfg)
        targets.append(gain.reshape(len(gain), -1))
        features.append(build_environment_features(geo.xy_m, settings)[0])
        groups.extend([cfg.config_id] * len(gain))
    X, y = np.concatenate(features), np.concatenate(targets)
    print(f"Парциальные ДН по Abs(Grlz): {len(configs)} решёток, {len(X)} портов; X={X.shape}, y={y.shape}")
    if args.check_data:
        return
    total_weights = {}
    if args.select_total or args.extended:
        candidate, total_weights, results = select_total_parameters(X, y, groups, geometries, settings, extended=args.extended)
    else:
        results = []
        for factor in (0.5, 1., 2.):
            scores = []
            for tr, val in GroupKFold(5).split(X, groups=groups):
                model = estimator(X[tr], factor).fit(X[tr], y[tr])
                shape = (len(val), len(PHI), len(THETA))
                predicted = normalize_pattern(model.predict(X[val]).reshape(shape))
                reference = normalize_pattern(y[val].reshape(shape))
                delta = np.abs(predicted - reference)
                scores.append((float(delta.max()), float(delta.mean())))
            results.append((max(v[0] for v in scores), np.mean([v[1] for v in scores]), factor))
            print(f"Масштаб ×{factor:g}: max |Δ|={results[-1][0]:.4f}, MAE={results[-1][1]:.4f} дБ", flush=True)
        candidate = KernelCandidate(min(results)[2])
    print(f"Итоговый кандидат: {candidate}", flush=True)
    model = fit_candidate(X, y, candidate)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("xb") as file:
        joblib.dump(dict(kind=MODEL_KIND, pipeline=model, settings=asdict(settings),
                         cuts=PHI, theta=THETA, training_geometries=hashes, cv=results,
                         total_weights=total_weights, scale_factor=candidate.factor, kernel_candidate=asdict(candidate)), file)
    print(f"Модель сохранена: {args.output}. Время: {perf_counter() - started:.1f} с")


if __name__ == "__main__":
    main()
