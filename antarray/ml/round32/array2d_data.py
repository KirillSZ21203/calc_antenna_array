"""Данные суммарной 2D ДН: одна геометрия и одна карта на решётку."""
from pathlib import Path
import re
import numpy as np
from scipy.constants import c

from antarray.arrayfactor import PhaseCalculator
from antarray.ml.round32.round32_data import load_array_geometry, parse_round32_name
from antarray.ml.round32.round32_experiment import PROJECT_ROOT, Round32Settings

# TRAIN_IDS = tuple(f"seed{i:02d}" for i in range(1, 12))
TRAIN_IDS = tuple(
    f"seed{i:02d}"
    for i in range(1, 12)
    if i != 6
)
HOLDOUT_IDS = tuple(f"seed{i:02d}" for i in range(12, 15))
SCAN_DIRECTIONS = tuple((theta, phi) for theta in (0, 45, 90) for phi in (0, 45, 90))
PHI_STEP = 1
PHI = np.arange(-90., 91., PHI_STEP)
THETA = np.arange(-90., 91.)
TSV_DIR = PROJECT_ROOT / "tsv files"
FWM_DIR = PROJECT_ROOT / "antarray/ml/fwm_exports/Farfield_Export_10GHz_32el_Random/3D_Patterns"
SETTINGS = Round32Settings(include_edge_distance=False, train_ids=TRAIN_IDS, holdout_ids=HOLDOUT_IDS)
FLOOR_DB = -50.0


def scan_tag(theta_0, phi_0):
    """Суффикс имени экспорта и модели для направления луча."""
    if not 0 <= theta_0 <= 90 or not -90 <= phi_0 <= 90:
        raise ValueError("Углы сканирования должны быть в диапазонах theta_0=0...90°, phi_0=−90...90°")
    return f"scan_theta{theta_0:g}_phi{phi_0:g}"


def scan_model_path(theta_0, phi_0):
    return PROJECT_ROOT / "antarray/ml/models" / f"gpr_round32_total2d_{scan_tag(theta_0, phi_0)}_v1.joblib"


def inference_model_path(theta_0, phi_0):
    """Для старых опытов по нормали сохраняем прежний путь до появления новой модели."""
    path = scan_model_path(theta_0, phi_0)
    if (theta_0, phi_0) == (0, 0) and not path.exists():
        legacy = path.with_name("gpr_round32_total2d_phi1_v4_min_max_delta.joblib")
        if legacy.is_file():
            return legacy
    return path


def model_data_options(artifact, theta_0, phi_0):
    """Согласует направление и состав эталона с сохранённой моделью."""
    if (artifact.get("kind") != "round32_total2d"
            or not np.array_equal(artifact["phi_deg"], PHI)
            or not np.array_equal(artifact["theta_deg"], THETA)):
        raise ValueError("Несовместимая модель или угловая сетка")
    saved_scan = tuple(artifact.get("scan_angles_deg", (0, 0)))
    if saved_scan != (theta_0, phi_0):
        raise ValueError(
            f"Модель обучена для (theta_0, phi_0)={saved_scan}, запрошено {(theta_0, phi_0)}"
        )
    return {"theta_0": theta_0, "phi_0": phi_0,
            "use_components": artifact.get("use_fwm_components", False),
            "training_geometries": artifact.get("training_geometries", {})}


def geometry_features(xy):
    """Канонический порядок центров исключает зависимость от строк TSV файлов."""
    xy = np.asarray(xy, float)
    if xy.shape != (32, 2) or not np.isfinite(xy).all():
        raise ValueError("Ожидаются координаты 32 элементов в метрах")
    return xy[np.lexsort((xy[:, 1], xy[:, 0]))].ravel()


def analytical_map(xy, theta=THETA, phi=PHI, *, theta_0=0, phi_0=0):
    """ДН по мощности с cos(theta) и фазированием в направлении (theta_0, phi_0)."""
    xy = np.asarray(xy, float)
    t, p = np.meshgrid(np.deg2rad(theta), np.deg2rad(phi))
    u, v = np.sin(t) * np.cos(p), np.sin(t) * np.sin(p)
    phase = (2 * np.pi * SETTINGS.frequency_hz / c) * (u[..., None] * xy[:, 0] + v[..., None] * xy[:, 1])
    phase += PhaseCalculator(xy[:, 0], xy[:, 1], SETTINGS.frequency_hz).getPhase(phi_0, theta_0)
    power = np.abs(np.exp(1j * phase).mean(axis=-1)) ** 2 * np.clip(np.cos(t), 0, None)
    db = 10 * np.log10(np.maximum(power, 10 ** (FLOOR_DB / 10)))
    return db - db.max()


def read_fwm_map(path, theta=THETA, phi=PHI, *, use_components=False):
    """Извлекает значения на исходной сетке theta и phi без перестановки углов."""
    path = Path(path)
    with path.open(encoding="utf-8-sig") as file:
        fields = re.findall(r"([^\[]+)\[([^\]]+)\]", file.readline())
    by_name = {"".join(name.split()): (i, unit.strip().lower()) for i, (name, unit) in enumerate(fields)}
    names = ("Abs(Theta)", "Abs(Phi)") if use_components else ("Abs(Dir.)",)
    for name in names:
        if name not in by_name or by_name[name][1] != "dbi":
            raise ValueError(f"В экспорте нужен столбец {name} в дБи: {path}")
    columns = (0, 1, *(by_name[name][0] for name in names))
    values = np.loadtxt(path, skiprows=2, usecols=columns, ndmin=2)
    if not np.isfinite(values).all():
        raise ValueError(f"NaN/inf в {path}")
    # Все Abs только целые градусы; дубли не допускаются.
    angles = values[:, :2]
    if not np.allclose(angles, np.rint(angles), rtol=0, atol=1e-7):
        raise ValueError(f"Угловая сетка не целочисленная: {path}")
    gain_db = values[:, 2]
    if use_components:
        # 10 log10(10**(Theta/10) + 10**(Phi/10)) без округления в линейной шкале.
        db_factor = np.log(10.0) / 10.0
        gain_db = np.logaddexp(values[:, 2] * db_factor, values[:, 3] * db_factor) / db_factor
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
    tag = scan_tag(theta_0, phi_0)
    fwm_dir = Path(fwm_dir)
    tsv_dir = Path(tsv_dir)
    for directory in (tsv_dir, fwm_dir):
        if not directory.is_dir():
            raise FileNotFoundError(f"Нет папки: {directory}")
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
    missing = [f"{seed}: {ext}" for seed in ids for ext in (".tsv", ".txt") if ext not in result.get(seed, {})]
    if missing:
        raise FileNotFoundError(f"Не хватает данных для {tag}: " + ", ".join(missing))
    return result


def prepare_dataset(tsv_dir=TSV_DIR, fwm_dir=None, ids=TRAIN_IDS + HOLDOUT_IDS, *,
                    theta_0=0, phi_0=0, use_components=False, training_geometries=None):
    if fwm_dir is None:
        fwm_dir = FWM_DIR
    registry = find_files(tsv_dir, fwm_dir, ids, theta_0=theta_0, phi_0=phi_0)
    X, y, baselines, references, seen = [], [], [], [], {}
    for seed in ids:
        files = registry[seed]
        geometry = load_array_geometry(files[".tsv"], SETTINGS)
        if training_geometries and geometry.geometry_sha256 in training_geometries:
            train_seed = training_geometries[geometry.geometry_sha256]
            raise ValueError(f"Геометрия проверочной решётки {seed} совпадает с обучающей {train_seed}")
        if geometry.geometry_sha256 in seen:
            raise ValueError(f"Одинаковая геометрия {seed} и {seen[geometry.geometry_sha256]}")
        seen[geometry.geometry_sha256] = seed
        x = geometry_features(geometry.xy_m)
        base = analytical_map(geometry.xy_m, theta_0=theta_0, phi_0=phi_0)
        reference = read_fwm_map(files[".txt"], use_components=use_components)
        X.append(x)
        y.append((reference - base).ravel())
        baselines.append(base)
        references.append(reference)
    return {"ids": tuple(ids), "X": np.asarray(X), "y": np.asarray(y),
            "baseline": np.asarray(baselines), "reference": np.asarray(references), "files": registry,
            "geometry_by_hash": seen}


if __name__ == "__main__":
    from antarray.ml.round32.array2d_inference import main
    main()
