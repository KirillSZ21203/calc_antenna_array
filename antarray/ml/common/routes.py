from pathlib import Path

ML_ROOT = Path(__file__).resolve().parents[1]
FWM_EXPORT_ROOT = ML_ROOT / "fwm_exports"


def return_base_path():
    return ML_ROOT


def farfield_export_10ghz_1el_dir():
    base_path = return_base_path()
    # Используем / для объединения путей (pathlib сам поставит нужные слэши для Windows)
    target_dir = FWM_EXPORT_ROOT / "Farfield_Export_10GHz_1el"
    
    return target_dir


def farfield_export_10ghz_round1el_dir():
    base_path = return_base_path()
    target_dir = FWM_EXPORT_ROOT / "Farfield_Export_10GHz_Round1el"
    
    return target_dir


def farfield_export_10ghz_2el_dir():
    base_path = return_base_path()
    target_dir = FWM_EXPORT_ROOT / "Farfield_Export_10GHz_2el"

    return target_dir


def return_model_path():
    base_path = return_base_path()
    model_dir = base_path / "models"
    return model_dir


def farfield_export_10ghz_1el_filenames():
    return [f'{num:02d}.txt' for num in range(9, 92, 1)]


def farfield_export_10ghz_round1el_filenames():
    folder = farfield_export_10ghz_round1el_dir()
    if not folder.exists() or not folder.is_dir():
        raise FileNotFoundError(f'Папка не найдена: {folder}')

    return sorted(
        [f.name for f in folder.iterdir() if f.is_file() and f.suffix.lower() == '.txt']
    )

'''
def farfield_export_10ghz_rect2el_filenames():
    pass
    folder = farfield_export_10ghz_2el_dir()
    if not folder.exists() or not folder.is_dir():
        raise FileNotFoundError(f'Папка не найдена: {folder}')
    
    return sorted(
        [f.name for f in folder.iterdir() if f.is_file() and f.suffix.lower() == '.txt']
    )
'''


if __name__=='__main__':
    print(return_base_path())
    print(f"Путь к папке: {farfield_export_10ghz_1el_dir()}")
    # print(f"Названия имен файлов: {farfield_export_10ghz_1el_filenames()}")
    # print(f"Названия имен файлов: {farfield_export_10ghz_round1el_filenames()}")
    round1el_filenames = list(farfield_export_10ghz_round1el_filenames())
    for filename in round1el_filenames:
        print(filename)

    """
    Получить все имена файлов из папки
    import os

    folder_path = farfield_export_10ghz_round1el_dir()
    files = [f for f in os.listdir(folder_path) if os.path.isfile(os.path.join(folder_path, f))]
    for file in files:
        print(file)
    """
