import pandas as pd
from pathlib import Path

try:
    from .txtfile_load_and_parse import (
        parse_txtfile,
        extract_coord_from_filename,
        extract_data_from_filename_round1el,
    )
except ImportError:  # pragma: no cover - запуск файла как скрипта
    from txtfile_load_and_parse import (
        parse_txtfile,
        extract_coord_from_filename,
        extract_data_from_filename_round1el,
    )


def build_dataset(file_list, base_dir):
    """
    Собирает все текстовые файлы экспорта в единый DataFrame.
    Добавляет столбец x1 для последующего разделения выборки.
    x1 - расстояние от левого края апертуры до середины излучателя.
    """
    frames = []
    for fname in file_list:
        # .resolve() - позволяет получит абсолютный путь файла
        fpath = str(Path(base_dir).joinpath(fname).resolve())
        df = parse_txtfile(fpath)
        x1 = extract_coord_from_filename(fname)
        df['x1'] = x1
        df['source_file'] = str(fname)
        frames.append(df)
    # print(fpath)

    return pd.concat(frames, ignore_index=True)


def build_dataset_round1el(file_list, base_dir):
    """
    Собирает все текстовые файлы экспорта в единый DataFrame.
    Добавляет столбец x1 для последующего разделения выборки.
    delta_x - расстояние от центра круглой апертуры до середины излучателя по оси X.
    delta_y - расстояние от центра круглой апертуры до середины излучателя по оси Y.
    phi_cut - сечение, направление, с которого мы смотрим на ДН.
    """
    frames = []
    for fname in file_list:
        fpath = str(Path(base_dir).joinpath(fname).resolve())
        df = parse_txtfile(fpath)
        delta_x, delta_y, phi_cut = extract_data_from_filename_round1el(fname)
        df['delta_x'] = delta_x
        df['delta_y'] = delta_y
        df['phi_cut'] = phi_cut
        df['source_file'] = str(fname)
        frames.append(df)

    return pd.concat(frames, ignore_index=True)


if __name__ == "__main__":
    '''
    from routes import (
        farfield_export_10ghz_1el_dir,
        farfield_export_10ghz_1el_filenames,
    )

    file_list = farfield_export_10ghz_1el_filenames()
    base_dir = farfield_export_10ghz_1el_dir()
    print(build_dataset_df(file_list=file_list, base_dir=base_dir))
    '''

    from routes import (
        farfield_export_10ghz_round1el_dir,
        farfield_export_10ghz_round1el_filenames,
    )
    file_list = farfield_export_10ghz_round1el_filenames()
    base_dir = farfield_export_10ghz_round1el_dir()
    print(build_dataset_round1el(file_list=file_list, base_dir=base_dir))
    
