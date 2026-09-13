import pandas as pd
import re
from pathlib import Path

'''
def parse_txtfile_v1(filepath):
    with open(filepath, 'r') as f:
        lines = f.readlines()

    data = []
    for line in lines[2:]:
        parts = line.split()
        # theta_deg = float(parts[0])
        phi_deg = float(parts[1])
        gain_dbi = float(parts[2])  # Abs(Grlz) [dBi]
        data.append([theta, phi, gain])

    arr = np.array(data)    
    return arr[:, 0], arr[:, 1], arr[:, 2]
'''

def parse_txtfile(filepath):
    """
    Столбцы: theta_deg, phi_deg, gain_dbi
    """
    # skiprows=2 - пропуск заголовка
    # sep='\s+' - обрабатывает произвольное количество пробелов
    df = pd.read_csv(
        filepath,
        sep=r'\s+',
        skiprows=2,
        usecols=[0, 1, 2],
        names=['theta_deg', 'phi_deg', 'gain_dbi'],
        engine='python'  # м.б. engine = 'c' попробовать?
    )
    
    # Защита от битых строк (экспорт FWM иногда добавляет пустые строки в конец)
    df = df.dropna().astype({'theta_deg': 'float64', 'phi_deg': 'float64', 'gain_dbi': 'float64'})
    return df


def extract_coord_from_filename(filename):
    pattern = r'^(\d+\.?\d*)\.txt$'  # pattern для названий имен файлов ('целое или дробное число, которое может нач-ся с нулей.txt')
    match = re.search(pattern, Path(filename).name)
    if not match:
        raise ValueError(f'Не удалось выполнить парсинг имени txt-файла: {filename}')
    return float(match.group(1))  # Извлекает содержимое первых скобок из pattern


def extract_data_from_filename_round1el(filename):
    """Парсит имя файла, возвращает delta_x, delta_y, phi_cut.
    Ожидаемый формат имени: AA_BB_CCC.txt
    Координаты могут быть целыми или дробными, со знаком минус.
    Примеры: 00_05_090.txt, -12.6_33.4_000.txt
    """
    pattern = r'^(-?\d+(?:\.\d+)?)_(-?\d+(?:\.\d+)?)_(\d{3})\.txt$'
    match = re.search(pattern, Path(filename).name)
    if not match:
        raise ValueError(f'Не удалось выполнить парсинг имени txt-файла '
                         f'RoundAperture1el: {filename}')

    delta_x = float(match.group(1))
    delta_y = float(match.group(2))
    phi_cut = int(match.group(3))
    return delta_x, delta_y, phi_cut


def extract_coord_from_filename_round1el(filename):
    """Обратносовместимое имя функции разбора круглого набора."""
    return extract_data_from_filename_round1el(filename)

if __name__ == '__main__':
    # print(parse_txtfile('antarray/ml/09.txt'))
    # print(extract_coord_from_filename('10.txt'))
    print(extract_data_from_filename_round1el('-03_-01_000.txt'))

'''
output:  
    theta_deg  phi_deg  gain_dbi
0         0.0      0.0     7.247
1         5.0      0.0     7.164
2        10.0      0.0     6.966
3        15.0      0.0     6.644
4        20.0      0.0     6.191
..        ...      ...       ...
67      -25.0      0.0     6.139
68      -20.0      0.0     6.543
69      -15.0      0.0     6.861
70      -10.0      0.0     7.089
71       -5.0      0.0     7.220

[72 rows x 3 columns]
10.0
'''
