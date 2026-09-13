import sys
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Если скрипт запускается напрямую, убедимся, что корень проекта добавлен в sys.path
current_dir = Path(__file__).resolve().parent
project_root = current_dir
while project_root.name != 'antarray' and project_root != project_root.parent:
    project_root = project_root.parent
if project_root.name == 'antarray':
    project_root = project_root.parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

from antarray.ml.txtfile_load_and_parse import parse_txtfile
from antarray.ml.routes import farfield_export_10ghz_1el_dir, farfield_export_10ghz_1el_filenames

def load_fwm_pattern(filename):
    """Загрузка ДН из txt-файла FWM (Full-Wave Modeling)."""
    filepath = Path(filename)
    if not filepath.is_absolute():
        filepath = farfield_export_10ghz_1el_dir() / filepath
    if not filepath.exists():
        raise FileNotFoundError(filepath)

    df = parse_txtfile(filepath)
    theta = df['theta_deg'].to_numpy()
    phi = df['phi_deg'].to_numpy()
    grlz = df['gain_dbi'].to_numpy()
    return theta, phi, grlz

def get_cos_pattern(theta_deg):
    """Расчет косинусной диаграммы направленности, нормированной к максимуму в дБ
    
    Args:
        theta_deg: углы в градусах
    
    Returns:
        pattern_dB: нормированная диаграмма в дБ (максимум = 0 дБ)
    """
    theta_rad = np.radians(theta_deg)
    # Косинусная функция (только для передней полусферы -90° <= theta <= 90°)
    pattern = np.maximum(0, np.cos(theta_rad) * np.cos(theta_rad))  # Поэлементное сравнение с нулем для обрезки задней полусферы
    # Преобразование в дБ (линейная нормировка -> 10*log10)
    pattern = np.where(pattern > 0, pattern, 1e-10)  # нули -> малое значение для избежания -inf
    pattern_dB = 10 * np.log10(pattern)
    # Нормировка к максимуму (максимум = 0 дБ)
    pattern_dB = pattern_dB - np.max(pattern_dB)
    return pattern_dB

def plot_dn_slice(filename, phi_slice):
    """Построить одну ДН для заданного phi"""
    theta, phi, grlz = load_fwm_pattern(filename)
    
    # Фильтруем по нужному phi
    if phi_slice not in range(-90, 91):
        phi_slice = 0.0  # ограничение для корректного отображения
    tolerance = 0.1
    mask = np.abs(phi - phi_slice) < tolerance
    
    theta_filtered = theta[mask]
    grlz_filtered = grlz[mask]
    
    # Сортируем
    sort_idx = np.argsort(theta_filtered)
    theta_filtered = theta_filtered[sort_idx]
    grlz_filtered = grlz_filtered[sort_idx]
    
    # График
    plt.figure(figsize=(12, 8))
    plt.plot(theta_filtered, grlz_filtered, '-b', linewidth=2)
    plt.grid(True)
    plt.xlabel('θ, град.', fontsize=16)
    plt.ylabel('Realized Gain, дБи', fontsize=16)
    
    plt.tick_params(axis='both', which='major', labelsize=16)
    plt.xlim([-90, 90])
    plt.ylim[(-32, 7)]
    plt.xticks(np.arange(-90, 90 + 1, 10.0))
    plt.tight_layout()
    plt.show()

def plot_dn_slice_multiple(filenames, phi_slice, labels=None, normalize=True, add_cos_pattern=True):
    """Построить несколько ДН для заданного phi на одном графике
    
    Args:
        filenames: список имён файлов или один файл (строка)
        phi_slice: угол phi для фильтрации
        labels: список подписей для кривых (если None, будут использованы имена файлов)
        normalize: нормировать ли диаграммы к максимуму
        add_cos_pattern: добавить ли косинусную диаграмму
    """
    # Если передан один файл, преобразуем в список
    if isinstance(filenames, str):
        filenames = [filenames]
    
    # Если labels не передан, используем имена файлов
    if labels is None:
        labels = [Path(f).stem for f in filenames]
    
    # Цвета для разных кривых
    colors = ['tab:blue',
            'tab:orange',
            'tab:green',
            'tab:red',
            'tab:purple',
            'tab:brown',
            'tab:pink',
            'tab:gray',
            'tab:olive',
            'tab:cyan']
    
    # Фиксируем phi_slice если нужно
    if phi_slice not in range(-90, 91):
        phi_slice = 0.0
    
    tolerance = 10e-2
    
    # Создаём один график
    plt.figure(figsize=(14, 9))
    
    for idx, filename in enumerate(filenames):
        try:
            theta, phi, grlz = load_fwm_pattern(filename)
            
            # Фильтруем по нужному phi
            mask = np.abs(phi - phi_slice) < tolerance
            
            theta_filtered = theta[mask]
            grlz_filtered = grlz[mask]
            
            # Сортируем
            sort_idx = np.argsort(theta_filtered)
            theta_filtered = theta_filtered[sort_idx]
            grlz_filtered = grlz_filtered[sort_idx]
            
            # Нормировка к максимуму если указано
            if normalize:
                grlz_filtered = grlz_filtered - np.max(grlz_filtered)
            
            # Выбираем цвет (циклически, если файлов больше чем цветов)
            color = colors[idx % len(colors)]
            
            # Строим кривую
            plt.plot(theta_filtered, grlz_filtered, '-', 
                    linewidth=2, color=color, label=labels[idx])
            
        except Exception as e:
            print(f"Ошибка при обработке файла {filename}: {e}")
            continue
    
    # Добавляем косинусную диаграмму если указано
    if add_cos_pattern:
        theta = np.linspace(-90, 90, 181)
        cos_pattern = get_cos_pattern(theta)
        plt.plot(theta, cos_pattern, 'k--', linewidth=2.5, label=f'cos(θ)')
    
    # Настройки графика - после цикла
    plt.grid(True, alpha=0.3)
    plt.xlabel('θ, град.', fontsize=16)
    plt.ylabel('Realized Gain, дБ', fontsize=16)
    title = f'Парциальные диаграммы направленности в сечении φ={phi_slice}°'
    if normalize:
        title += ' (нормировано к максимуму)'  # В случае нормировки дополняем заголовок
    plt.title(title, fontsize=16)
    # plt.legend(fontsize=14, loc='best')
    plt.tick_params(axis='both', which='major', labelsize=14)
    plt.xlim([-90, 90])
    plt.xticks(np.arange(-90, 90 + 1, 10.0))
    plt.ylim([-9, 0.5])
    
    
    # Вычисляем min/max для вывода
    all_grlz = []
    for idx, filename in enumerate(filenames):
        try:
            theta, phi, grlz = load_fwm_pattern(filename)
            mask = np.abs(phi - phi_slice) < tolerance
            grlz_filtered = grlz[mask]
            if normalize:
                grlz_filtered = grlz_filtered - np.max(grlz_filtered)
            all_grlz.extend(grlz_filtered)
        except:
            pass
    
    if all_grlz:
        print(f"Max Gain: {np.max(all_grlz):.2f} дБ")
        print(f"Min Gain: {np.min(all_grlz):.2f} дБ")
        if normalize:
            print("Значения нормированы к максимуму")
        else:
            print("Значения не нормированы")

    plt.tight_layout()
    
    plt.show()

    

if __name__ == "__main__":
    # Вариант 1 - Одна кривая
    # fwm_file = '00_30.txt'
    # phi_slice = 90.0
    # plot_dn_slice(fwm_file, phi_slice)
    
    # Вариант 2 - Несколько кривых на одном графике с нормировкой и косинусной ДН
    files = farfield_export_10ghz_1el_filenames()
    
    # plot_dn_slice_multiple(filenames=files, phi_slice=90.0, labels=labels)
    
    # С нормировкой и косинусной диаграммой
    plot_dn_slice_multiple(
        filenames=files,
        phi_slice=0.0,
        normalize=True,           # Нормировка к максимуму
        add_cos_pattern=True      # Добавить косинусную диаграмму
    )
