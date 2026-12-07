import numpy as np


RECT_FEATURE_COLS = ["x1_norm"]
ROUND_FEATURE_COLS = ["x_norm", "y_norm", "sin_phi_cut", "cos_phi_cut"]


def build_rect_feature_row(x1_mm: float, aperture_width_mm: float = 100.0) -> dict[str, float]:
    center = aperture_width_mm / 2.0
    if center <= 0.0:
        raise ValueError("Ширина апертуры должна быть положительной")
    return {"x1_norm": (float(x1_mm) - center) / center}


def build_round_feature_row(
    delta_x_mm: float,
    delta_y_mm: float,
    phi_cut_deg: float,
    aperture_diameter_mm: float = 150.0,
) -> dict[str, float]:
    radius = aperture_diameter_mm / 2.0
    if radius <= 0.0:
        raise ValueError("Диаметр апертуры должен быть положительным")
    phi = np.deg2rad(float(phi_cut_deg))
    return {
        "x_norm": float(delta_x_mm) / radius,
        "y_norm": float(delta_y_mm) / radius,
        "sin_phi_cut": float(np.sin(phi)),
        "cos_phi_cut": float(np.cos(phi)),
    }

# --- Функции, относящиеся к прямоугольной апертуре ---
def add_features(df, aperture_width=100.0):
    """
    Добавляет признаки для дальнейшего обучения.
    
    Признаки:
    1. x1_norm          - нормированная координата излучателя [-1, 1]
    2. sin_theta        - синус угла места (учет периодичности)
    3. cos_theta        - косинус угла места (учет симметрии ДН)
    """
    df = df.copy()
    center = aperture_width / 2.0
    
    # Нормализация ккординаты х1 к центру апертуры
    df['x1_norm'] = (df['x1'] - center) / center
    
    # Тригонометрические преобразования - для учета периодичности ДН.
    # Тригонометрические функции библиотеки NumPy 
    # (np.sin(), np.cos()) по стандарту принимают значения исключительно в радианах
    theta_rad = np.deg2rad(df['theta_deg'])
    df['sin_theta'] = np.sin(theta_rad)
    df['cos_theta'] = np.cos(theta_rad)
    
    return df


def add_features_short(df, aperture_width=100.0):
    """
    Добавляет только один признак для дальнейшего обучения.
    Признаки:
    1. x1_norm          - нормированная координата излучателя [-1, 1]
    """
    df = df.copy()
    center = aperture_width / 2.0
    
    # Нормализация ккординаты х1 к центру апертуры
    df['x1_norm'] = (df['x1'] - center) / center

    return df
# -----------------------------------------------------

# --- Функции, относящиеся к круглой апертуре ---
'''
В чем проблема «сырых» углов (в радианах или градусах)?
Главная проблема — это разрыв непрерывности на стыке круга.
В градусах: угол 359° и угол 1° геометрически находятся в 2° друг от друга. 
Но для модели разница между ними составит 358.

В радианах: угол 3.14 (pi) и -3.14 (-pi) — это практически одно и то же 
направление (граница круга), но для алгоритма разница между ними огромна 
(6.28). Модель решит, что эти точки максимально далеки друг от друга, 
что полностью сломает логику обучения.

Как правильно готовить угловые данные для ML?
Лучший способ — перевести углы в радианы, а затем разложить их на синус и косинус.
Это превратит одномерный угол в две непрерывные координаты на плоскости: x и y.
'''
def add_features_round1el(df, aperture_diameter=150.0):
    """
    Добавляет признаки для дальнейшего обучения модели
    на круглой апертуре FWM:
    1. x_norm, y_norm - декартовы координаты, нормированные на радиус апертуры.
    Они непрерывны, в том числе в центре апертуры, где азимут положения не определён.
    phi_cut - сечение ДН, ML-модели нужно показать периодичность пространства
    значений шкалы phi_cut (от 0 до 360 град) -> добавляем связку:
    2. sin(phi_cut)
    3. cos(phi_cut)
    НО: в нашей работе phi от -180 до 180
    """
    df = df.copy()
    radius = 0.5 * aperture_diameter
    if radius <= 0:
        raise ValueError("Диаметр апертуры должен быть положительным")
    phi_cut_rad = np.deg2rad(df['phi_cut'])

    df['x_norm'] = df['delta_x'] / radius
    df['y_norm'] = df['delta_y'] / radius
    df['sin_phi_cut'] = np.sin(phi_cut_rad)
    df['cos_phi_cut'] = np.cos(phi_cut_rad)

    return df


# Примечание: если будут разные сечения phi_cut, 
# добавить sin_phi/cos_phi для него аналогично - done.
if __name__=='__main__':
    from antarray.ml.single_element.build_dataset import build_dataset_round1el
    from antarray.ml.common.routes import farfield_export_10ghz_round1el_filenames, farfield_export_10ghz_round1el_dir

    file_list = farfield_export_10ghz_round1el_filenames()
    base_dir = farfield_export_10ghz_round1el_dir()
    print(add_features_round1el(build_dataset_round1el(file_list=file_list, base_dir=base_dir)))
 
