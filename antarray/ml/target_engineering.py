import numpy as np

try:
    from .pattern_model import DEFAULT_POWER_FLOOR_DB, correction_target_db
except ImportError:  # pragma: no cover - запуск файла как скрипта
    from pattern_model import DEFAULT_POWER_FLOOR_DB, correction_target_db


def make_target_function(df, analytical_floor_db=DEFAULT_POWER_FLOOR_DB):
    """
    Вычисляет целевую переменную: отклонение реальной ДН (полноволновое моделирование)
    от аналитической модели cos(θ). Также здесь выполняется ограничение диапазона theta
    по передней полусфере.

    Комментарий к df['gain_dbi_norm']:
    Краевые эффекты влияют на КНД излучателя.
    Мы предсказываем отклонение формы.
    Здесь нормируем ДН к максимуму для каждого положения x1 
    """
    df = df.copy()

    # ОГРАНИЧЕНИЕ ДИАПАЗОНА: theta от -90 до 90 градусов
    df = df[(df['theta_deg'] >= -90) & (df['theta_deg'] <= 90)]
    
    if 'delta_x' in df.columns and 'delta_y' in df.columns:
        group_cols = ['delta_x', 'delta_y', 'phi_cut']
    else:
        group_cols = ['x1']

    df['gain_dbi_norm'] = df['gain_dbi'] - df.groupby(group_cols)['gain_dbi'].transform('max')
    df['correction_dB'] = np.nan
    for _, group_index in df.groupby(group_cols, sort=False).groups.items():
        idx = list(group_index)
        df.loc[idx, 'correction_dB'] = correction_target_db(
            df.loc[idx, 'gain_dbi'].to_numpy(dtype=float),
            df.loc[idx, 'theta_deg'].to_numpy(dtype=float),
            floor_db=analytical_floor_db,
        )
    
    # print(f"Max correction: {df['correction_dB'].max():.2f} dB")
    # print(f"Min correction: {df['correction_dB'].min():.2f} dB")

    return df


if __name__=='__main__':
    from build_dataset import build_dataset_round1el
    from feature_engineering import add_features_round1el
    from routes import farfield_export_10ghz_round1el_dir, farfield_export_10ghz_round1el_filenames

    file_list = farfield_export_10ghz_round1el_filenames()
    base_dir = farfield_export_10ghz_round1el_dir()
    print(make_target_function(
        add_features_round1el(build_dataset_round1el(
            file_list=file_list, base_dir=base_dir
            )
        )
    )
)

    '''
    from build_dataset import build_dataset_df
    from feature_engineering import add_features
    from routes import farfield_export_10ghz_1el_dir, farfield_export_10ghz_1el_filenames

    file_list = farfield_export_10ghz_1el_filenames()
    base_dir = farfield_export_10ghz_1el_dir()
    print(make_target_function(
        add_features(build_dataset_df(
            file_list=file_list, base_dir=base_dir
            )
        )
    )
)
    '''
    

'''
output для прямоугольной апертуры:
      theta_deg  phi_deg  gain_dbi    x1  x1_norm  sin_theta  cos_theta  gain_dbi_norm  correction_dB
0           0.0      0.0     7.247   9.0    -0.82   0.000000   1.000000          0.000  -4.343331e-12
1           5.0      0.0     7.164   9.0    -0.82   0.087156   0.996195         -0.083  -6.644226e-02
2          10.0      0.0     6.966   9.0    -0.82   0.173648   0.984808         -0.281  -2.145146e-01
3          15.0      0.0     6.644   9.0    -0.82   0.258819   0.965926         -0.603  -4.524378e-01
4          20.0      0.0     6.191   9.0    -0.82   0.342020   0.939693         -1.056  -7.858582e-01
...         ...      ...       ...   ...      ...        ...        ...            ...            ...
5971      -25.0      0.0     5.601  91.0     0.82  -0.422618   0.906308         -1.677  -1.249757e+00
5972      -20.0      0.0     6.194  91.0     0.82  -0.342020   0.939693         -1.084  -8.138582e-01
5973      -15.0      0.0     6.654  91.0     0.82  -0.258819   0.965926         -0.624  -4.734378e-01
5974      -10.0      0.0     6.983  91.0     0.82  -0.173648   0.984808         -0.295  -2.285146e-01
5975       -5.0      0.0     7.188  91.0     0.82  -0.087156   0.996195         -0.090  -7.344226e-02

[5976 rows x 9 columns]

# Включаем столбцы x1_norm, sin_theta, cos_theta
'''
