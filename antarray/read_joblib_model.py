from pathlib import Path
import joblib

path = (
    Path(__file__).resolve().parent
    / "ml"
    / "models"
    / "gpr_corrector_round32_phi90_r2lambda_v1.joblib"
)

artifact = joblib.load(path)

print(type(artifact))
print(*artifact.keys(), '***', *artifact.values(), sep="\n\n")


'''
Keys:
geometry
artifact_version
pipeline
feature_cols
theta_grid
target_definition
experiment_settings
training_domain
training_info
'''

'''
phi = 90
model_path = return_base_path() / "models" / f"gpr_corrector_round32_phi{phi}_r2lambda_v1.joblib"
artifacts = joblib.load(model_path)

print(f"Инфо о target: {artifacts['target_definition']}")
print(f"Признаки: {artifacts['feature_cols']}")
print(f"Сетка theta: {artifacts['theta_grid']}")
print(f"Фактическое ядро: {artifacts['pipeline'].named_steps['gpr'].kernel_}", end='\n')


keys_to_print = [
    'mae_test_db',
    'rmse_test_db',
    'mae_analytical_baseline_db',
    'pearson_mean', 
    'pearson_min', 
    'mae_curve_median_db', 
    'mae_curve_max_db', 
    'mae_cv_db',
    'selected_kernel_start',
    'evaluation_kernel_fitted',
    'elapsed_seconds',
]

for key in keys_to_print:
    print(f"{key}: {artifacts['training_info'][key]}", end='\n')


# print(artifacts)
'''
'''
gpr_corrector_rect1el_v3.joblib:
Инфо о target: {'analytical_pattern': 'cos(theta) on the front hemisphere', 
'analytical_floor_db': -40.0, 'correction_scale': 'dB'}
Признаки: ['x1_norm']
Сетка theta: [-90. -89. -88. -87. -86. -85. -84. -83. -82. -81. -80. -79. -78. -77.
 -76. -75. -74. -73. -72. -71. -70. -69. -68. -67. -66. -65. -64. -63.
 -62. -61. -60. -59. -58. -57. -56. -55. -54. -53. -52. -51. -50. -49.
 -48. -47. -46. -45. -44. -43. -42. -41. -40. -39. -38. -37. -36. -35.
 -34. -33. -32. -31. -30. -29. -28. -27. -26. -25. -24. -23. -22. -21.
 -20. -19. -18. -17. -16. -15. -14. -13. -12. -11. -10.  -9.  -8.  -7.
  -6.  -5.  -4.  -3.  -2.  -1.   0.   1.   2.   3.   4.   5.   6.   7.
   8.   9.  10.  11.  12.  13.  14.  15.  16.  17.  18.  19.  20.  21.
  22.  23.  24.  25.  26.  27.  28.  29.  30.  31.  32.  33.  34.  35.
  36.  37.  38.  39.  40.  41.  42.  43.  44.  45.  46.  47.  48.  49.
  50.  51.  52.  53.  54.  55.  56.  57.  58.  59.  60.  61.  62.  63.
  64.  65.  66.  67.  68.  69.  70.  71.  72.  73.  74.  75.  76.  77.
  78.  79.  80.  81.  82.  83.  84.  85.  86.  87.  88.  89.  90.]
Фактическое ядро: 2.22**2 * Matern(length_scale=0.511, nu=1.5)
mae_test_db: 0.026337736827882766
rmse_test_db: 0.04365120146033436
mae_analytical_baseline_db: 4.528079793589734
pearson_mean: 0.9999915076015637
pearson_min: 0.999952674675074
mae_curve_median_db: 0.02064656279963382
mae_curve_max_db: 0.1297362048611158
mae_cv_db: 0.029418704015888385
selected_kernel_start: 1**2 * Matern(length_scale=1, nu=1.5)
evaluation_kernel_fitted: 2.12**2 * Matern(length_scale=0.503, nu=1.5)
elapsed_seconds: 1.86328125
'''

'''
gpr_corrector_round1el_v3.joblib:
Инфо о target: {'analytical_pattern': 'cos(theta) on the front hemisphere', 
'analytical_floor_db': -40.0, 'correction_scale': 'dB'}
Признаки: ['x_norm', 'y_norm', 'sin_phi_cut', 'cos_phi_cut']
Сетка theta: [-90. -89. -88. -87. -86. -85. -84. -83. -82. -81. -80. -79. -78. -77.
 -76. -75. -74. -73. -72. -71. -70. -69. -68. -67. -66. -65. -64. -63.
 -62. -61. -60. -59. -58. -57. -56. -55. -54. -53. -52. -51. -50. -49.
 -48. -47. -46. -45. -44. -43. -42. -41. -40. -39. -38. -37. -36. -35.
 -34. -33. -32. -31. -30. -29. -28. -27. -26. -25. -24. -23. -22. -21.
 -20. -19. -18. -17. -16. -15. -14. -13. -12. -11. -10.  -9.  -8.  -7.
  -6.  -5.  -4.  -3.  -2.  -1.   0.   1.   2.   3.   4.   5.   6.   7.
   8.   9.  10.  11.  12.  13.  14.  15.  16.  17.  18.  19.  20.  21.
  22.  23.  24.  25.  26.  27.  28.  29.  30.  31.  32.  33.  34.  35.
  36.  37.  38.  39.  40.  41.  42.  43.  44.  45.  46.  47.  48.  49.
  50.  51.  52.  53.  54.  55.  56.  57.  58.  59.  60.  61.  62.  63.
  64.  65.  66.  67.  68.  69.  70.  71.  72.  73.  74.  75.  76.  77.
  78.  79.  80.  81.  82.  83.  84.  85.  86.  87.  88.  89.  90.]
Фактическое ядро: 0.933**2 * Matern(length_scale=[1.05, 0.806, 0.807, 100], nu=1.5)
mae_test_db: 0.22044002437782484
rmse_test_db: 0.7062733490277884
mae_analytical_baseline_db: 3.120955981421454
pearson_mean: 0.9981015184615888
pearson_min: 0.8952890922837848
mae_curve_median_db: 0.06763498824739744
mae_curve_max_db: 5.194373231237133
mae_cv_db: 0.10982702897096841
selected_kernel_start: 1**2 * Matern(length_scale=[1, 1, 1, 1], nu=1.5)
evaluation_kernel_fitted: 0.922**2 * Matern(length_scale=[1.03, 0.798, 0.803, 100], nu=1.5)
elapsed_seconds: 559.49161195755
'''
