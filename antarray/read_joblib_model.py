import joblib

from ml.routes import return_base_path

model_path = return_base_path() / "models" / "gpr_corrector_round1el_v2.joblib"
artifacts = joblib.load(model_path)

print(f"Версия артефакта: {artifacts['artifact_version']}")
print(f"Версия target: {artifacts['target_definition']['version']}")
print(f"Признаки: {artifacts['feature_cols']}")
print(f"Сетка theta: {artifacts['theta_grid']}")
print(f"Фактическое ядро: {artifacts['pipeline'].named_steps['gpr'].kernel_}", sep='\n')

print(artifacts)