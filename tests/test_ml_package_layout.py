from pathlib import Path

from antarray.ml.common import routes
from antarray.ml.common.data import PreparedData, PatternPrediction
from antarray.ml.round32.round32_experiment import PROJECT_ROOT
from antarray.ml.single_element import inference, prepare_data_for_train


def test_ml_routes_resolve_export_root_and_existing_models():
    ml_root = PROJECT_ROOT / "antarray/ml"
    assert routes.return_base_path() == ml_root
    assert routes.return_model_path() == ml_root / "models"
    for directory in (
        routes.farfield_export_10ghz_1el_dir(),
        routes.farfield_export_10ghz_round1el_dir(),
        routes.farfield_export_10ghz_2el_dir(),
        ml_root / "fwm_exports/Farfield_Export_10GHz_32el_Random",
    ):
        assert directory.parent == ml_root / "fwm_exports"
        assert directory.is_dir()
    assert (routes.return_model_path() / "gpr_corrector_round1el_v4.joblib").is_file()


def test_shared_types_are_identical_between_experiments():
    assert prepare_data_for_train.PreparedData is PreparedData
    assert inference.PatternPrediction is PatternPrediction
    assert Path(PROJECT_ROOT / "pyproject.toml").is_file()
