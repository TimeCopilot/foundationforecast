from collections import defaultdict

from src.eval.jobs import (
    load_ci_subset,
    load_covariate_tasks,
    load_known_only_task_names,
    load_models_config,
)

CI_UNIVARIATE_TASK = "epf_pjm"
CI_PANEL_TASK = "entsoe_1H"


def test_known_only_yaml_matches_fev_filter():
    expected = set(load_known_only_task_names())
    actual = {t.task_name for t in load_covariate_tasks()}
    assert actual == expected
    assert len(actual) == 13


def test_ci_subset_tasks_are_known_only():
    known = set(load_known_only_task_names())
    for job in load_ci_subset():
        assert job.task_name in known


def test_ci_subset_one_univariate_and_one_panel_per_model():
    by_model: dict[str, set[str]] = defaultdict(set)
    for job in load_ci_subset():
        by_model[job.model_key].add(job.task_name)

    expected_models = set(load_models_config())
    assert set(by_model) == expected_models
    for model_key, tasks in by_model.items():
        assert tasks == {CI_UNIVARIATE_TASK, CI_PANEL_TASK}, model_key


def test_chronos_2_registered():
    models = load_models_config()
    entry = models["amazon--chronos-2"]
    assert entry["class"] == "foundationforecast.models.chronos.Chronos"
    assert entry["reference_csv"] == "chronos-2.csv"
    assert entry["kwargs"]["repo_id"] == "amazon/chronos-2"


def test_chronos_3_registered_with_submission_settings():
    models = load_models_config()
    entry = models["amazon--chronos-3-base"]
    assert entry["class"] == "foundationforecast.models.chronos.Chronos"
    assert entry["reference_csv"] == "chronos-3-base.csv"
    assert entry["kwargs"]["repo_id"] == "amazon/chronos-3-base"
    assert entry["kwargs"]["cross_learning"] is True
    assert entry["kwargs"]["batch_size"] == 128


def test_timesfm_3_registered_with_leaderboard_reference():
    models = load_models_config()
    entry = models["google--timesfm-3.0-pytorch"]
    assert entry["class"] == "foundationforecast.models.timesfm.TimesFM"
    assert entry["reference_csv"] == "timesfm-3.csv"
    assert entry["kwargs"]["repo_id"] == "google/timesfm-3.0-pytorch"
    assert entry["kwargs"]["alias"] == "TimesFM-3"


def test_t0_beta_registered_with_leaderboard_reference():
    models = load_models_config()
    entry = models["theforecastingcompany--t0-beta"]
    assert entry["class"] == "foundationforecast.models.t0.T0"
    assert entry["reference_csv"] == "t0-beta.csv"
    assert entry["kwargs"]["repo_id"] == "theforecastingcompany/t0-beta"


def test_t0_gamma_registered_with_leaderboard_reference():
    models = load_models_config()
    entry = models["theforecastingcompany--t0-gamma"]
    assert entry["class"] == "foundationforecast.models.t0.T0"
    assert entry["reference_csv"] == "t0-gamma.csv"
    kwargs = entry["kwargs"]
    assert kwargs["repo_id"] == "theforecastingcompany/t0-gamma"
    assert kwargs["cross_inference"] == 64
    for flag in (
        "trim_leading_missing",
        "symmetric_averaging",
        "clip_nonnegative",
        "snap_integers",
    ):
        assert kwargs[flag] is True


def test_timestral_209m_registered_with_leaderboard_reference():
    models = load_models_config()
    entry = models["mistralai--Timestral-209M"]
    assert entry["class"] == "foundationforecast.models.timestral.Timestral"
    assert entry["reference_csv"] == "timestral-209m.csv"
    assert entry["kwargs"]["repo_id"] == "mistralai/Timestral-209M"


def test_tirex_2_registered_with_leaderboard_reference():
    models = load_models_config()
    entry = models["NX-AI--TiRex-2"]
    assert entry["class"] == "foundationforecast.models.tirex.TiRex"
    assert entry["reference_csv"] == "tirex-2.csv"
    assert entry["kwargs"]["repo_id"] == "NX-AI/TiRex-2"


def test_simons_297m_registered_with_leaderboard_reference():
    models = load_models_config()
    entry = models["abel-lab--Simons-297M"]
    assert entry["class"] == "foundationforecast.models.simons.Simons"
    assert entry["reference_csv"] == "simons-297m.csv"
    assert entry["kwargs"]["repo_id"] == "abel-lab/Simons-297M"
    assert entry["kwargs"]["alias"] == "Simons-297M"
    assert entry["kwargs"]["batch_size"] == 256


def test_timeh2o_registered_with_leaderboard_reference():
    models = load_models_config()
    entry = models["h2oai--timeh2o-v1"]
    assert entry["class"] == "foundationforecast.models.timeh2o.TimeH2O"
    assert entry["reference_csv"] == "timeh2o-v1.csv"
    assert entry["python"] == "3.12"
    kwargs = entry["kwargs"]
    assert kwargs["repo_id"] == "h2oai/timeh2o-v1"
    assert kwargs["clip_nonnegative"] is True
    assert kwargs["snap_integer"] is True


def test_chakrats_os_10m_registered_with_leaderboard_reference():
    models = load_models_config()
    entry = models["yhatlabs--ChakraTS-OS-10M"]
    assert entry["class"] == "foundationforecast.models.chakrats_os.ChakraTSOS"
    assert entry["reference_csv"] == "chakrats-os-10m.csv"
    assert entry["kwargs"]["repo_id"] == "yhatlabs/ChakraTS-OS-10M"
    assert entry["kwargs"]["alias"] == "ChakraTS-OS-10M"
    assert entry["kwargs"]["license_accepted"] is True


def test_model_python_defaults_unless_overridden():
    from src.eval.models import model_python

    assert model_python("h2oai--timeh2o-v1", default="3.11") == "3.12"
    assert model_python("NX-AI--TiRex-2", default="3.11") == "3.11"
