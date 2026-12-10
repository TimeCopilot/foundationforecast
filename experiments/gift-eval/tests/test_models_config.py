from src.eval.jobs import load_models_config


def test_t0_beta_registered_in_models_yaml():
    models = load_models_config()
    entry = models["theforecastingcompany--t0-beta"]
    assert entry["class"] == "foundationforecast.models.t0.T0"
    assert entry["reference_slug"] is None
    assert entry["kwargs"]["repo_id"] == "theforecastingcompany/t0-beta"
    assert entry["kwargs"]["alias"] == "t0-beta"


def test_chronos_3_registered_with_leaderboard_settings():
    models = load_models_config()
    entry = models["amazon--chronos-3-base"]
    assert entry["class"] == "foundationforecast.models.chronos.Chronos"
    assert entry["reference_slug"] == "Chronos-3 (Base)"
    kwargs = entry["kwargs"]
    assert kwargs["repo_id"] == "amazon/chronos-3-base"
    assert kwargs["cross_learning"] is True
    assert kwargs["dtype"] == "float16"
    assert entry["predictor_batch_size"] == kwargs["batch_size"] == 128


def test_build_model_resolves_dtype_strings():
    import torch
    from src.eval.models import build_model

    model = build_model("amazon--chronos-3-base")
    assert model.dtype is torch.float16


def test_reference_url_quotes_slugs_with_spaces(monkeypatch, tmp_path):
    import pandas as pd
    from src.verify import reference

    urls = []

    def fake_read_csv(path, *args, **kwargs):
        urls.append(str(path))
        return pd.DataFrame({"dataset": ["m4_weekly/W/short"]})

    monkeypatch.setattr(reference.pd, "read_csv", fake_read_csv)
    monkeypatch.setattr(reference.pd.DataFrame, "to_csv", lambda *a, **k: None)
    reference.load_reference_results.cache_clear()
    reference.load_reference_results("Chronos-3 (Base)", cache_dir=tmp_path)
    assert urls[0].endswith("/Chronos-3%20%28Base%29/all_results.csv")


def test_t0_gamma_registered_with_leaderboard_settings():
    models = load_models_config()
    entry = models["theforecastingcompany--t0-gamma"]
    assert entry["class"] == "foundationforecast.models.t0.T0"
    assert entry["reference_slug"] == "t0-gamma"
    kwargs = entry["kwargs"]
    assert kwargs["repo_id"] == "theforecastingcompany/t0-gamma"
    assert kwargs["context_length"] == 8192
    assert kwargs["cross_inference"] == 64
    for flag in (
        "trim_leading_missing",
        "symmetric_averaging",
        "clip_nonnegative",
        "snap_integers",
    ):
        assert kwargs[flag] is True


def test_timestral_209m_registered_with_leaderboard_settings():
    models = load_models_config()
    entry = models["mistralai--Timestral-209M"]
    assert entry["class"] == "foundationforecast.models.timestral.Timestral"
    assert entry["reference_slug"] == "Timestral-209M"
    assert entry["kwargs"]["repo_id"] == "mistralai/Timestral-209M"


def test_granite_patchtst_r2_registered_in_models_yaml():
    models = load_models_config()
    entry = models["ibm-granite--granite-timeseries-patchtst-fm-r2"]
    assert entry["class"] == "foundationforecast.models.patchtst_fm.PatchTSTFM"
    assert entry["reference_slug"] == "Granite-PatchTST-FM-r2"
    assert entry["max_length"] == 8192
    assert entry["kwargs"]["repo_id"] == "ibm-granite/granite-timeseries-patchtst-fm-r2"
    assert entry["kwargs"]["context_length"] == 8192


def test_timeh2o_registered_with_leaderboard_settings():
    models = load_models_config()
    for key, slug in (
        ("h2oai--timeh2o-v1", "TimeH2O-v1"),
        ("h2oai--timeh2o-v1-tiny", "TimeH2O-v1-tiny"),
    ):
        entry = models[key]
        assert entry["class"] == "foundationforecast.models.timeh2o.TimeH2O"
        assert entry["reference_slug"] == slug
        assert entry["python"] == "3.12"
        kwargs = entry["kwargs"]
        assert kwargs["context_length"] == 16384
        assert kwargs["clip_nonnegative"] is True
        assert kwargs["snap_integer"] is True


def test_model_python_defaults_unless_overridden():
    from src.eval.models import model_python

    assert model_python("h2oai--timeh2o-v1", default="3.11") == "3.12"
    assert model_python("mistralai--Timestral-209M", default="3.11") == "3.11"


def test_simons_registered_with_leaderboard_slugs():
    models = load_models_config()
    for size in ("25M", "60M", "178M", "297M"):
        key = f"abel-lab--Simons-{size}"
        entry = models[key]
        assert entry["class"] == "foundationforecast.models.simons.Simons"
        assert entry["reference_slug"] == f"Simons-{size}"
        assert entry["kwargs"]["repo_id"] == f"abel-lab/Simons-{size}"
        assert entry["kwargs"]["alias"] == f"Simons-{size}"


def test_tabby_registered_with_leaderboard_settings():
    models = load_models_config()
    entry = models["paris-noah--Tabby"]
    assert entry["class"] == "foundationforecast.models.tabby.Tabby"
    assert entry["reference_slug"] == "Tabby"
    kwargs = entry["kwargs"]
    assert kwargs["repo_id"] == "paris-noah/Tabby"
    assert kwargs["context_length"] == 8096
    assert kwargs["precision"] == "bf16"
