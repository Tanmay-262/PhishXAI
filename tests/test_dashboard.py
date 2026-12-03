# B6 integration tests: dashboard core paths + network prohibition.
# Run: .venv\Scripts\python -m pytest tests/test_dashboard.py -v
# These exercise the SAME code Streamlit renders (phishxai.dashboard_core),
# plus an import check of the app module.
import importlib.util
import socket
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import phishxai.dashboard_core as dc_mod  # noqa: E402
from phishxai.dashboard_core import DashboardCore, defang, validate_url_input  # noqa: E402
from phishxai.features.extractor import FEATURE_NAMES, extract_features_df  # noqa: E402


class DenyNetwork(socket.socket):
    """Reject any real socket - proves the pipeline makes no network calls."""

    def __init__(self, *a, **k):
        raise RuntimeError("NETWORK ATTEMPTED - dashboard must be offline")

    @classmethod
    def socketpair(cls, *a, **k):
        raise RuntimeError("NETWORK ATTEMPTED")

    def connect(self, *a, **k):
        raise RuntimeError("NETWORK ATTEMPTED")

    def sendall(self, *a, **k):
        raise RuntimeError("NETWORK ATTEMPTED")


@pytest.fixture(scope="module")
def dc():
    return DashboardCore("lr_v1")


@pytest.fixture
def no_network(monkeypatch):
    # Apply per-test (NOT autouse): Streamlit's AppTest session machinery
    # needs the normal socket environment; the no-network guarantee for
    # submitted URLs is proven on the direct dc.analyze() code paths.
    monkeypatch.setattr(socket, "socket", DenyNetwork)
    monkeypatch.setattr(socket, "create_connection",
                        lambda *a, **k: (_ for _ in ()).throw(
                            RuntimeError("NETWORK ATTEMPTED")))


def test_model_prediction_matches_b4(dc, no_network):
    # The B4 prediction CSVs recorded probabilities; the core must
    # reproduce them exactly for the same URLs.
    b4 = pd.read_csv(ROOT / "artifacts" / "predictions" / "lr_v1_val.csv")
    for _, row in b4.head(5).iterrows():
        r = dc.analyze(row["url"])
        assert abs(r["probability"] - row["probability"]) < 5e-6, \
            "dashboard prediction diverged from the B4-recorded value"
        assert r["verdict"] == ("phishing" if r["probability"] >= r["threshold"]
                                else "legitimate")


def test_known_phishing_val_url(dc, no_network):
    val = pd.read_csv(ROOT / "data" / "processed" / "dataset_v1" / "val.csv")
    ph = val[val["label"] == "phishing"].iloc[0]
    r = dc.analyze(ph["url"])
    assert r["verdict"] == "phishing"
    assert r["probability"] > 0.5
    assert r["url_defanged"].startswith("hxxp") or "[.]" in r["url_defanged"]


def test_known_legit_val_url(dc, no_network):
    val = pd.read_csv(ROOT / "data" / "processed" / "dataset_v1" / "val.csv")
    lg = val[val["label"] == "legitimate"].iloc[0]
    r = dc.analyze(lg["url"])
    assert r["verdict"] == "legitimate"
    assert r["probability"] < 0.5


def test_bare_domain_false_negative(dc, no_network):
    r = dc.analyze("https://uspostaldirect.com/")
    assert r["verdict"] == "legitimate"   # the documented B4 FN
    assert r["probability"] < dc.threshold


def test_constructed_legit_false_positive(dc, no_network):
    test = pd.read_csv(ROOT / "data" / "processed" / "dataset_v1" / "test.csv")
    mask = test["url"].str.contains("shopee.co.id/images/hero", regex=False)
    assert mask.any(), "B4 false-positive URL missing from test set"
    r = dc.analyze(test.loc[mask, "url"].iloc[0])
    assert r["verdict"] == "phishing"      # the documented B4 FP
    assert r["probability"] > dc.threshold


def test_empty_and_malformed_inputs(dc, no_network):
    for bad in ("", "   ", "not a url", "://x", "javascript:alert(1)"):
        r = dc.analyze(bad)
        assert set(r.keys()) >= {"verdict", "probability", "shap",
                                  "sentences", "coverage"}
        assert np.isfinite(r["shap"]).all(), "SHAP must stay finite"
        assert 0.0 <= r["probability"] <= 1.0


def test_additivity_within_tolerance(dc, no_network):
    r = dc.analyze("https://shopee.co.id/images/hero.png")
    assert r["additivity_residual"] <= 1e-4


def test_explanation_matches_contributions(dc, no_network):
    r = dc.analyze("https://shopee.co.id/images/hero.png")
    # top-5 sentences must correspond to the top-5 |contribution| features
    top5 = sorted(zip(FEATURE_NAMES, r["shap"]),
                   key=lambda t: -abs(t[1]))[:5]
    top5_names = [n for n, v in top5 if abs(v) >= 1e-9]
    sent_feats = [s.feature for s in r["sentence_details"]
                  if not s.is_fallback]
    for n in top5_names:
        assert n in [s.feature for s in r["sentence_details"]], \
            "a top-5 feature is missing from the explanation"


def test_no_network_used(dc, no_network):
    # autouse fixture has sockets denied for the whole module; every
    # analysis above completing without error is the proof.
    r = dc.analyze("https://example.com/")
    assert r["verdict"] in ("phishing", "legitimate")


def test_app_module_imports():
    # Import the Streamlit app module in a way that does not require a
    # running browser (Streamlit supports module import for testing).
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "streamlit_app", ROOT / "app" / "streamlit_app.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod is not None


def test_apptest_interaction_analyze():
    """AppTest: enter a URL and click Analyze; the page must render the
    verdict without exceptions and display the defanged URL."""
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"),
                           default_timeout=90)
    at.run()
    assert len(at.exception) == 0, "app failed to boot"
    # find the Analyze button and the url text input
    btn = next((b for b in at.button if "Analyze" in b.label), None)
    assert btn is not None, "Analyze button not found"
    at.text_input(key="url_input").set_value("https://example.com/verify-account")
    btn.click()
    at.run()
    assert len(at.exception) == 0, "Analyze click raised an exception"
    # the verdict banner must have appeared
    joined = " ".join(str(e.value) for e in at.success) + " ".join(
        str(e.value) for e in at.error)
    assert "phishing" in joined or "legitimate" in joined, \
        "no verdict banner after Analyze click"


def test_direct_vs_dashboard_inference_consistency(dc, no_network):
    bundle = joblib.load(ROOT / "artifacts" / "models" / "lr_v1.pkl")
    est = bundle["estimator"]
    thr = float(bundle["threshold"])
    pos = list(est.classes_).index(1)
    test_urls = [
        "https://www.instagram.com/",
        "https://www.google.com/",
        "https://www.google.com/search?q=python",
        "https://docs.python.org/3/",
        "https://www.amazon.com/",
        "https://en.wikipedia.org/wiki/Artificial_intelligence",
        "https://reuters.com/",
        "https://xsbev-rst-8e7bh3-xc4u8-uqx.pages.dev/send_appeal_request",
    ]
    for url in test_urls:
        x_df = extract_features_df([url])
        assert list(x_df.columns) == FEATURE_NAMES == bundle["feature_names"]
        p_direct = float(est.predict_proba(x_df)[0, pos])
        pred_direct = "phishing" if p_direct >= thr else "legitimate"
        r = dc.analyze(url)
        assert abs(r["probability"] - p_direct) < 1e-12
        assert r["verdict"] == pred_direct
        assert r["threshold"] == thr


def test_validate_url_input_rules():
    for good in (
        "https://www.google.com/",
        "  https://docs.python.org/3/  ",
        "http://192.168.1.10/login",
        "example.com/path",
    ):
        ok, err, norm = validate_url_input(good)
        assert ok, f"expected valid for {good!r}, got {err}"
        assert err is None
        assert norm == good.strip()

    for bad in (
        "",
        "   ",
        "not a url",
        "://x",
        "http://",
        "javascript:alert(1)",
        "ftp://example.com/file",
        "mailto:user@example.com",
        "example.com:8080/path",
        "http://example.com:abc/",
        "localhost",
    ):
        ok, err, _ = validate_url_input(bad)
        assert not ok, f"expected rejection for {bad!r}"
        assert err


def test_shap_scaler_mean_fallback_matches_train_background(dc, monkeypatch, tmp_path):
    monkeypatch.setattr(dc_mod, "DATA", tmp_path)
    core_cloud = DashboardCore("lr_v1")
    assert core_cloud.explainer is not None
    assert core_cloud.shap_background_source == "scaler_mean"
    assert abs(core_cloud.explainer.base_value - dc.explainer.base_value) < 1e-12
    for url in (
        "https://reuters.com/",
        "http://imaginative-bonbon-57d3cd.netlify.app/",
        "https://veryfied-business-number104.netlify.app/business-center",
    ):
        r_local = dc.analyze(url)
        r_cloud = core_cloud.analyze(url)
        assert r_cloud["shap_available"] is True
        assert abs(r_cloud["probability"] - r_local["probability"]) < 1e-12
        assert np.allclose(r_cloud["shap"], r_local["shap"], atol=1e-12)
        assert r_cloud["sentences"] == r_local["sentences"]
        assert r_cloud["additivity_residual"] <= 1e-12


def test_shap_unavailable_when_no_train_and_no_scaler_mean(monkeypatch, tmp_path):
    monkeypatch.setattr(dc_mod, "DATA", tmp_path / "missing_data")
    monkeypatch.setattr(DashboardCore, "_scaler_mean_background", lambda self: None)

    core_no_bg = DashboardCore("lr_v1")
    assert core_no_bg.explainer is None
    assert core_no_bg.shap_background_source is None
    assert core_no_bg.shap_unavailable_reason
    r = core_no_bg.analyze("https://reuters.com/")
    assert r["verdict"] == "legitimate"
    assert 0.0 <= r["probability"] <= 1.0
    assert r["shap_available"] is False
    assert r["shap"] is None
    assert r["base_value"] is None
    assert r["sentences"] == []


def test_shap_background_matches_original_b5(dc):
    assert dc.explainer is not None
    assert abs(dc.explainer.base_value - 2.6206833945081485) < 1e-9


def test_app_page3_tables_and_confusion_matrix():
    spec = importlib.util.spec_from_file_location(
        "streamlit_app_unit", ROOT / "app" / "streamlit_app.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    perf = DashboardCore("lr_v1").performance_data()
    sel = perf["selection"]
    vtab, v_na = mod._metrics_table(sel["val_results"], sel["ranking"])
    assert not v_na
    assert not vtab.isna().any().any()
    assert list(vtab["model"]) == ["Logistic Regression", "Random Forest", "XGBoost"]
    assert list(vtab["model_id"]) == ["lr_v1", "rf_v1", "xgb_v1"]

    ttab, t_na = mod._metrics_table(perf["b4_summary"]["test"], sel["ranking"])
    assert not t_na
    assert not ttab.isna().any().any()
    assert list(ttab["model"]) == ["Logistic Regression", "Random Forest", "XGBoost"]

    # Missing metrics must surface as N/A rather than fabricated numbers
    partial_tab, p_na = mod._metrics_table({"lr_v1": {"pr_auc": 0.9}}, ["lr_v1"])
    assert p_na is True
    assert partial_tab.loc[0, "f1"] == "N/A"


def test_apptest_tabs_invalid_rejection_and_stale_state_clear():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"),
                           default_timeout=90)
    at.run()
    assert len(at.exception) == 0
    # Boot Page 3 tables: val + test DataFrames must contain no NaNs and preserve names
    assert len(at.dataframe) >= 2
    vdf = at.dataframe[0].value
    tdf = at.dataframe[1].value
    assert not vdf.isna().any().any()
    assert not tdf.isna().any().any()
    assert list(vdf["model"]) == ["Logistic Regression", "Random Forest", "XGBoost"]
    assert list(tdf["model"]) == ["Logistic Regression", "Random Forest", "XGBoost"]

    # Confusion matrix heatmaps (2 on boot): verify axes and row/col cell alignment
    charts = at.get("plotly_chart")
    assert len(charts) == 2
    import base64 as _b64
    import json as _json

    def _decode_z(z):
        if isinstance(z, dict) and "bdata" in z:
            raw = _b64.b64decode(z["bdata"])
            shape = tuple(int(s) for s in z["shape"].split(","))
            return np.frombuffer(raw, dtype=np.int8).reshape(shape).tolist()
        return z

    cm_val = _json.loads(charts[0].proto.spec)["data"][0]
    assert list(cm_val["x"]) == ["Pred: legitimate", "Pred: phishing"]
    assert list(cm_val["y"]) == ["Actual: legitimate", "Actual: phishing"]
    assert _decode_z(cm_val["z"]) == [[27, 1], [0, 33]]  # [[tn, fp], [fn, tp]] for lr_v1 val

    cm_test = _json.loads(charts[1].proto.spec)["data"][0]
    assert list(cm_test["x"]) == ["Pred: legitimate", "Pred: phishing"]
    assert list(cm_test["y"]) == ["Actual: legitimate", "Actual: phishing"]
    assert _decode_z(cm_test["z"]) == [[30, 1], [1, 28]]  # [[tn, fp], [fn, tp]] for lr_v1 test

    # Submit a valid URL, confirm Page 2 renders SHAP explanation
    at.text_input(key="url_input").set_value("https://reuters.com/")
    next(b for b in at.button if "Analyze" in b.label).click()
    at.run()
    assert len(at.exception) == 0
    assert any("reuters[.]com" in m.value for m in at.markdown)
    assert len(at.get("plotly_chart")) == 3  # 1 SHAP bar + 2 CMs

    # Submit invalid input -> must reject and clear stale Page 2 explanation
    at.text_input(key="url_input").set_value("not a url")
    next(b for b in at.button if "Analyze" in b.label).click()
    at.run()
    assert len(at.exception) == 0
    assert any("Invalid URL" in e.value for e in at.error)
    assert not any("reuters[.]com" in m.value for m in at.markdown)
    assert len(at.get("plotly_chart")) == 2  # SHAP chart cleared

    # Submit empty input -> must reject with warning and keep no stale results
    at.text_input(key="url_input").set_value("")
    next(b for b in at.button if "Analyze" in b.label).click()
    at.run()
    assert len(at.exception) == 0
    assert any("Enter a URL first." in w.value for w in at.warning)
    assert len(at.get("plotly_chart")) == 2
