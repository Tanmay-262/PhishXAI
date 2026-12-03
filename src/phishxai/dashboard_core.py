"""Dashboard core logic (B6): pure, testable, no Streamlit, no network.

Streamlit is a THIN presentation layer over this module. All feature
extraction, prediction, SHAP and translation is delegated to the B3/B4/B5
modules - nothing is duplicated here.
"""
from __future__ import annotations

import ipaddress
import json
import re
from pathlib import Path
from typing import Dict, Optional, Tuple
from urllib.parse import urlparse

import numpy as np
import pandas as pd

from phishxai.features.extractor import FEATURE_NAMES, FeatureExtractor
from phishxai.explain import (PhishShapExplainer, group_concepts,
                              load_registry, translate)
from phishxai.explain.translator import _DISCLAIMER

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "artifacts" / "models"
DATA = ROOT / "data" / "processed" / "dataset_v1"
ARTIFACTS = ROOT / "artifacts"

_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*$")
_ALLOWED_SCHEMES = {"http", "https"}


def defang(url: str, max_len: int = 60) -> str:
    """Defang for display: replace dots, truncate. Never clickable/fetchable."""
    out = (url or "").replace(".", "[.]")
    return out if len(out) <= max_len else out[:max_len - 3] + "..."


def validate_url_input(url: Optional[str]) -> Tuple[bool, Optional[str], str]:
    """Validate user-supplied URL input without performing any network I/O.

    Returns (is_valid, error_message, normalized_url).
    """
    raw = (url or "").strip()
    if not raw:
        return False, "Enter a URL first.", ""
    if any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in raw):
        return (False,
                "Invalid URL: URLs must not contain spaces or control characters.",
                raw)

    if "://" in raw:
        scheme_raw, rest = raw.split("://", 1)
        scheme = scheme_raw.lower()
        if not scheme:
            return False, "Invalid URL: missing scheme before '://'.", raw
        if scheme not in _ALLOWED_SCHEMES:
            return (False,
                    f"Unsupported URL scheme ('{scheme}'). Enter an http:// or https:// URL.",
                    raw)
        if not rest or rest.startswith("/"):
            return False, "Invalid URL: missing hostname after scheme.", raw
        parse_target = raw
    else:
        head = raw.split("/", 1)[0]
        if ":" in head:
            before_colon = head.split(":", 1)[0]
            if "." in before_colon:
                return (False,
                        "Invalid URL: include http:// or https:// when specifying a port.",
                        raw)
            if _SCHEME_RE.match(before_colon):
                return (False,
                        f"Unsupported URL scheme ('{before_colon.lower()}'). Enter an http:// or https:// URL.",
                        raw)
            return False, "Invalid URL: malformed host or port.", raw
        parse_target = f"http://{raw}"

    try:
        parsed = urlparse(parse_target)
        _ = parsed.port  # validates numeric port range (0..65535)
        host = parsed.hostname or ""
    except ValueError:
        return False, "Invalid URL: malformed host or port number.", raw

    if not host:
        return False, "Invalid URL: missing a valid hostname.", raw

    try:
        ipaddress.ip_address(host)
        return True, None, raw
    except ValueError:
        pass

    host_clean = host[:-1] if host.endswith(".") else host
    labels = host_clean.split(".")
    if len(labels) < 2 or any(not lbl for lbl in labels):
        return (False,
                "Invalid URL: hostname must include a domain and top-level domain (e.g., https://example.com).",
                raw)
    if any(any(ch in lbl for ch in ("\\", "<", ">", "\"", "`", "{", "}", "|")) for lbl in labels):
        return False, "Invalid URL: hostname contains illegal characters.", raw
    return True, None, raw


class MissingArtifactError(Exception):
    pass


class DashboardCore:
    """One shared instance (cached) - builds the model pipeline once."""

    def __init__(self, model_name: str = "lr_v1"):
        import joblib
        pkl = MODELS / f"{model_name}.pkl"
        if not pkl.exists():
            raise MissingArtifactError(
                f"Model artifact '{pkl.name}' not found. "
                "Run: .venv\\Scripts\\python scripts\\train_models.py  "
                "(requires data/raw/ + data/processed/ - see docs/DATASET_PROVENANCE.md).")
        bundle = joblib.load(pkl)
        if list(bundle.get("feature_names", [])) != FEATURE_NAMES:
            raise ValueError(
                "Model bundle feature_names do not match registry.yaml order.")
        self.bundle = bundle
        self.model_name = model_name
        self.threshold = float(bundle["threshold"])
        self.pipeline = bundle["estimator"]
        self.extractor = FeatureExtractor()
        self.registry = load_registry()

        # SHAP background: full train split when available locally, otherwise
        # exact training-mean vector from the fitted StandardScaler in lr_v1.pkl
        # (mathematically identical for the scaled linear model to ~1e-16).
        bg, bg_src = self._background()
        self.shap_background_source = bg_src
        if bg is not None:
            self.explainer: Optional[PhishShapExplainer] = PhishShapExplainer(
                bundle, background_X=bg, seed=42)
            self.shap_unavailable_reason: Optional[str] = None
        else:
            self.explainer = None
            self.shap_unavailable_reason = (
                "SHAP explanations are unavailable because neither the original "
                "training dataset (data/processed/dataset_v1/train.csv) nor a "
                "fitted StandardScaler training mean could be loaded."
            )

    def _scaler_mean_background(self) -> Optional[np.ndarray]:
        named = getattr(self.pipeline, "named_steps", None)
        if not named or "scaler" not in named:
            return None
        mean = getattr(named["scaler"], "mean_", None)
        if mean is None:
            return None
        arr = np.asarray(mean, dtype=float)
        if arr.shape != (len(FEATURE_NAMES),) or not np.isfinite(arr).all():
            return None
        return arr.reshape(1, -1)

    def _background(self) -> Tuple[Optional[np.ndarray], Optional[str]]:
        train = DATA / "train.csv"
        if train.exists():
            df = pd.read_csv(train)
            if "url" in df.columns and not df.empty:
                rows = [self.extractor.extract(u) for u in df["url"]]
                return pd.DataFrame(rows, columns=FEATURE_NAMES).to_numpy(dtype=float), "train_csv"
        scaler_bg = self._scaler_mean_background()
        if scaler_bg is not None:
            return scaler_bg, "scaler_mean"
        return None, None

    # ------------------------------------------------------------------
    def analyze(self, url: str) -> Dict:
        """Full pipeline for one URL: predict + SHAP + translation. No I/O."""
        raw = (url or "").strip()
        feats = self.extractor.extract(raw)
        x_df = pd.DataFrame([feats], columns=FEATURE_NAMES)
        xrow = x_df.iloc[0].to_numpy(dtype=float)

        classes = [int(c) for c in self.pipeline.classes_]
        if 1 not in classes:
            raise ValueError(f"positive class 1 not in pipeline.classes_={classes}")
        pos = classes.index(1)
        p_phish = float(self.pipeline.predict_proba(x_df)[0, pos])
        verdict = "phishing" if p_phish >= self.threshold else "legitimate"
        vals = {name: float(feats[name]) for name in FEATURE_NAMES}

        if self.explainer is None:
            return {
                "url": raw, "url_defanged": defang(raw),
                "verdict": verdict, "probability": p_phish,
                "threshold": self.threshold,
                "feature_values": vals,
                "shap_available": False,
                "shap_unavailable_reason": self.shap_unavailable_reason,
                "shap": None,
                "base_value": None,
                "decision_function": None,
                "additivity_residual": None,
                "top_positive": [],
                "top_negative": [],
                "sentences": [],
                "sentence_details": [],
                "grouped_concepts": [],
                "coverage": None,
                "disclaimer": _DISCLAIMER,
            }

        le = self.explainer.explain_one(raw, xrow)
        tr = translate(le.feature_names, le.shap.tolist(), verdict,
                       p_phish, self.threshold, top_k=5,
                       registry=self.registry, feature_values=vals)
        addit = abs(le.base_value + float(le.shap.sum()) - le.decision_function)
        return {
            "url": raw, "url_defanged": defang(raw),
            "verdict": verdict, "probability": p_phish,
            "threshold": self.threshold,
            "feature_values": vals,
            "shap_available": True,
            "shap_unavailable_reason": None,
            "shap": le.shap.tolist(),
            "base_value": le.base_value,
            "decision_function": le.decision_function,
            "additivity_residual": addit,
            "top_positive": le.top_positive(5),
            "top_negative": le.top_negative(5),
            "sentences": [s.text + (" [fallback]" if s.is_fallback else "")
                          for s in tr.sentences],
            "sentence_details": tr.sentences,
            "grouped_concepts": group_concepts(le.shap.tolist(), le.feature_names),
            "coverage": tr.coverage,
            "disclaimer": tr.disclaimer,
        }

    # ---- model-performance data (B4 artifacts, recorded) -------------
    def performance_data(self) -> Dict:
        files = {"b4_summary": ARTIFACTS / "b4_summary.json",
                 "selection": ARTIFACTS / "selection_decision.json"}
        out = {}
        for k, p in files.items():
            if not p.exists():
                raise MissingArtifactError(
                    f"'{p.name}' not found. Run: .venv\\Scripts\\python "
                    "scripts\\train_models.py to regenerate B4 artifacts.")
            out[k] = json.loads(p.read_text(encoding="utf-8"))
        return out
