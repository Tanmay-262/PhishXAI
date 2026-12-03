# PhishXAI - Explainable AI for Phishing URL Detection

## A. Project overview

PhishXAI is a final-year B.Tech **research prototype** for explainable phishing URL detection. Given a URL string, the system extracts 19 lexical features offline (without ever fetching, resolving, or visiting the target URL), classifies it using a frozen `LogisticRegression` pipeline (`lr_v1`), computes exact log-odds feature attributions with `shap.LinearExplainer`, and translates top contributions into deterministic, registry-backed natural-language explanations rendered in a Streamlit dashboard.

> **Research prototype notice:** PhishXAI is an academic research prototype built for reproducibility and explainability evaluation on `dataset_v1`. It is **not** production-ready and must not be relied upon as a real-world security guarantee.

**Project status:** MVP blocks (`B1–B7`), post-B7 registry `v1.3` phrase fix, and controlled pre-publication software stabilization are complete. Detailed phase records live in [docs/PROJECT_STATUS.md](docs/PROJECT_STATUS.md), [results/FINAL_RESULTS.md](results/FINAL_RESULTS.md), and [results/VIVA_PREP.md](results/VIVA_PREP.md).

## B. Architecture

PhishXAI separates offline artifact generation (`scripts/`) from a pure Python core (`src/phishxai/`) and a thin Streamlit presentation layer (`app/streamlit_app.py`). Feature definitions, ordering, types, and explanation templates are governed by a single source of truth: `src/phishxai/features/registry.yaml` (`v1.3`).

Runtime inference and explanation pipeline:

```text
URL Input -> Validation -> Feature Extraction (19 lexical features)
          -> Logistic Regression Pipeline -> Probability and Threshold
          -> SHAP Explanation -> Deterministic Explanation Translator
          -> Streamlit Dashboard
```

The dashboard exposes three tabs:

- **Detection:** URL validation, defanged display (`[.]`, non-clickable), phishing probability vs. threshold (`0.2994`), verdict banner, top-5 translated factors, and an expander listing all 19 extracted feature values.
- **Explainability:** Per-feature log-odds SHAP bar chart, positive/negative contribution lists, registry-driven plain-language sentences, grouped presentation concepts, and an additivity residual check (`base + sum(SHAP) == decision_function`).
- **Model Performance:** Recorded validation (`n=61`) and test (`n=60`) comparison tables for Logistic Regression, Random Forest, and XGBoost, pre-test selection timestamp, confusion matrices for `lr_v1`, and known limitations.

## C. Technology and dependencies

Verified on **Python `3.14.0`** (Windows). All 12 runtime/test dependencies are pinned in `requirements.txt`:

| Package | Pinned Version | Role |
|---|---|---|
| `numpy` | `2.5.5` | Numerical arrays and vector operations |
| `pandas` | `3.1.1` | Tabular dataset handling and DataFrame feature alignment |
| `scikit-learn` | `1.9.1` | `StandardScaler`, `LogisticRegression`, `RandomForestClassifier`, evaluation metrics |
| `xgboost` | `3.4.1` | `XGBClassifier` baseline model |
| `shap` | `0.54.1` | `shap.LinearExplainer` (log-odds space) |
| `streamlit` | `1.67.0` | Three-tab web dashboard and `AppTest` UI testing |
| `plotly` | `7.1.0` | Interactive SHAP bar chart and confusion matrix heatmaps |
| `matplotlib` | `3.11.2` | Offline summary plot generation (`scripts/explain_b5.py`) |
| `seaborn` | `0.13.2` | Plotting support |
| `joblib` | `1.6.0` | Deterministic `.pkl` model bundle serialization |
| `PyYAML` | `6.0.3` | Parsing `src/phishxai/features/registry.yaml` |
| `pytest` | `9.2.0` | Automated unit and integration test suite |

## D. Dataset structure

`dataset_v1` (built deterministically by `scripts/build_dataset_v1.py`, `SEED=42`; provenance recorded in `docs/DATASET_PROVENANCE.md`):

- **Total samples:** `600` URLs (`300` phishing-labelled, `300` legitimate-labelled).
  - **Phishing (`300`):** Observed URLs from the OpenPhish feed (`openphish_feed_2026-11-17.txt`).
  - **Legitimate (`300`):** Synthetically constructed URLs (`https://{domain}{path}`) sampled from Tranco list `JZWZY` top-1,000 domains (`40%` bare `/` path, `60%` sampled from a 12-path pool). **Zero crawled/observed legitimate URLs.**
- **Domain-grouped splitting (`80/10/10` on Public Suffix List registered domains, `561` groups):**
  - **Train:** `479` (`238` phishing / `241` legitimate)
  - **Validation:** `61` (`33` phishing / `28` legitimate)
  - **Test:** `60` (`29` phishing / `31` legitimate)
  - Registered-domain sets across train, validation, and test are verified disjoint (`0` overlap).
- **Features:** `19` lexical URL-string features defined in `src/phishxai/features/registry.yaml` (using a bundled CC0 copy of `public_suffix_list.dat` under `src/phishxai/features/assets/`).

> **Important disclosure:** Because all 300 legitimate-labelled URLs were synthetically constructed on bare Tranco domains with no subdomains (`num_subdomains=0`), 100% `https://`, and no query strings (`num_url_params=0`), **the frozen model misclassifies some real-world legitimate URLs containing subdomains (e.g., `www.instagram.com`, `www.google.com`, `docs.python.org`) and query parameters (e.g., `www.google.com/search?q=python`)**. PhishXAI is a **research prototype and is not production-ready**.

## E. Model artifacts and experimental results

Three classical ML classifiers were trained on the `train` split (`n=479`, `SEED=42`) in `scripts/train_models.py` with thresholds chosen by `argmax F1` on the `val` split (`n=61`):

1. **Logistic Regression (`lr_v1`, selected pre-test):** `Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(penalty="l2", C=1.0, solver="lbfgs", max_iter=10000, random_state=42))])`
2. **Random Forest (`rf_v1`):** `RandomForestClassifier(n_estimators=300, random_state=42)`
3. **XGBoost (`xgb_v1`):** `XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.1, eval_metric="logloss", random_state=42)`

`lr_v1` was selected pre-test based on highest validation PR-AUC (`0.9991`, recorded in `artifacts/selection_decision.json`).

**Frozen `lr_v1` Test Set Results (`n=60`: 29 phishing / 31 legitimate, `artifacts/b4_summary.json`):**

- **Selected threshold:** `0.29943912719285576` (`0.2994`)
- **Accuracy:** `96.67%` (`0.9667`)
- **Precision / Recall / F1-score:** `96.55%` (`0.9655`)
- **PR-AUC:** `0.9937`
- **Confusion matrix:** `TP=28, FP=1, TN=30, FN=1`

These metrics apply strictly to the `dataset_v1` evaluation split and **do not establish real-world generalization**.

**Tracked vs. gitignored artifacts:** By documented `.gitignore` exception, `artifacts/models/lr_v1.pkl`, `artifacts/b4_summary.json`, and `artifacts/selection_decision.json` are tracked in-repo so the dashboard can launch immediately. `data/raw/`, `data/processed/`, `artifacts/models/{rf,xgb}_v1.pkl`, and `artifacts/predictions/*.csv` are gitignored.

## F. Installation and execution (Windows PowerShell)

```powershell
# 1. Create and activate the virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install pinned dependencies
.venv\Scripts\python -m pip install -r requirements.txt

# 3. Launch the Streamlit dashboard
.venv\Scripts\streamlit run app\streamlit_app.py
```

### Regenerating local dataset, model, and explanation artifacts

First download the three source files listed in `docs/DATASET_PROVENANCE.md` into `data/raw/`, then run:

```powershell
.venv\Scripts\python scripts\build_dataset_v1.py   # builds data/processed/dataset_v1/
.venv\Scripts\python scripts\train_models.py       # trains LR/RF/XGB + writes artifacts/
.venv\Scripts\python scripts\explain_b5.py         # writes results/b5/ SHAP outputs
.venv\Scripts\python scripts\verify_artifact.py lr_v1
```

## G. Fresh-clone test instructions

Because `data/processed/` and `artifacts/predictions/` are gitignored, test availability depends on whether local dataset and prediction artifacts have been generated:

1. **Immediately runnable on a fresh clone** (no `data/` or `artifacts/predictions/` required — 15 unit tests for `registry.yaml`, PSL parsing, and 19-feature extraction):

   ```powershell
   .venv\Scripts\python -m pytest tests\test_features.py
   ```

2. **Full test suite** (`50` tests across `tests/test_features.py`, `tests/test_explain.py`, and `tests/test_dashboard.py`):

   ```powershell
   .venv\Scripts\python -m pytest tests
   ```

   Running the full suite requires `data/processed/dataset_v1/{train,val,test}.csv` and `artifacts/predictions/lr_v1_val.csv` to be present locally (either preserved from the original workspace or regenerated locally via `scripts/build_dataset_v1.py` and `scripts/train_models.py` using `data/raw/`). Note that OpenPhish is a live community feed, so newly downloaded feed snapshots will differ from the 2026-11-17 snapshot documented in `docs/REPRODUCIBILITY.md`.

## H. SHAP reproducibility

- `PhishShapExplainer` computes exact log-odds SHAP attributions (`shap.LinearExplainer`) using the original `479`-row training split (`data/processed/dataset_v1/train.csv`) when present locally (`base_value = 2.620683`).
- Because `data/` is gitignored and never redistributed in the repository, **on a fresh clone or Streamlit Cloud deployment without `train.csv`**, `DashboardCore` uses the exact 19-feature training mean stored in the fitted `StandardScaler` inside `artifacts/models/lr_v1.pkl` (`scaler.mean_`). For the scaled linear model, `LinearExplainer` over `scaler.mean_` yields mathematically identical `base_value` and per-feature SHAP contributions (verified within `2.22e-16` across all 600 URLs) without committing any raw phishing URLs.
- To restore the full local `train.csv` snapshot as well, restore `data/raw/` per `docs/DATASET_PROVENANCE.md` and run `.venv\Scripts\python scripts\build_dataset_v1.py`.

## I. Known limitations

- **Synthetic/constructed legitimate URL class:** All 300 legitimate-labelled samples are constructed from Tranco top-1,000 domains (`0` crawled legitimate URLs).
- **Misclassification of legitimate subdomain URLs:** Because constructed legitimate URLs have `num_subdomains=0`, ordinary legitimate URLs with subdomains (e.g., `www.`, `docs.`, `en.`) receive large positive log-odds contributions and are often classified as phishing.
- **Misclassification of query-bearing legitimate URLs:** Because `0%` of constructed legitimate URLs contain query strings, legitimate URLs with parameters (e.g., search queries) are penalized heavily by `num_url_params`.
- **Hosting-platform and campaign leakage concerns:** Public Suffix List private suffixes (e.g., `*.pages.dev`, which accounts for `185/300` phishing URLs) treat each subdomain as a separate registered domain, allowing shared phishing path templates (e.g., `/send_appeal_request`) to appear across splits.
- **Small evaluation dataset:** `600` total URLs (`val=61`, `test=60`), where a single sample shifts metrics by ~1.6–3.3 percentage points; `3` of the 19 features (`has_ip_host`, `has_port`, `has_at_symbol`) are constant `0` across all 600 rows, and `has_shortener` has a negative coefficient due to `bit.ly` appearing in the Tranco legitimate sample.
- **No human user evaluation:** The planned user comprehension/trust study was deferred and not conducted; no claims of improved human trust or decision-making are made.
- **No evidence of production-level generalization:** Lexical-only features miss bare-domain phishing URLs (e.g., `uspostaldirect[.]com`), probabilities are uncalibrated, reproducibility is verified on a single Windows Python `3.14.0` environment with no CI, and the model is not production-ready.

## Live deployment

The dashboard is deployed on Streamlit Community Cloud:

    https://phishxai.streamlit.app/

Verified live. The Cloud project builds from this repository;
the model bundle and the recorded B4/selection artifacts are tracked in-repo
for the deploy (documented .gitignore exception). Because `data/processed` is
gitignored, the Cloud deployment uses the fitted `StandardScaler.mean_` training
mean stored inside `artifacts/models/lr_v1.pkl` as the SHAP background (exact
to machine precision for the linear model). Free plan -
the app sleeps when idle, so open the URL once before a demo to warm it up. Note
the deployed build may trail later commits of this repository; check the commit the
Cloud project is pinned to before demoing.
