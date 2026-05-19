<div align="center">

# 🔴 Revenue Leakage Detection

### End-to-end unsupervised anomaly detection for e-commerce financial integrity

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![SHAP](https://img.shields.io/badge/SHAP-Explainability-00BFFF?style=flat-square)](https://shap.readthedocs.io)
[![Notebooks](https://img.shields.io/badge/Notebooks-4%20Stages-FFB300?style=flat-square&logo=jupyter&logoColor=white)](https://jupyter.org)
[![Status](https://img.shields.io/badge/Status-Complete-1DDBA0?style=flat-square)](#)
[![License](https://img.shields.io/badge/License-MIT-lightgrey?style=flat-square)](#)
[![Data on Drive](https://img.shields.io/badge/Data%20%26%20Models-Google%20Drive-4285F4?style=flat-square&logo=googledrive&logoColor=white)](https://drive.google.com/drive/u/1/folders/1Dwl7nG6jfQqFhQJoaIeNIfwRodmL7H_Q)

*An ML pipeline that hunts financial anomalies across **298,323 e-commerce orders** — combining Isolation Forest and Local Outlier Factor into a weighted ensemble to surface revenue leakage before it compounds.*

</div>

---

> **What is revenue leakage?**
> Money the business *should* have collected but didn't — unpaid COD orders, duplicate seller payments, incorrect shipping fees, excessive discounts, and orders delivered with missing invoices. Left undetected, individual anomalies aggregate into significant financial loss.

---

## 📊 Quick Stats

| Metric | Value |
|---|---|
| Orders analysed | **298,323** |
| Feature matrix width | **38 features** |
| Estimated leakage rate | **~5%** |
| Pipeline stages | **4 notebooks** |
| Models in ensemble | **2 (IF + LOF)** |
| Explainability method | **SHAP TreeExplainer** |
| Risk tiers | **4 (Low → Critical)** |
| Contamination parameter | **0.05** |

---

## 🗺️ Pipeline Workflow

Four self-contained, reproducible notebooks. Run them strictly in order.

```mermaid
flowchart LR
    A[📥 Raw CSVs\norders · payments\nshipping · reviews] --> B

    B["🧹 01 — Data Cleaning\n01_data_cleaning.ipynb"]
    B --> C["🔍 02 — EDA\n02_eda.ipynb"]
    C --> D["⚙️ 03 — Preprocessing\n03_preprocessing_v2.ipynb"]
    D --> E["🤖 04 — Anomaly Model\n04_model_isolation_forest.ipynb"]
    E --> F["📦 Artefacts\ndata/model/"]

    style B fill:#3a1010,stroke:#e84040,color:#eaeaea
    style C fill:#3a2800,stroke:#f0a020,color:#eaeaea
    style D fill:#0a2a20,stroke:#1ddba0,color:#eaeaea
    style E fill:#0a1a35,stroke:#4a9eff,color:#eaeaea
    style F fill:#1a1a1a,stroke:#555,color:#eaeaea
```

<details>
<summary><strong>Stage 01 — Data Cleaning</strong> &nbsp;<code>01_data_cleaning.ipynb</code></summary>

<br>

Loads four raw tables and makes them analysis-ready through systematic repair and validation.

**Tasks performed:**
- Fix date dtypes; bool column parsing
- Strip & lowercase strings
- Dedup by `order_id` — assert `is_unique`
- Null handling; negative revenue → `NaN`; bad delivery dates → `NaT`
- Save four cleaned CSVs to `data/cleaned/`

> **Key principle:** Derived features like `logistics_ratio` are intentionally excluded here — they belong in preprocessing where full merging context is available.

</details>

<details>
<summary><strong>Stage 02 — Exploratory Data Analysis</strong> &nbsp;<code>02_eda.ipynb</code></summary>

<br>

Deep-dive into distributions across all four tables to understand the data landscape and surface anomaly signals before modelling.

**Tasks performed:**
- Revenue distribution; profit & margin histograms
- Order status breakdown; discount bucket analysis
- Shipping delay distribution; payment anomaly signals
- Review sentiment pattern exploration

**Discount leakage buckets (from EDA):**

| Bucket | Range | Share | Signal |
|---|---|---|---|
| Normal | 0–15% | 74% | ✅ Clean |
| Elevated | 15–30% | 14% | ⚠️ Monitor |
| Suspect | 30–50% | 8% | 🟠 Review |
| Leakage | > 50% | 4% | 🔴 Flag |

</details>

<details>
<summary><strong>Stage 03 — Feature Engineering & Preprocessing</strong> &nbsp;<code>03_preprocessing_v2.ipynb</code></summary>

<br>

Merges all four cleaned tables into a single 38-feature analysis matrix, engineers derived features, encodes categoricals, and scales continuous variables.

**Tasks performed:**
- 4-table merge on `order_id`; collision column assertion
- Engineer `logistics_ratio`, `logistics_to_revenue_ratio`, `fee_to_logistics_ratio`, `payment_to_revenue_ratio`
- Create 10+ binary fraud flags
- Categorical label encoding
- `StandardScaler` applied to continuous features only — binary flag columns are left untouched
- Save `df_processed.csv` and `ground_truth_evaluation_only.csv` to `data/processed/`

</details>

<details>
<summary><strong>Stage 04 — Anomaly Model</strong> &nbsp;<code>04_model_isolation_forest.ipynb</code></summary>

<br>

Trains and ensembles two unsupervised anomaly detectors, evaluates against held-out ground truth, interprets with SHAP, and exports all business-ready artefacts.

**Tasks performed:**
- Load 38-feature matrix; scale continuous features
- Train Isolation Forest (`n_estimators=300`)
- Train LOF (`novelty=True`)
- Normalise and combine scores into weighted ensemble
- Evaluate: Precision / Recall / F1 / AUC against ground truth
- SHAP explanations via `TreeExplainer`
- Risk tier classification; leakage reason labelling
- Monthly trend analysis; revenue-at-risk by tier
- Export all artefacts to `data/model/`

</details>

---

## ⚙️ Feature Engineering

> 38 features grouped into six semantic categories. Continuous features are `StandardScaled`; binary flags are kept as `0/1` to preserve signal integrity.

| Category | Features | Count |
|---|---|---|
| 💰 **Core Financial** | Revenue, profit, margin, discount %, item count per order | 5 |
| 💳 **Payment** | Payment value, installments, type (COD / card / etc.), status flags | 2 continuous + encoded |
| 🚚 **Logistics** | Logistics cost, freight value, shipping fee charged, delay days | 4 |
| 📐 **Derived Ratios** | `logistics_ratio`, `logistics_to_revenue`, `fee_to_logistics`, `payment_to_revenue` | 4 engineered |
| 🚨 **Binary Fraud Flags** | `payment_missing`, `unpaid`, `partial`, `no_invoice`, `inventory_mismatch`, `high_discount`, `negative_profit`, `ship_never`, `ship_failed`, `seller_paid_twice`, `fee_calc_error`, `contradicting_review` | 12 flags |
| 📅 **Temporal + Review** | Day of week, month of purchase, customer rating, `has_review`, sentiment encoding | 5 |

---

## 🤖 Model Architecture

Two complementary unsupervised algorithms are trained independently and combined into a single weighted ensemble score, reducing false positives that either method alone would produce.

```mermaid
flowchart TD
    FM["38-Feature Matrix\n(StandardScaled continuous)"]

    FM --> IF["🌲 Isolation Forest\nn_estimators = 300\nmax_samples = 256\ncontamination = 0.05\nrandom_state = 42"]
    FM --> LOF["📍 Local Outlier Factor\nnovelty = True\ncontamination = 0.05\nmetric = minkowski"]

    IF --> NIF["Normalised IF Score"]
    LOF --> NLOF["Normalised LOF Score"]

    NIF --> ENS["⚡ Weighted Ensemble\nW_IF · IF_score + W_LOF · LOF_score\nthreshold = 95th percentile\noutput range [0.0 → 1.0]"]
    NLOF --> ENS

    ENS --> SHAP["🔍 SHAP TreeExplainer\nglobal + per-order attributions"]
    ENS --> TIER["Risk Tier Assignment\nLow / Medium / High / Critical"]

    style IF fill:#0a1a35,stroke:#4a9eff,color:#eaeaea
    style LOF fill:#0a1a35,stroke:#4a9eff,color:#eaeaea
    style ENS fill:#1a2a10,stroke:#1ddba0,color:#eaeaea
    style SHAP fill:#1a1020,stroke:#a070ff,color:#eaeaea
    style TIER fill:#3a1010,stroke:#e84040,color:#eaeaea
```

| Component | Detail |
|---|---|
| **Isolation Forest** | Randomly partitions feature space. Points needing fewer splits to isolate are scored as anomalies. Excels at global outliers in high-dimensional data. |
| **Local Outlier Factor** | Compares local density against neighbours. Excels at contextual / local anomalies that IF may miss in dense clusters. Runs in `novelty=True` mode for inference. |
| **Weighted Ensemble** | `score = W_IF × IF_score + W_LOF × LOF_score`. Final flag assigned where ensemble score exceeds the 95th-percentile threshold. |
| **SHAP Explainability** | `TreeExplainer` generates per-order feature attributions so every flagged anomaly can be communicated to a business stakeholder in plain terms. |

---

## 🚦 Risk Tier System

Every order receives a continuous ensemble score `[0.0 → 1.0]` and is placed into one of four tiers to prioritise analyst review.

| Tier | Score Range | Meaning | Action |
|---|---|---|---|
| 🟢 **Low** | 0.00 – 0.40 | Normal transaction | No investigation required |
| 🟡 **Medium** | 0.40 – 0.65 | Elevated signal | Sample review recommended |
| 🟠 **High** | 0.65 – 0.80 | Likely anomaly | Manual review queued |
| 🔴 **Critical** | 0.80 – 1.00 | Confirmed leakage | Immediate escalation |

---

## 📦 Outputs & Artefacts

All artefacts are written to `data/model/` at the end of notebook `04`. Intermediate preprocessing artefacts land in `data/processed/`.

**`data/model/` — model outputs**

| File | Size | Type | Description |
|---|---|---|---|
| `isolation_forest.pkl` | 2.6 MB | `MODEL` | Trained Isolation Forest — 300 estimators, contamination 5% |
| `lof_model.pkl` | 134.3 MB | `MODEL` | Trained Local Outlier Factor in novelty detection mode |
| `umap_reducer.pkl` | 2 B | `MODEL` | UMAP dimensionality reducer (placeholder / future use) |
| `scaler.pkl` | 2 KB | `MODEL` | Primary `StandardScaler` for inference |
| `if_scaler.pkl` | 719 B | `MODEL` | Isolation Forest-specific scaler |
| `lof_scaler.pkl` | 719 B | `MODEL` | LOF-specific scaler |
| `minmax_scaler.pkl` | 719 B | `MODEL` | `MinMaxScaler` for ensemble score normalisation |
| `order_anomaly_scores.csv` | 69.3 MB | `DATA` | Full results — IF score, LOF score, ensemble score, risk tier, anomaly rank |
| `flagged_leakage_orders.csv` | 3.6 MB | `DATA` | Anomaly subset only, sorted by ensemble score — ready for business review |
| `shap_feature_importance.csv` | 1 KB | `DATA` | Global SHAP values per feature for model interpretation |
| `model_config.json` | 1 KB | `CONFIG` | Full config snapshot: contamination, weights, threshold, feature list |

**`data/processed/` — preprocessing intermediates**

| File | Size | Type | Description |
|---|---|---|---|
| `df_processed.csv` | 131.3 MB | `DATA` | Full merged 38-feature matrix (input to notebook 04) |
| `features_raw.csv` | 59.1 MB | `DATA` | Pre-scaling feature matrix |
| `features_scaled.csv` | 144.0 MB | `DATA` | `StandardScaled` version of continuous features |
| `feature_variance.png` | 135 KB | `VIZ` | Per-feature variance chart for feature selection review |
| `label_encoders.pkl` | 2 KB | `MODEL` | `LabelEncoder` objects for categorical columns |
| `column_types.pkl` | 742 B | `MODEL` | Column dtype mapping used across notebooks |
| `factorize_maps.pkl` | 515 B | `MODEL` | Factorisation lookup maps for ordinal encoding |
| `ordinal_maps.pkl` | 264 B | `MODEL` | Ordinal encoding maps |
| `scaler.pkl` | 2 KB | `MODEL` | `StandardScaler` fitted on training split |

---

## 🗂️ Project Structure

> **Note:** All `data/` files are hosted on Google Drive (see [§ Data & Artefacts on Google Drive](#-data--artefacts-on-google-drive)) because several files exceed GitHub's 100 MB limit. The notebooks reference relative paths and work identically once the Drive folder is downloaded.

```
revenue-leakage-detection/
├── 01_data_cleaning.ipynb              # stage 1 — raw → clean
├── 02_eda.ipynb                        # stage 2 — exploratory analysis
├── 03_preprocessing_v2.ipynb           # stage 3 — merge + feature engineering
├── 04_model_isolation_forest.ipynb     # stage 4 — train + evaluate + export
│
└── data/                               # ⬇ download from Google Drive
    ├── orders.csv          (74.2 MB)
    ├── payments.csv        (20.4 MB)
    ├── reviews.csv         (37.7 MB)
    ├── shipping.csv        (49.7 MB)
    │
    ├── cleaned/                         # output of notebook 01
    │   ├── orders_clean.csv    (74.1 MB)
    │   ├── payments_clean.csv  (20.7 MB)
    │   ├── reviews_clean.csv   (43.0 MB)
    │   └── shipping_clean.csv  (49.5 MB)
    │
    ├── processed/                       # output of notebook 03
    │   ├── df_processed.csv        (131.3 MB)   # full 38-feature matrix
    │   ├── features_raw.csv         (59.1 MB)   # pre-scaling features
    │   ├── features_scaled.csv     (144.0 MB)   # StandardScaled version
    │   ├── feature_variance.png    (135  KB)    # variance chart
    │   ├── column_types.pkl        (742  B)
    │   ├── factorize_maps.pkl      (515  B)
    │   ├── label_encoders.pkl        (2  KB)
    │   ├── ordinal_maps.pkl        (264  B)
    │   └── scaler.pkl                (2  KB)
    │
    └── model/                           # output of notebook 04
        ├── isolation_forest.pkl      (2.6 MB)
        ├── lof_model.pkl           (134.3 MB)
        ├── umap_reducer.pkl           (2  B)
        ├── scaler.pkl                 (2  KB)
        ├── if_scaler.pkl            (719  B)
        ├── lof_scaler.pkl           (719  B)
        ├── minmax_scaler.pkl        (719  B)
        ├── model_config.json          (1  KB)
        ├── order_anomaly_scores.csv  (69.3 MB)
        ├── flagged_leakage_orders.csv (3.6 MB)
        └── shap_feature_importance.csv (1  KB)
```

---

## ☁️ Data & Artefacts — Google Drive

> GitHub enforces a **100 MB per-file limit**. Several files in this project exceed that (`lof_model.pkl` → 134 MB, `features_scaled.csv` → 144 MB, `df_processed.csv` → 131 MB), so the entire `data/` directory is hosted on Google Drive.

**📂 [Open the shared Drive folder](https://drive.google.com/drive/u/1/folders/1Dwl7nG6jfQqFhQJoaIeNIfwRodmL7H_Q)**

The folder mirrors the layout below exactly. Download it and place it at the repo root before running any notebook.

| Sub-folder | Contents | Total size |
|---|---|---|
| `data/` (root) | 4 raw CSVs | ~182 MB |
| `data/cleaned/` | 4 cleaned CSVs (output of nb 01) | ~187 MB |
| `data/processed/` | 38-feature matrices + encoders + scaler (output of nb 03) | ~335 MB |
| `data/model/` | Trained models + scored orders + SHAP + config (output of nb 04) | ~210 MB |

---

## 🚀 Installation

**Requirements:** Python 3.10+

```bash
pip install pandas numpy scikit-learn shap matplotlib seaborn scipy joblib notebook
```

Or pin versions for full reproducibility:

```bash
pip install -r requirements.txt
```

<details>
<summary>Suggested <code>requirements.txt</code></summary>

```
pandas>=2.0
numpy>=1.24
scikit-learn>=1.3
shap>=0.44
matplotlib>=3.7
seaborn>=0.12
scipy>=1.11
joblib>=1.3
notebook>=7.0
```

</details>

> ⚠️ **Before running notebook 01:** Confirm `data/orders.csv`, `data/payments.csv`, `data/shipping.csv`, and `data/reviews.csv` are present. If you downloaded the full Drive folder, all three sub-directories (`cleaned/`, `processed/`, `model/`) are pre-populated and you can run any notebook in isolation.

---

## ▶️ How to Run

**Step 0 — Download data from Google Drive:**

```
📂 https://drive.google.com/drive/u/1/folders/1Dwl7nG6jfQqFhQJoaIeNIfwRodmL7H_Q
```

Download the entire `data/` folder and place it at the repo root. Your directory should look like:

```
revenue-leakage-detection/
├── 01_data_cleaning.ipynb
├── ...
└── data/
    ├── orders.csv
    ├── payments.csv
    ├── reviews.csv
    └── shipping.csv
```

**Option A — Jupyter (recommended for exploration):**

```bash
jupyter notebook
# open notebooks in order: 01 → 02 → 03 → 04
```

**Option B — Headless execution:**

```bash
jupyter nbconvert --to notebook --execute 01_data_cleaning.ipynb --output 01_data_cleaning.ipynb
jupyter nbconvert --to notebook --execute 02_eda.ipynb --output 02_eda.ipynb
jupyter nbconvert --to notebook --execute 03_preprocessing_v2.ipynb --output 03_preprocessing_v2.ipynb
jupyter nbconvert --to notebook --execute 04_model_isolation_forest.ipynb --output 04_model_isolation_forest.ipynb
```

**Expected execution order:**

```
01 → cleaned CSVs ready
02 → EDA charts + insights
03 → df_processed.csv (38-feature matrix)
04 → trained models + scored orders + SHAP + dashboards
```

---

## 💼 Business Impact

This system transforms passive financial data into an **actionable anomaly queue**, enabling operations and finance teams to:

- **Recover unpaid revenue** from COD orders that were fulfilled but never collected
- **Prevent duplicate payments** to sellers through automated flag detection
- **Audit shipping fees** where the charged amount deviates from actual logistics cost
- **Prioritise investigation effort** via the four-tier scoring system — analysts focus on `Critical` and `High` first
- **Explain every flag** to a non-technical stakeholder using SHAP feature attribution, making findings auditable and defensible
- **Monitor trends over time** through the monthly leakage rate dashboard, enabling early detection of systemic process failures

> At a ~5% leakage rate across 298K orders, even a 1% improvement in detection translates to thousands of recovered transactions.

---

## 🔭 Future Improvements

| Area | Idea |
|---|---|
| **Model** | Tune `W_IF` / `W_LOF` ensemble weights via held-out precision/recall optimisation |
| **Model** | Experiment with AutoEncoder or One-Class SVM as a third ensemble member |
| **Features** | Add seller-level aggregation features (seller anomaly rate, avg discount per seller) |
| **Features** | Incorporate product category embeddings to capture cross-category pricing anomalies |
| **Deployment** | Wrap notebook 04 inference path into a FastAPI microservice for real-time scoring |
| **Monitoring** | Implement distribution drift detection (PSI / KL divergence) on incoming order batches |
| **Explainability** | Build an interactive SHAP dashboard (Streamlit or Gradio) for analyst self-service |
| **Labelling** | Use flagged orders to bootstrap a labelled dataset and transition to semi-supervised learning |

---

## 📄 License

This project is released under the [MIT License](LICENSE).

---

<div align="center">

**Revenue Leakage Detection** &nbsp;·&nbsp; Isolation Forest + LOF Ensemble &nbsp;·&nbsp; 298,323 orders &nbsp;·&nbsp; 38 features

*Built with Python · scikit-learn · SHAP · Pandas · Seaborn*

</div>
