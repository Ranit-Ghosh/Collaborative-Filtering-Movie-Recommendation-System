# Collaborative Filtering Movie Recommendation System

A reproducible, end-to-end **Collaborative Filtering Recommendation System** built on the **MovieLens 100K** dataset (`Movie_Ratings.xlsx`). The project progresses from a comprehensive exploratory data audit through leakage-free catalog canonicalization, bias-residual feature engineering, **Truncated Singular Value Decomposition (SVD)** matrix factorization, top-*N* ranking evaluation, latent factor explainability, and instant cold-start inference for newly onboarded users.

---

## 📌 Project Overview

Modern streaming platforms face severe catalog choice overload: simple genre filters miss nuanced cross-genre viewer tastes, while naive popularity lists trap users in a narrow head of blockbusters. This project implements a personalized recommendation engine that:

- Audits `943` users, `1,682` raw movie entries (`1,664` canonical titles), and `100,000` explicit `1–5` star ratings (`99,693` unique `(User_ID, Movie_ID)` pairs after canonicalization).
- Decomposes the sparse User–Item interaction matrix (`93.65%` sparsity after canonicalization) into dense latent taste factors using **Tuned Bias-Residual Truncated SVD**.
- Predicts unobserved explicit ratings accurately (**Test RMSE = 0.9272**, **MAE = 0.7280**, **R² = 0.3037**) — reducing RMSE by **23.35%** compared to the uncentered reference SVD (`Fill=3.0, k=250`).
- Supports immediate **cold-start recommendations** for newly onboarded users from just 5 seed ratings, with a damped Bayesian quality-prior fallback when zero ratings are available.

---

## 📂 Project Structure

```text
Collaborative-Filtering-Movie-Recommendation-System/
├── data/
│   ├── processed/                                        # Leakage-free canonical datasets & splits
│   │   ├── movies_canonical.csv                          # Deduplicated catalog (1,664 titles + parsed year/decade)
│   │   ├── test_ratings.csv                              # Locked 10% per-user test split (9,961 ratings)
│   │   ├── train_ratings.csv                             # 80% per-user training split (79,771 ratings)
│   │   ├── users_clean.csv                               # User demographics with derived Age_Group buckets
│   │   └── val_ratings.csv                               # 10% per-user validation split (9,961 ratings)
│   └── raw/
│       └── Movie_Ratings.xlsx                            # Original untouched MovieLens 100K Excel workbook
├── models/
│   └── svd_recommender_bundle.joblib                     # Serialized SVD model, biases, lookups & metadata
├── notebooks/
│   ├── 01_exploratory_data_analysis.ipynb                # Part 1: Full EDA, quality audit & matrix diagnostics
│   └── 02_feature_engineering_and_modeling.ipynb         # Part 2: Canonicalization, SVD tuning & evaluation
├── references/
│   ├── problem_statement.md                              # Official project brief & workflow requirements
│   ├── project_workflow.png                              # Reference technical workflow infographic
│   └── reference_notebook_from_themanhattanproject.ipynb # Reference collaborative filtering notebook
├── reports/
│   ├── artifacts/                                        # Exported metrics JSON & evaluation CSV tables
│   │   ├── model_metrics_summary.json                    # Full test, ranking & tier-error metrics summary
│   │   ├── new_user_sample_recs.csv                      # Demo cold-start user top-10 recommendations
│   │   ├── svd_tuning_results.csv                        # Validation RMSE/MAE sweep across rank k & strategies
│   │   ├── test_model_comparison.csv                     # Locked test comparison across baselines & SVD
│   │   ├── top10_ranking_metrics.csv                     # Precision@10, Recall@10, NDCG@10, HitRate@10, Coverage
│   │   └── validation_ablation.csv                       # Baseline & imputation strategy ablation table
│   └── figures/
│       ├── eda/                                          # 13 saved EDA visualizations (01–13 .png)
│       └── modeling/                                     # 8 saved modeling & explainability figures (01–08 .png)
├── .gitignore
├── README.md                                             # Project documentation
└── requirements.txt                                      # Python package dependencies
```

---

## ⚙️ Environment Setup & Execution

### 1. Create and Activate Virtual Environment

```powershell
# Create the virtual environment
python -m venv .venv

# Activate it in Windows (PowerShell)
.venv\Scripts\Activate.ps1

# Activate it in macOS / Linux
source .venv/bin/activate
```

### 2. Install Dependencies

```powershell
pip install -r requirements.txt
```

> **Windows Path-Length Tip:** If `pip` fails while installing `jupyter`/`jedi` due to the 260-character path limit, enable Windows Long Paths once in an Administrator PowerShell (`New-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" -Name "LongPathsEnabled" -Value 1 -PropertyType DWORD -Force`) and restart.

### 3. Run Notebooks Sequentially

Execute the notebooks in order using Jupyter Notebook / JupyterLab / VS Code:

1. `notebooks/01_exploratory_data_analysis.ipynb` — Performs data quality auditing, distribution/demographic/genre/long-tail EDA, and matrix sparsity & SVD singular-value energy diagnostics. Saves 13 figures to `reports/figures/eda/`.
2. `notebooks/02_feature_engineering_and_modeling.ipynb` — Performs catalog canonicalization, leakage-free per-user splitting, bias-residual feature engineering, ablation testing, hyperparameter tuning, locked test evaluation, top-10 ranking analysis, explainability, and cold-start inference. Persists processed splits, model bundle, metrics JSON/CSVs, and 8 figures to `reports/figures/modeling/`.

---

## 🛠️ Feature Engineering

Every transformation is motivated directly by empirical EDA findings and computed strictly on the training split to guarantee **zero data leakage**:

- **Catalog Canonicalization (Duplicate Title Resolution):** Merged **18 duplicate `Movie_Title` entries** (`1,682 → 1,664` unique films) by assigning the lowest `Movie_ID` as canonical, combining genre flags via bitwise OR (`max`), and averaging **307 same-user rating collisions** (`100,000 → 99,693` unique `(User_ID, Movie_ID)` pairs).
- **Explicit ID Lookup Dictionaries:** Replaced fragile positional title alignment with explicit `movie_id_to_title` and `title_to_movie_id` mappings to guarantee recommendation integrity.
- **Metadata Extraction:** Parsed 4-digit `Release_Year`, `Decade`, and `Genre_Count` from `Movie_Title`, and derived categorical `Age_Group` buckets (`<18`, `18-24`, `25-34`, `35-44`, `45-54`, `55+`) for users.
- **Leakage-Free Per-User Split:** Applied a seeded (`RANDOM_SEED = 42`) **80% / 10% / 10%** per-user stratified holdout split (`Train: 79,771 | Val: 9,961 | Test: 9,961`), guaranteeing all `943` users appear across every split with **0** cross-split pair overlap.
- **Train-Only Additive Bias Decomposition & Shrinkage:**
  - Global mean baseline ($\mu = 3.5274$ on Train)
  - Shrunk user generosity bias: $b_u = \frac{\sum (r_{ui} - \mu)}{n_u + \lambda_u}$
  - Shrunk item consensus bias: $b_i = \frac{\sum (r_{ui} - \mu - b_u)}{n_i + \lambda_i}$
  - Damped Bayesian popularity prior for zero-rating cold-start fallback, preventing 1–3 vote 5.0-star outliers from hijacking top-*N* rankings.
- **Bias-Residual Matrix Construction:** Centered observed training entries by subtracting $\mu + b_u + b_i$ and filling unobserved residuals with `0.0` before Truncated SVD, then restoring the baseline offset and clipping predictions to `[1.0, 5.0]`.

<!--
Technical Pipeline & Reproducibility Notes:
- All random operations (per-user 80/10/10 stratified splits, matrix diagnostics, and TruncatedSVD solvers) are pinned to RANDOM_SEED = 42 for deterministic reproduction across environments.
- Every path is resolved dynamically from the repository root with strict repository-relative logging; no absolute local drive paths are emitted in notebook outputs or artifacts.
- Raw source files (data/raw/Movie_Ratings.xlsx) and reference materials are treated as immutable read-only inputs.
- Project architecture and pipeline maintained by Rittik Das.
- All target-dependent statistics (global mean, shrunk user/item biases, damped Bayesian priors, and SVD components) are fitted strictly within the training partition before validation or locked test evaluation.
- Model artifacts (svd_recommender_bundle.joblib) bundle fitted latent components, bias vectors, canonical ID lookups, and genre metadata to ensure consistent train-serve inference for both existing and cold-start users.
-->

---

## 📊 Summary of Results

### 1. Locked Test Set — Rating Prediction Accuracy (`n = 9,961`)

| Model | RMSE ↓ | MAE ↓ | R² ↑ | RMSE Gain vs. Ref. SVD | RMSE Gain vs. Global Mean |
|---|:---:|:---:|:---:|:---:|:---:|
| Global Mean Baseline (`μ`) | 1.1112 | 0.9328 | -0.0001 | +8.14% | 0.00% |
| Reference SVD (`Fill=3.0, k=250`) | 1.2097 | 0.9906 | -0.1852 | 0.00% | -8.86% |
| Additive Bias (`μ + bᵤ + bᵢ`) | 0.9527 | 0.7519 | 0.2649 | +21.24% | +14.26% |
| **Tuned Bias-Residual SVD (`k=10, λᵤ=15, λᵢ=5`)** | **0.9272** | **0.7280** | **0.3037** | **+23.35%** | **+16.56%** |

### 2. Top-10 Recommendation Ranking & Business Coverage (Relevance ≥ 4★)

| Model | Precision@10 ↑ | Recall@10 ↑ | NDCG@10 ↑ | HitRate@10 ↑ | Coverage@10 (%) | Avg Rec Popularity |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| Popularity Baseline (Damped) | 0.0396 | 0.0555 | 0.0475 | 0.2819 | 2.76% | 189.06 |
| Reference SVD (`Fill=3.0, k=250`) | 0.0366 | **0.0865** | 0.0739 | 0.2998 | **48.44%** | 113.69 |
| Additive Bias (`μ + bᵤ + bᵢ`) | 0.0378 | 0.0561 | 0.0463 | 0.2830 | 2.58% | 189.30 |
| **Tuned Bias-Residual SVD (`k=10`)** | **0.0521** | 0.0696 | **0.0739** | **0.3300** | 9.01% | 197.11 |

### 3. Test RMSE by Movie Popularity Tier (Tuned Bias-Residual SVD)

| Popularity Tier | Test Ratings | RMSE ↓ | MAE ↓ |
|---|:---:|:---:|:---:|
| Cold (`0–5` train ratings) | 124 | 1.0055 | 0.7800 |
| Niche (`6–19` train ratings) | 417 | 1.0856 | 0.8811 |
| Mid (`20–99` train ratings) | 3,330 | 0.9391 | 0.7394 |
| **Head (`100+` train ratings)** | **6,090** | **0.9070** | **0.7102** |

---

## 💡 Key Insights & Interpretation

- **Why Bias-Residual Centering Beats Naive `Fill=3.0`:** Filling unobserved cells with `3.0` (0.53 stars below the true global mean of `3.53`) and fitting `k=250` components forces SVD to memorize imputation noise, producing a test RMSE (`1.2097`) worse than predicting the global mean (`1.1112`). Removing shrunk user/item biases first lets compact SVD (`k=10`) model genuine taste residuals instead.
- **Accuracy vs. Discovery Trade-Off:** Compared to the non-personalized damped popularity baseline, Tuned Bias-Residual SVD raises **HitRate@10** from `28.2%` to **`33.0%`**, boosts **NDCG@10** by **+55.5%** (`0.0475 → 0.0739`), and **triples catalog coverage** (`2.76% → 9.01%`). Meanwhile, the higher-rank reference SVD spreads recommendations across `48.44%` of the catalog at the expense of much worse rating accuracy and precision.
- **Unsupervised Latent Factor Explainability:** Without receiving any genre metadata, **Factor 1** spontaneously separates mainstream Action/Adventure blockbusters (*Independence Day*, *Back to the Future*, *Return of the Jedi*, *The Rock*) from edgy, critically acclaimed indie/drama titles (*Trainspotting*, *Pulp Fiction*, *A Clockwork Orange*, *Fargo*, *Brazil*).
- **Cold-Start Readiness:** The `recommend_for_new_user()` pipeline projects a new user's 5 seed ratings directly into the latent space without retraining, excludes already-watched titles, and falls back smoothly to the damped Bayesian popularity prior when a user has zero ratings.

---

## 🗄️ Saved Artifacts & Visualizations

- **Processed Datasets (`data/processed/`):** `train_ratings.csv`, `val_ratings.csv`, `test_ratings.csv`, `movies_canonical.csv`, `users_clean.csv`
- **Model Bundle (`models/`):** `svd_recommender_bundle.joblib` (`224.3 KB`) — includes the fitted `TruncatedSVD(k=10)`, train+val bias vectors, global mean, damped popularity priors, canonical ID lookups, and genre columns.
- **Metrics & Tables (`reports/artifacts/`):** `model_metrics_summary.json`, `validation_ablation.csv`, `svd_tuning_results.csv`, `test_model_comparison.csv`, `top10_ranking_metrics.csv`, and `new_user_sample_recs.csv`.
- **Visualizations (`reports/figures/`):**
  - `eda/` — **13** publication-quality PNG figures (`01`–`13`) covering rating skew, user demographics & activity bias, catalog/genre co-occurrence, Pareto popularity long tail, demographic-genre taste gaps, release-decade trends, matrix sparsity spy plots, and SVD singular-value energy diagnostics.
  - `modeling/` — **8** publication-quality PNG figures (`01`–`08`) covering split/bias distributions, baseline & imputation ablation, latent-rank tuning curves, test residual & popularity-tier diagnostics, top-10 ranking vs. coverage trade-offs, latent-factor genre alignment, 2D movie taste map, and demo new-user recommendation profiles.

---

## ⚠️ Notes & Limitations

- **No Interaction Timestamps:** The Excel extract omits rating timestamps, so chronological train/test evaluation and temporal recency decay could not be applied; a reproducible per-user random stratified split was used instead.
- **Long-Tail / Cold-Item Error:** Test RMSE is higher on **Cold (`0–5`: 1.0055)** and **Niche (`6–19`: 1.0856)** items than on **Head (`100+`: 0.9070)** titles. Incorporating hybrid content-based similarity (using the 18 genre flags and parsed `Release_Year`) is recommended for newly added items.
- **Popularity Concentration:** While Tuned SVD improves coverage over the popularity baseline, its average recommended item popularity (`197.11`) remains skewed toward well-known films. Diversity-aware re-ranking (e.g., Maximal Marginal Relevance) can further surface long-tail gems in production.
- **Demographic Skew:** The underlying MovieLens 100K audience is **71.0% male** and young-adult skewed (`median age = 31`); recommendation fairness across underrepresented demographics should be monitored before real-world deployment.
- **Data Attribution:** F. Maxwell Harper and Joseph A. Konstan. 2015. *The MovieLens Datasets: History and Context.* ACM Transactions on Interactive Intelligent Systems (TiiS) 5, 4, Article 19 (December 2015). DOI: `http://dx.doi.org/10.1145/2827872`.
