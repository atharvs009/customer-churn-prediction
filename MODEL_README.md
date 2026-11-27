# Customer Churn Prediction Using Ensemble Learning

Predicts which customers are likely to discontinue a service and explains the factors behind each prediction.

## Quick start
```bash
pip install -r requirements.txt
jupyter notebook churn_prediction.ipynb     # Run All (~2 min)
```
Outputs: figures in `figures/`, at-risk customer list in `data/at_risk_customers.csv`.

## Project structure
| Path | Purpose |
|---|---|
| `churn_prediction.ipynb` | Full pipeline: EDA, preprocessing, experiments, evaluation, explainability |
| `data/churn.csv` | Dataset (synthetic by default; replace with your own, see below) |
| `data/at_risk_customers.csv` | Flagged customers with churn probability and top risk factors |
| `figures/` | All plots used in the report |

## Dataset
7,000 customers, 21 features, ~26% churn (imbalanced). Covers the five information groups in the brief: customer profile, subscription details, billing/transactions, service usage, and complaints/interactions.

The data is **synthetic**: generated from a hidden logistic mechanism with noise, interactions, and injected missing values. To use real data (e.g. Kaggle Telco Churn), save it as `data/churn.csv` with `customer_id` and a binary `churn` column, then adjust feature engineering in Section 4.

## Preprocessing
- Row-wise engineered features: complaint rate, engagement score, charge-per-tenure-month, month-to-month flag
- Median imputation + standard scaling (numeric), one-hot encoding (categorical)
- Stratified 80/20 split; all steps inside an sklearn `Pipeline` so cross-validation does not leak
- Test set used once, at the end

## Experiments
5-fold stratified CV on the training set. Primary metric: PR-AUC (class imbalance).

| Model | CV ROC-AUC | CV PR-AUC |
|---|---|---|
| Logistic Regression | 0.800 | 0.587 |
| Soft Voting (LR+RF+XGB+LGBM) | 0.795 | 0.581 |
| Stacking (RF+XGB+LGBM → LR) | 0.790 | 0.572 |
| XGBoost | 0.786 | 0.564 |
| Random Forest | 0.783 | 0.561 |
| LightGBM | 0.780 | 0.560 |
| Extra Trees | 0.775 | 0.551 |
| HistGradientBoosting | 0.774 | 0.548 |
| Decision Tree | 0.740 | 0.473 |

Also: class-imbalance ablation (reweighting raises recall at 0.5 from 0.39 to 0.67 without changing AUC) and randomized-search tuning of XGBoost (25 iterations, optimizing PR-AUC).

## Test-set results (held out, n = 1,400)
| Model | ROC-AUC | PR-AUC |
|---|---|---|
| Logistic Regression (baseline) | 0.814 | 0.610 |
| XGBoost (tuned) | 0.806 | 0.600 |
| Soft Voting | 0.806 | 0.595 |
| Stacking | 0.801 | 0.582 |
| Random Forest | 0.797 | 0.559 |

**Business threshold.** With an assumed cost of 5 units for a missed churner vs. 1 unit for an unnecessary retention offer, the threshold chosen from out-of-fold training predictions is **0.37**. At that threshold the tuned XGBoost reaches recall 0.87 / precision 0.43 on the test set, cutting total cost from 791 (threshold 0.5) to 671, versus 1,865 for contacting nobody. The top risk decile captures 27.6% of all churners and the top 30% captures 60.9%.

## Explainability
Permutation importance (global, model-agnostic) and TreeSHAP (global and per-customer). The strongest drivers are tenure, contract type, falling usage, slow complaint resolution, unresolved complaints and high monthly charges. These match how the synthetic data was generated, which is a useful sanity check that the model recovered the real signal. Each flagged customer in `at_risk_customers.csv` lists their top three risk-increasing factors.

## Limitations
- **Logistic regression matches or beats the ensembles here.** The synthetic generator is nearly linear in the logit, so there is little non-linear structure for trees to exploit, and gaps between top models are within one CV standard deviation (~0.03 PR-AUC). Ensembles should be re-evaluated on real data.
- **Synthetic data:** absolute scores do not reflect real-world performance.
- **Association, not causation:** SHAP explains the model, not what causes churn. Use A/B tests or uplift modelling before acting on drivers.
- **Leakage/timing:** in production, features must be measured early enough to act before the churn event. Use time-based validation on real data.
- **Calibration:** class weighting inflates probabilities; recalibrate before using them as true risks.
- **Cost assumptions** (5:1) are illustrative; use real customer value and offer cost.
- **Fairness and drift:** review use of attributes like `age`; monitor and retrain over time.

## Demonstration outline (5 minutes)
1. Problem and business motivation (who is at risk, what can we do)
2. Data and preprocessing (one slide)
3. Model comparison chart (`figures/04_model_comparison.png`) and the honest takeaway
4. Threshold choice from business cost (`06_threshold_and_confusion.png`)
5. Explanation: SHAP summary + one customer waterfall (`08`, `10`)
6. Limitations and next steps (time-aware validation, survival analysis, uplift modelling)
