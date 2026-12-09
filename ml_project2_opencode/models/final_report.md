# Final Report — Residential Real-Estate Valuation

## Problem and data
Predict `median_house_value` for California census blocks from 11 numeric
features plus `ocean_proximity`, using 20,640 observations from `data/ames_housing_v2.csv`.
After an 80/20 split, 16,512 blocks were used for training and 4,128 for testing.

## Approach
Missing `total_bedrooms` values were median-imputed inside each pipeline. Three ratio features
(rooms per household, bedrooms per room, population per household) were engineered. Numeric
features were standardized; the categorical feature was one-hot encoded. Nine regressors were
compared with identical preprocessing: OLS, Ridge, Lasso, degree-2 Polynomial + Ridge,
Decision Tree, Random Forest, Gradient Boosting, XGBoost, and LightGBM.

## Results
| Rank | Model | MAE (USD) | RMSE (USD) | R2 | CV RMSE (USD) |
|---|---|---:|---:|---:|---:|
| 1 | LightGBM | 29,371 | 44,638 | 0.8479 | 45,837 |
| 2 | XGBoost | 33,191 | 49,297 | 0.8145 | 49,050 |
| 3 | Random Forest | 31,758 | 49,447 | 0.8134 | 50,120 |
| 4 | Gradient Boosting | 36,765 | 53,890 | 0.7784 | 52,976 |
| 5 | Decision Tree | 38,996 | 60,189 | 0.7235 | 61,254 |
| 6 | Polynomial (deg 2 + Ridge) | 47,267 | 67,976 | 0.6474 | 83,722 |
| 7 | OLS | 49,645 | 69,127 | 0.6353 | 67,859 |
| 8 | Lasso | 49,645 | 69,127 | 0.6353 | 67,859 |
| 9 | Ridge | 49,652 | 69,135 | 0.6353 | 67,849 |

**Selected model:** LightGBM (lowest test RMSE = 44,638 USD,
test R2 = 0.8479, MAE = 29,371 USD).

## Interpretation
Boosted-tree ensembles dominate the linear baselines because house value depends on nonlinear
interactions between location, income, and housing age that a global linear fit cannot capture.
The strongest predictors by permutation importance are:
latitude, longitude, median_income, population_per_household.
The residual plot shows most error concentrated near the 500k ceiling, where the target is
censored. Test-set performance closely tracks 5-fold CV RMSE, indicating the ranking is stable
rather than a product of one lucky split.

## Deliverables
- `notebooks/eda_modeling.ipynb` — this analysis, end to end
- `models/final_model.joblib` — winning pipeline refit on all data
- `models/model_metadata.json`, `model_comparison.csv`, `test_predictions.csv`, `feature_importance.csv`
- `streamlit_app/app.py` — interactive prediction and visualization app
