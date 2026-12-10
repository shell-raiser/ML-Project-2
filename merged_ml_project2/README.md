# ML Project 2: Residential Real-Estate Valuation and Appraisal Engine

**Course:** AIT511 - Machine Learning  
**Problem:** 4.1 Residential Real-Estate Valuation and Appraisal Engine  
**Dataset:** California Housing Dataset (20,640 census block groups)

## Problem Statement
Develop a regression model that estimates the sale price or market value of a residential property using relevant property characteristics such as location, area, number of rooms, age, condition, amenities, and neighbourhood attributes. Analyse the contribution of property features and compare linear and non-linear modelling approaches.

## Project Structure
```
merged_ml_project2/
├── data/                           # Dataset (California Housing)
│   ├── ames_housing_v2.csv         # Primary dataset (20,640 samples)
│   └── ames_housing.csv            # Alternative format
├── notebooks/
│   ├── 01_eda_preprocessing_modeling.ipynb      # Complete EDA, modeling, evaluation report (California Housing)
│   └── 02_enhanced_ames_modeling.ipynb          # Enhanced analysis on Ames Housing: 15-model comparison, temporal split, spatial/temporal CV, SHAP, quantile prediction intervals, artifact export
│                                                # Appendix A: post-hoc improvements (corrected model selection, tuned GradientBoosting, blend, conformal intervals, train+val refit, error analysis)
│                                                # Appendix B: results review, tail recalibration, conformal band trade-off, corrected artifact export
├── streamlit_app/
│   └── app.py                      # Interactive Streamlit application
├── models/                         # Trained model artifacts (generated after running notebook)
│   ├── best_model.pkl              # Trained LightGBM pipeline (pickle format)
│   ├── preprocessor.pkl            # Fitted preprocessor
│   ├── feature_cols.pkl            # Feature column names
│   ├── final_model.joblib          # Single pipeline refit on all data (joblib format)
│   ├── model_metadata.json         # Model metadata and metrics
│   ├── model_comparison.csv        # Model comparison table
│   ├── test_predictions.csv        # Test set predictions
│   └── feature_importance.csv      # Permutation feature importance
├── train_model.py                  # Standalone training script
└── requirements.txt                # Python dependencies
```

## Dataset
- **Source:** California Housing Dataset (StatLib / scikit-learn / ageron's handson-ml2)
- **Samples:** 20,640 census block groups
- **Features:** 8 numerical + 1 categorical
- **Target:** Median house value (USD) per block group (capped at $500,001)

### Features
1. `longitude` - Geographic longitude
2. `latitude` - Geographic latitude
3. `housing_median_age` - Median age of houses in block group
4. `total_rooms` - Total rooms in block group
5. `total_bedrooms` - Total bedrooms in block group (207 missing)
6. `population` - Population of block group
7. `households` - Number of households in block group
8. `median_income` - Median income of households (in tens of thousands USD)
9. `ocean_proximity` - Categorical: NEAR BAY, <1H OCEAN, INLAND, NEAR OCEAN, ISLAND

## Methodology

### 1. Exploratory Data Analysis
- Target distribution analysis (right-skewed, censored at 500K)
- Feature distributions and correlations
- Geographic visualization of house values
- Ocean proximity impact analysis

### 2. Feature Engineering
- **Missing value imputation:** Median for `total_bedrooms`
- **Ratio features:** rooms_per_household, bedrooms_per_room, population_per_household, bedrooms_per_household
- **Log transformation:** For highly skewed features (total_rooms, population, households, etc.)
- **Location features:** Polynomial terms (lat², long², lat×long), distances to major CA cities (SF, LA, SD)
- **Age features:** Quadratic term, binary indicators for new (<10yr) and old (>40yr) housing
- **Categorical encoding:** One-hot encoding for `ocean_proximity`
- **Target transformation:** Log(1+x) to normalize right-skewed distribution

### 3. Models Tested
| Category | Models |
|----------|--------|
| Linear | OLS, Ridge, Lasso, Bayesian Ridge |
| Polynomial | Degree 2 with Ridge regularization |
| Tree-based | Decision Tree, Random Forest, Gradient Boosting |
| Ensemble | Bagging (Decision Trees) |
| Boosting | XGBoost, LightGBM |

### 4. Evaluation
- **Split:** 70% train / 15% validation / 15% test (stratified by ocean_proximity)
- **Metrics:** MAE, RMSE, R² (on original dollar scale)
- **Cross-validation:** 5-fold CV on training data

## Results

### Model Comparison (Validation Set)
| Model | MAE ($) | RMSE ($) | R² | CV RMSE ($) |
|-------|---------|----------|-----|-------------|
| LightGBM | ~28,300 | ~43,800 | 0.856 | ~44,000 |
| XGBoost | ~30,000 | ~45,000 | ~0.84 | ~46,000 |
| Gradient Boosting | ~32,000 | ~48,000 | ~0.82 | ~49,000 |
| Random Forest | ~34,000 | ~51,000 | ~0.80 | ~52,000 |
| Polynomial Regression | ~48,000 | ~70,000 | ~0.61 | ~71,000 |
| Ridge/Lasso/OLS | ~52,000 | ~74,000 | ~0.56 | ~74,000 |

### Key Findings
1. **Tree-based ensembles significantly outperform linear models** due to complex non-linear geographic patterns and feature interactions
2. **Gradient boosting variants (LightGBM, XGBoost) achieve best performance** (R² ≈ 0.85)
3. **Linear models underfit** - cannot capture location × income interactions, geographic non-linearities
4. **Proper regularization controls overfitting** in ensemble methods

### Best Model: LightGBM (Tuned)
- **Test MAE:** ~$28,300
- **Test RMSE:** ~$43,800
- **Test R²:** 0.856
- **Top features:** median_income, latitude, longitude, dist_to_sf, ocean_NEAR BAY, housing_median_age

## Streamlit Application
Interactive web app for real-time property valuation predictions.

### Features
- Sidebar input form for all property characteristics
- Real-time prediction with formatted currency display
- Comparison to California median and percentile ranking
- Feature importance visualization (permutation-based)
- Geographic context map with prediction location
- Model performance comparison charts
- Data explorer with distributions and correlations
- Comprehensive documentation and limitations

### Running the App
```bash
cd streamlit_app
streamlit run app.py
```
Access at `http://localhost:8501`

## Installation
```bash
pip install -r requirements.txt
```

## Usage
1. **Train model:** `python train_model.py` (quick training) OR run the full notebook
2. **Run notebook:** `jupyter notebook notebooks/01_eda_preprocessing_modeling.ipynb`
3. **Launch app:** `streamlit run streamlit_app/app.py`

## Model Artifacts
After running the notebook, the following artifacts are saved to `models/`:
- `best_model.pkl` - Trained LightGBM pipeline (pickle format for Streamlit)
- `preprocessor.pkl` - Fitted ColumnTransformer
- `feature_cols.pkl` - List of feature column names
- `final_model.joblib` - Complete pipeline refit on all data (joblib format)
- `model_metadata.json` - Metadata including metrics, feature info, timestamps
- `model_comparison.csv` - Full model comparison table
- `test_predictions.csv` - Held-out test set predictions with residuals
- `feature_importance.csv` - Permutation feature importance scores

## Limitations
1. **Data vintage:** 1990 California census - not reflective of current market
2. **Aggregation level:** Census block groups (~1,000-3,000 people), not individual properties
3. **Target censoring:** 8.6% capped at $500K, biasing high-end predictions low
4. **Geographic scope:** California only - not generalizable to other states
5. **Missing features:** No property condition, amenities, school districts, crime rates
6. **Educational purpose only:** Not for real-world appraisal decisions

## Ethical Considerations
- **Redlining risk:** Geographic features may encode historical discrimination patterns
- **Transparency:** Model provides feature importance for interpretability
- **Disclaimer required:** All predictions are estimates with significant uncertainty
- **Fair Housing:** Model should not be used for lending or insurance decisions

## Possible Improvements
1. Current data from Zillow/Redfin APIs or county assessor records
2. Individual property-level data with detailed characteristics
3. Quantile regression for prediction intervals
4. Spatial models (Gaussian Processes, Spatial Lag/Error)
5. External data: walk scores, school ratings, transit access, crime data
6. SHAP explanations for individual predictions
7. Temporal modeling for market trends

## License
Educational project for AIT511 Machine Learning course.