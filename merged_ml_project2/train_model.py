import pandas as pd
import numpy as np
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression, Ridge, Lasso, BayesianRidge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, BaggingRegressor
from sklearn.preprocessing import PolynomialFeatures
import xgboost as xgb
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

# Paths
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(PROJECT_ROOT, 'data', 'ames_housing_v2.csv')
MODEL_DIR = os.path.join(PROJECT_ROOT, 'models')
os.makedirs(MODEL_DIR, exist_ok=True)

# Load and prepare data
df = pd.read_csv(DATA_PATH)
df['log_target'] = np.log1p(df['median_house_value'])

# Feature engineering
df_fe = df.copy()
df_fe['total_bedrooms'] = df_fe['total_bedrooms'].fillna(df_fe['total_bedrooms'].median())
df_fe['rooms_per_household'] = df_fe['total_rooms'] / df_fe['households']
df_fe['bedrooms_per_room'] = df_fe['total_bedrooms'] / df_fe['total_rooms']
df_fe['population_per_household'] = df_fe['population'] / df_fe['households']
df_fe['bedrooms_per_household'] = df_fe['total_bedrooms'] / df_fe['households']

skewed_features = ['total_rooms', 'total_bedrooms', 'population', 'households', 
                   'rooms_per_household', 'population_per_household', 'bedrooms_per_household']
for feat in skewed_features:
    df_fe[f'log_{feat}'] = np.log1p(df_fe[feat])

df_fe['lat_long'] = df_fe['latitude'] * df_fe['longitude']
df_fe['lat_sq'] = df_fe['latitude'] ** 2
df_fe['long_sq'] = df_fe['longitude'] ** 2

sf_lat, sf_long = 37.7749, -122.4194
la_lat, la_long = 34.0522, -118.2437
sd_lat, sd_long = 32.7157, -117.1611

df_fe['dist_to_sf'] = np.sqrt((df_fe['latitude'] - sf_lat)**2 + (df_fe['longitude'] - sf_long)**2)
df_fe['dist_to_la'] = np.sqrt((df_fe['latitude'] - la_lat)**2 + (df_fe['longitude'] - la_long)**2)
df_fe['dist_to_sd'] = np.sqrt((df_fe['latitude'] - sd_lat)**2 + (df_fe['longitude'] - sd_long)**2)

ocean_dummies = pd.get_dummies(df_fe['ocean_proximity'], prefix='ocean')
df_fe = pd.concat([df_fe, ocean_dummies], axis=1)

df_fe['age_sq'] = df_fe['housing_median_age'] ** 2
df_fe['is_new'] = (df_fe['housing_median_age'] < 10).astype(int)
df_fe['is_old'] = (df_fe['housing_median_age'] > 40).astype(int)

# Prepare features and target
target_col = 'log_target'
exclude_cols = ['median_house_value', 'log_target', 'ocean_proximity']
feature_cols = [c for c in df_fe.columns if c not in exclude_cols]

X = df_fe[feature_cols]
y = df_fe[target_col]

# Split - use simpler stratification (just ocean_proximity) to avoid sparse bins
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42, stratify=df_fe['ocean_proximity'])
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=df_fe.loc[X_temp.index, 'ocean_proximity'])

# Preprocessing - handle boolean columns as numeric (they're already 0/1 from get_dummies)
numeric_features = X_train.select_dtypes(include=[np.number, 'bool']).columns.tolist()
categorical_features = X_train.select_dtypes(include=['object']).columns.tolist()

print(f'Numeric features: {len(numeric_features)}')
print(f'Categorical features: {len(categorical_features)}')

numeric_transformer = Pipeline(steps=[('imputer', SimpleImputer(strategy='median')), ('scaler', RobustScaler())])
categorical_transformer = Pipeline(steps=[('imputer', SimpleImputer(strategy='most_frequent'))])

preprocessor = ColumnTransformer(transformers=[('num', numeric_transformer, numeric_features), ('cat', categorical_transformer, categorical_features)], remainder='passthrough')

# Train LightGBM
print('Training LightGBM...')
lgbm = lgb.LGBMRegressor(n_estimators=300, random_state=42, n_jobs=-1, max_depth=6, learning_rate=0.1, subsample=0.8, verbose=-1)

pipe = Pipeline([('preprocessor', preprocessor), ('model', lgbm)])
pipe.fit(X_train, y_train)

# Save
joblib.dump(pipe, os.path.join(MODEL_DIR, 'best_model.pkl'))
joblib.dump(preprocessor, os.path.join(MODEL_DIR, 'preprocessor.pkl'))
joblib.dump(feature_cols, os.path.join(MODEL_DIR, 'feature_cols.pkl'))

# Quick eval
y_pred = pipe.predict(X_val)
y_val_orig = np.expm1(y_val)
y_pred_orig = np.expm1(y_pred)

print(f'Val MAE: ${mean_absolute_error(y_val_orig, y_pred_orig):,.0f}')
print(f'Val RMSE: ${np.sqrt(mean_squared_error(y_val_orig, y_pred_orig)):,.0f}')
print(f'Val R2: {r2_score(y_val_orig, y_pred_orig):.4f}')
print('Model saved successfully!')