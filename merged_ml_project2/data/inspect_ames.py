import pandas as pd
df = pd.read_csv('ames_housing.csv')
print(f'Shape: {df.shape}')
print(f'Target: SalePrice')
print(f'Missing: {df.isnull().sum().sum()}')
print(f'Columns: {list(df.columns)}')
print(df.dtypes.value_counts())
print(df['SalePrice'].describe())