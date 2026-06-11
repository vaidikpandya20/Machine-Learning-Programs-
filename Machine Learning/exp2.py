import numpy as np
import pandas as pd
from io import StringIO
from sklearn.impute import SimpleImputer

# Use np.nan instead of np.NaN
narr = np.array([
    [1, 2, 3, 4],
    [np.nan, 6, 7, 8],
    [9, 10, np.nan, 12]
])

print(narr)

df = pd.DataFrame(narr, columns=['A', 'B', 'C', 'D'])

print('---------imputed data with mean---------')
imputer = SimpleImputer(missing_values=np.nan, strategy='mean')

# Compute the mean values
imputer = imputer.fit(df)

# Replace missing values with mean
imputed_data = imputer.transform(df)
print(imputed_data)

print('---------imputed data with median---------')
imputer = SimpleImputer(missing_values=np.nan, strategy='median')

# Compute the median values
imputer = imputer.fit(df)

# Replace missing values with median
imputed_data = imputer.transform(df)
print(imputed_data)

print('---------imputed data with constant---------')
imputer = SimpleImputer(
    missing_values=np.nan,
    strategy='constant',
    fill_value=0
)

# Replace missing values with 0
imputer = imputer.fit(df)
imputed_data = imputer.transform(df)
print(imputed_data)
