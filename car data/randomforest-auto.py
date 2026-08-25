import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

# Load Dataset
df = pd.read_csv("auto-mpg (2).csv")

print(df.head())

# Remove Car Name
if 'car name' in df.columns:
    df = df.drop('car name', axis=1)

# Replace ? with NaN
df = df.replace('?', np.nan)

# Convert horsepower
df['horsepower'] = df['horsepower'].astype(float)

# Fill Missing Values
df = df.fillna(df.mean(numeric_only=True))

print("\nMissing Values")
print(df.isnull().sum())

# Features
X = df.drop('mpg', axis=1)

# Target
y = df['mpg']

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# Create Model
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

# Train
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

print("\n===== Performance =====")

print("MAE :", mean_absolute_error(y_test,y_pred))

print("MSE :", mean_squared_error(y_test,y_pred))

print("RMSE :", np.sqrt(mean_squared_error(y_test,y_pred)))

print("R2 Score :", r2_score(y_test,y_pred))

print("\nPrediction Table")

result = pd.DataFrame({
    "Actual MPG": y_test.values,
    "Predicted MPG": np.round(y_pred,2)
})

print(result)
