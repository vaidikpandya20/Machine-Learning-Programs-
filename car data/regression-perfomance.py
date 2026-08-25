import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

# Load Dataset
df = pd.read_csv("cardata.csv")

print(df.head())

# Features
X = df[['Weight','Volume']]

# Target
y = df['CO2']

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# Create Model
model = LinearRegression()

# Train Model
model.fit(X_train,y_train)

# Prediction
y_pred = model.predict(X_test)

# Evaluation

mae = mean_absolute_error(y_test,y_pred)

mse = mean_squared_error(y_test,y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test,y_pred)

print("\n===== Regression Performance =====")

print("Mean Absolute Error :", mae)

print("Mean Squared Error :", mse)

print("Root Mean Squared Error :", rmse)

print("R2 Score :", r2)

print("\nIntercept :", model.intercept_)

print("\nCoefficients")

for feature, coef in zip(X.columns, model.coef_):
    print(feature, "=", coef)

print("\nPrediction Table")

result = pd.DataFrame({
    "Actual": y_test.values,
    "Predicted": np.round(y_pred,2)
})

print(result)
