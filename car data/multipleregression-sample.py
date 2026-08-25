import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

# Load Dataset
df = pd.read_csv("cardata.csv")

print("First 5 Records")
print(df.head())

# Independent Variables
X = df[['Weight', 'Volume']]

# Dependent Variable
Y = df['CO2']

# Split Dataset
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y,
    test_size=0.20,
    random_state=42
)

# Create Model
model = LinearRegression()

# Train Model
model.fit(X_train, Y_train)

# Prediction
Y_pred = model.predict(X_test)

# Evaluation

print("\n===== Performance =====")

print("MAE :", mean_absolute_error(Y_test, Y_pred))

print("MSE :", mean_squared_error(Y_test, Y_pred))

print("RMSE :", np.sqrt(mean_squared_error(Y_test, Y_pred)))

print("R2 Score :", r2_score(Y_test, Y_pred))

print("\nIntercept :", model.intercept_)

print("Coefficients")

for name, coef in zip(X.columns, model.coef_):
    print(name, "=", coef)

print("\nPrediction Table")

result = pd.DataFrame({
    "Actual": Y_test.values,
    "Predicted": np.round(Y_pred,2)
})

print(result)
