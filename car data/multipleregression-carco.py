import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

df = pd.read_csv("cardata.csv")

print("\n========== Dataset ==========\n")
print(df.head())

print("\nDataset Information\n")
print(df.info())

print("\nColumns\n")
print(df.columns)


X = df[['Weight', 'Volume']]
y = df['CO2']


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42
)


model = LinearRegression()

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\n========== Model Details ==========\n")

print("Intercept :", model.intercept_)

print("Coefficients :")

for feature, coef in zip(X.columns, model.coef_):
    print(feature, "=", coef)

result = pd.DataFrame({
    "Actual CO2": y_test.values,
    "Predicted CO2": np.round(y_pred,2)
})

print("\nPrediction Table\n")
print(result)

mae = mean_absolute_error(y_test, y_pred)

mse = mean_squared_error(y_test, y_pred)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_pred)

print("\n========== Performance ==========\n")

print("Mean Absolute Error :", mae)

print("Mean Squared Error :", mse)

print("Root Mean Squared Error :", rmse)

print("R2 Score :", r2)

print("\n========== Custom Prediction ==========\n")

new_car = [[2300,1300]]

prediction = model.predict(new_car)

print("Weight = 2300")

print("Volume = 1300")

print("Predicted CO2 =", prediction[0])
