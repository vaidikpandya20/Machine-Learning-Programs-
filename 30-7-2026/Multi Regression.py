import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

# 1. Read 'multi regression ' sheet
df = pd.read_excel('cr.xlsx', sheet_name='multi regression ')

# 2. Features & Target
X = df[['Area (sq.ft.) (X₁)', 'Bedrooms (X₂)', 'Age (Years) (X₃)']]
y = df['Price ($ Thousand) (Y)']

# 3. Train-Test Split (80-20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. Fit Multiple Regression Model
model = LinearRegression()
model.fit(X_train, y_train)

# 5. Predict & Evaluate
y_pred = model.predict(X_test)

print('=== Multiple Linear Regression ===')
print('Coefficients:', model.coef_)
print('Intercept:', model.intercept_)
print('R2 Score:', r2_score(y_test, y_pred))
print('Mean Squared Error (MSE):', mean_squared_error(y_test, y_pred))
