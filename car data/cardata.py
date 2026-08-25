import pandas as pd

print("A")

df = pd.read_csv("cardata.csv")

print("B")

print(df.head())

print("C")

df["CO2_Class"] = pd.qcut(df["CO2"], q=3, labels=[0,1,2], duplicates="drop")

print("D")

X = df[["Weight","Volume"]]
y = df["CO2_Class"]

print("E")

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42)

print("F")

from sklearn.linear_model import LogisticRegression

model = LogisticRegression(max_iter=1000)

print("G")

model.fit(X_train, y_train)

print("H")

pred = model.predict(X_test)

print("I")

from sklearn.metrics import accuracy_score

print("Accuracy =", accuracy_score(y_test, pred))
