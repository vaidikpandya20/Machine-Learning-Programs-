import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC


# Function
def classification_result(file_name, target_column):

    print("\n===================================================")
    print("Dataset :", file_name)
    print("===================================================")

    # Load Dataset
    df = pd.read_csv(file_name)

    # Convert text columns into numbers
    le = LabelEncoder()
    for col in df.columns:
        if df[col].dtype == "object":
            df[col] = le.fit_transform(df[col].astype(str))

    # Fill Missing Values
    df.fillna(df.mean(numeric_only=True), inplace=True)

    # Features and Target
    X = df.drop(target_column, axis=1)
    y = df[target_column]

    # Train-Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Algorithms
    algorithms = {
        "Logistic Regression": LogisticRegression(max_iter=5000),
        "Decision Tree": DecisionTreeClassifier(),
        "Random Forest": RandomForestClassifier(),
        "KNN": KNeighborsClassifier(),
        "Naive Bayes": GaussianNB(),
        "Support Vector Machine": SVC()
    }

    # Run All Algorithms
    for name, model in algorithms.items():

        model.fit(X_train, y_train)

        pred = model.predict(X_test)

        print("\n------------------------------")
        print(name)
        print("------------------------------")
        print("Accuracy :", accuracy_score(y_test, pred))
        print("Precision :", precision_score(y_test, pred, average="weighted"))
        print("Recall :", recall_score(y_test, pred, average="weighted"))
        print("F1 Score :", f1_score(y_test, pred, average="weighted"))


# =====================================
# Spambase Dataset
# =====================================
classification_result("spambase.csv", "capital_run_length_total")
