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


# ==============================
# Function to Evaluate Algorithm
# ==============================
def evaluate(file_name, target_column, model):

    # Load Dataset
    df = pd.read_csv(file_name)

    # Convert Categorical Columns to Numeric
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
        X, y,
        test_size=0.2,
        random_state=42
    )

    # Train Model
    model.fit(X_train, y_train)

    # Prediction
    pred = model.predict(X_test)

    # Return Metrics
    return (
        accuracy_score(y_test, pred),
        precision_score(y_test, pred, average="weighted"),
        recall_score(y_test, pred, average="weighted"),
        f1_score(y_test, pred, average="weighted")
    )


# ==============================
# Algorithms
# ==============================
algorithms = {
    "Logistic Regression": LogisticRegression(max_iter=5000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42),
    "KNN": KNeighborsClassifier(),
    "Naive Bayes": GaussianNB(),
    "Support Vector Machine": SVC()
}


# ==============================
# Compare Both Datasets
# ==============================
results = []

for name, model in algorithms.items():

    titanic = evaluate("titanic.csv", "Survived", model)
    spam = evaluate("spambase.csv", "spam", model)

    results.append([
        name,
        round(titanic[0],4),
        round(spam[0],4),
        round(titanic[1],4),
        round(spam[1],4),
        round(titanic[2],4),
        round(spam[2],4),
        round(titanic[3],4),
        round(spam[3],4)
    ])


# ==============================
# Create Comparison Table
# ==============================
comparison = pd.DataFrame(results, columns=[
    "Algorithm",
    "Titanic Accuracy",
    "Spambase Accuracy",
    "Titanic Precision",
    "Spambase Precision",
    "Titanic Recall",
    "Spambase Recall",
    "Titanic F1",
    "Spambase F1"
])


# ==============================
# Print Result
# ==============================
print("\n================ COMPARISON OF BOTH DATASETS ================\n")

print(comparison.to_string(index=False))
