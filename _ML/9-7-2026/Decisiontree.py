import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)



def decision_tree_result(file_name, target_column):

    print("\n")
    print("=" * 80)
    print("Dataset :", file_name)
    print("=" * 80)

    # Load Dataset
    df = pd.read_csv(file_name)

    # Convert Text Columns to Numeric
    le = LabelEncoder()

    for col in df.columns:
        if df[col].dtype == "object":
            df[col] = le.fit_transform(df[col].astype(str))

    # Fill Missing values
    df.fillna(df.mean(numeric_only=True), inplace=True)

    # Features and Target
    X = df.drop(target_column, axis=1)
    y = df[target_column]

    # Split Dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )

    # Decision Tree Model
    model = DecisionTreeClassifier(random_state=42)

    # Train Model
    model.fit(X_train, y_train)

    # Prediction
    pred = model.predict(X_test)



    accuracy = accuracy_score(y_test, pred)
    precision = precision_score(y_test, pred, average="weighted")
    recall = recall_score(y_test, pred, average="weighted")
    f1 = f1_score(y_test, pred, average="weighted")

    print("\nPerformance Metrics")
    print("---------------------------------------")
    print("Accuracy  :", round(accuracy,4))
    print("Precision :", round(precision,4))
    print("Recall    :", round(recall,4))
    print("F1 Score  :", round(f1,4))

    # ==========================================================
    # CONFUSION MATRIX
    # ==========================================================

    cm = confusion_matrix(y_test, pred)

    print("\nConfusion Matrix")
    print(cm)

    TN = cm[0][0]
    FP = cm[0][1]
    FN = cm[1][0]
    TP = cm[1][1]

    print("\nConfusion Matrix Explanation")
    print("------------------------------------------------------------")
    print("| Actual \\ Predicted |        0        |        1        |")
    print("------------------------------------------------------------")
    print(f"|        0           | TN = {TN:<6} | FP = {FP:<6} |")
    print(f"|        1           | FN = {FN:<6} | TP = {TP:<6} |")
    print("------------------------------------------------------------")

    # ==========================================================
    # FORMULA CALCULATION
    # ==========================================================

    accuracy_manual = (TP + TN) / (TP + TN + FP + FN)
    precision_manual = TP / (TP + FP)
    recall_manual = TP / (TP + FN)

    if precision_manual + recall_manual == 0:
        f1_manual = 0
    else:
        f1_manual = (2 * precision_manual * recall_manual) / (precision_manual + recall_manual)

    print("\nFormula Calculation")
    print("---------------------------------------")

    print("\nAccuracy Formula")
    print("Accuracy = (TP + TN) / (TP + TN + FP + FN)")
    print(f"= ({TP}+{TN}) / ({TP}+{TN}+{FP}+{FN})")
    print("=", round(accuracy_manual,4))

    print("\nPrecision Formula")
    print("Precision = TP / (TP + FP)")
    print(f"= {TP} / ({TP}+{FP})")
    print("=", round(precision_manual,4))

    print("\nRecall Formula")
    print("Recall = TP / (TP + FN)")
    print(f"= {TP} / ({TP}+{FN})")
    print("=", round(recall_manual,4))

    print("\nF1 Formula")
    print("F1 = 2 × Precision × Recall / (Precision + Recall)")
    print("=", round(f1_manual,4))

    # ==========================================================
    # CONFUSION MATRIX GRAPH
    # ==========================================================

    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(cmap="Blues")
    plt.title("Confusion Matrix - " + file_name)
    plt.show()

    # ==========================================================
    # COMPLETE DECISION TREE
    # ==========================================================

    plt.figure(figsize=(45,25))

    plot_tree(
        model,
        feature_names=X.columns,
        class_names=["0","1"],
        filled=True,
        rounded=True,
        fontsize=7
    )

    plt.title("Complete Decision Tree - " + file_name)

    plt.savefig(
        file_name + "_DecisionTree.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()


# ==========================================================
# TITANIC DATASET
# ==========================================================

print("="*80)
print("          DECISION TREE - TITANIC DATASET")
print("="*80)

decision_tree_result("titanic.csv", "Survived")


# ==========================================================
# SPAMBASE DATASET
# ==========================================================

print("\n")
print("="*80)
print("          DECISION TREE - SPAMBASE DATASET")
print("="*80)

decision_tree_result("spambase.csv", "spam")      # Change spam to class if required
