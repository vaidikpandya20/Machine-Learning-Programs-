import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn import tree
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# FIXED: No long C: drive path needed anymore! 
# Since iris.csv is in the same 'xyz' folder, we just write the file name.
iris = pd.read_csv("iris.csv")

# define data and target variables (Matched to your CSV's exact column headers)
y = iris["Species"]
x = iris[["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]]

print("--- Data Sample Loaded Successfully ---")
print("Flower Species target labels:\n", y.head())
print("\nFlower Feature measurements:\n", x.head())

# splitting of dataset
x_train, x_test, y_train, y_test = train_test_split(x, y, random_state=50, test_size=0.2)

# model creation and fitting
dtree1 = tree.DecisionTreeClassifier(max_depth=3, random_state=1)
dtree1.fit(x_train, y_train)

# predict the class labels for x_test
y_predict = dtree1.predict(x_test)

# print metrics for your lecture
print('\n================ PERFORMANCE RESULTS ================')
print('Accuracy of Decision Tree-Test: ', accuracy_score(y_test, y_predict))
print('\nConfusion Matrix - Test:\n', confusion_matrix(y_test, y_predict))
print('\nClassification Report:\n', classification_report(y_test, y_predict))
