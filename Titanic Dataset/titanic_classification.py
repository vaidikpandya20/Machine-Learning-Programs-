import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Load dataset
df = pd.read_csv("titanic.csv")

# Remove unwanted columns
df.drop(["PassengerId","Name","Ticket","Cabin"], axis=1, inplace=True)

# Convert categorical columns
le = LabelEncoder()
df["Sex"] = le.fit_transform(df["Sex"])

df["Embarked"] = df["Embarked"].fillna("S")
df["Embarked"] = le.fit_transform(df["Embarked"])

# Fill missing Age
imputer = SimpleImputer(strategy="mean")
df["Age"] = imputer.fit_transform(df[["Age"]])

X = df.drop("Survived", axis=1)
y = df["Survived"]

# Scaling
scaler = StandardScaler()
X = scaler.fit_transform(X)

X_train,X_test,y_train,y_test=train_test_split(
    X,y,test_size=0.2,random_state=42)

models={
    "Logistic Regression":LogisticRegression(max_iter=1000),
    "KNN":KNeighborsClassifier(),
    "SVM":SVC(),
    "Decision Tree":DecisionTreeClassifier(),
    "Random Forest":RandomForestClassifier(),
    "Naive Bayes":GaussianNB()
}

print("="*90)
print("TITANIC DATASET")
print("="*90)

print("{:<22}{:<10}{:<10}{:<10}{:<10}".format(
    "Algorithm","Accuracy","Precision","Recall","F1"))

for name,model in models.items():

    model.fit(X_train,y_train)

    pred=model.predict(X_test)

    acc=accuracy_score(y_test,pred)
    pre=precision_score(y_test,pred)
    rec=recall_score(y_test,pred)
    f1=f1_score(y_test,pred)

    print("{:<22}{:<10.4f}{:<10.4f}{:<10.4f}{:<10.4f}".format(
        name,acc,pre,rec,f1))
