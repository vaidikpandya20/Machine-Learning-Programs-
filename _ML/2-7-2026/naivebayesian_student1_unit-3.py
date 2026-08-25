import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OrdinalEncoder, LabelEncoder
from sklearn.naive_bayes import CategoricalNB
from sklearn.metrics import accuracy_score

df_comp = pd.read_csv("d:/xyz/student_SupervisedLearning.csv")

feature_encoder = OrdinalEncoder()
X_comp = feature_encoder.fit_transform(df_comp[['Age','Income','Student','Creditrating']])

traget_encoder = LabelEncoder()
y_comp = traget_encoder.fit_transform(df_comp['Buyscomputer'])

X_train, X_test, y_train, y_test = train_test_split(X_comp, y_comp, test_size=0.5, random_state=42)

nb_model = CategoricalNB()
nb_model.fit(X_train, y_train)

y_pred = nb_model.predict(X_test)
print(f"Accuracy : {accuracy_score(y_test, y_pred) * 100:.2f}%")


