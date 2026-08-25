import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

# 1. Read 'classification ' sheet from Excel
df = pd.read_excel('cr.xlsx', sheet_name='classification ')

# 2. Preprocessing
df['Internet_Access'] = df['Internet_Access'].fillna('None')
df = df.drop(columns=['Student_ID'])

# 3. Features & Target
X = df.drop(columns=['Result'])
y = df['Result']

# 4. One-Hot Encoding
X = pd.get_dummies(X, drop_first=True)

# 5. Train-Test Split (80-20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 6. Model Evaluation
models = {
    'Random Forest': RandomForestClassifier(random_state=42),
    'Decision Tree': DecisionTreeClassifier(random_state=42),
    'Logistic Regression': LogisticRegression(random_state=42),
}

for name, model in models.items():
  print('===', name, '===')
  model.fit(X_train, y_train)
  y_pred = model.predict(X_test)

  print('Accuracy:', accuracy_score(y_test, y_pred))
  print('Confusion Matrix:\n', confusion_matrix(y_test, y_pred))
  print('Report:\n', classification_report(y_test, y_pred, zero_division=0))
  print('-' * 40)

