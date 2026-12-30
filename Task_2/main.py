import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import MinMaxScaler
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt


df = pd.DataFrame({
    'age': [25, None, 40, 35, None],
    'income': [30000, 45000, None, 80000, 52000],
    'city': ['Chennai', 'Mumbai', None, 'Chennai', 'Delhi'],
    'size': ['S', 'L', 'M', 'S', 'L']
})
print("Original DataFrame:")
print(df)

from sklearn.impute import SimpleImputer
imputer = SimpleImputer(strategy='median')
df[['age', 'income']] = imputer.fit_transform(
    df[['age', 'income']]
)
print("After handling missing values:")
print(df)

scaler = StandardScaler()
df[['age_scaled', 'income_scaled']] = scaler.fit_transform(
    df[['age', 'income']]
)
print("After StandardScaler:")
print(df)
print("\nMean after scaling:")
print(df[['age_scaled', 'income_scaled']].mean())
print("\nStandard deviation after scaling:")
print(df[['age_scaled', 'income_scaled']].std(ddof=0))

minmax = MinMaxScaler()
df[['age_minmax', 'income_minmax']] = minmax.fit_transform(
    df[['age', 'income']]
)
print("After MinMaxScaler:")
print(df)
print("\nMinimum values:")
print(df[['age_minmax', 'income_minmax']].min())
print("\nMaximum values:")
print(df[['age_minmax', 'income_minmax']].max())

cancer = load_breast_cancer()
X = pd.DataFrame(
    cancer.data,
    columns=cancer.feature_names
)
y = cancer.target
print("Breast Cancer Dataset:")
print(X.head())
print("\nDataset Shape:", X.shape)
print("\nTarget Names:", cancer.target_names)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
print("Training data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)
y_pred = knn.predict(X_test)
accuracy_without_scaling = accuracy_score(
    y_test,
    y_pred
)
print("KNN without scaling:", accuracy_without_scaling)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
knn_scaled = KNeighborsClassifier(n_neighbors=5)
knn_scaled.fit(X_train_scaled, y_train)
y_pred_scaled = knn_scaled.predict(X_test_scaled)
accuracy_with_scaling = accuracy_score(
    y_test,
    y_pred_scaled
)


print("KNN with scaling:", accuracy_with_scaling)


dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train, y_train)
y_pred_dt = dt.predict(X_test)
accuracy_dt_without_scaling = accuracy_score(
    y_test,
    y_pred_dt
)
print("Decision Tree without scaling:",
      accuracy_dt_without_scaling)


dt_scaled = DecisionTreeClassifier(random_state=42)
dt_scaled.fit(X_train_scaled, y_train)
y_pred_dt_scaled = dt_scaled.predict(X_test_scaled)
accuracy_dt_with_scaling = accuracy_score(
    y_test,
    y_pred_dt_scaled
)
print("Decision Tree with scaling:",
      accuracy_dt_with_scaling)


results = pd.DataFrame({
    'Model': [
        'KNN without scaling',
        'KNN with scaling',
        'Decision Tree without scaling',
        'Decision Tree with scaling'
    ],

    'Accuracy': [
        accuracy_without_scaling,
        accuracy_with_scaling,
        accuracy_dt_without_scaling,
        accuracy_dt_with_scaling
    ]
})
print("Model Accuracy Comparison:")
print(results)



plt.figure(figsize=(10, 5))
plt.bar(
    results['Model'],
    results['Accuracy'],
    color=['orange', 'green', 'blue', 'purple']
)
plt.title("Model Accuracy Comparison")
plt.xlabel("Machine Learning Models")
plt.ylabel("Accuracy")
plt.xticks(rotation=25, ha='right')
plt.ylim(0, 1)
plt.tight_layout()
plt.show()

