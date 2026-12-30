
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
import joblib

data = pd.read_csv("data.csv")

X = data.drop("survived", axis=1)
y = data["survived"]

numeric_columns = X.select_dtypes(include=["int64", "float64"]).columns
categorical_columns = X.select_dtypes(include=["object", "bool"]).columns

numeric_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="mean")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_pipeline, numeric_columns),
    ("cat", categorical_pipeline, categorical_columns)
])

model = Pipeline(steps=[
    ("preprocessing", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])

scores = cross_val_score(model, X, y, cv=5, scoring="accuracy")
print("Pipeline CV accuracy:",
      round(scores.mean(), 2), "+/-", round(scores.std(), 2))

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
model.fit(X_train, y_train)

new_rows = X_test.head(3)

predictions = model.predict(new_rows)
print("Predictions for new rows:", predictions)

joblib.dump(model, "pipeline.pkl")
print("Pipeline saved successfully!")

loaded_model = joblib.load("pipeline.pkl")
print("Pipeline loaded successfully!")

new_predictions = loaded_model.predict(new_rows)
print("Predictions after loading:", new_predictions)
