import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.impute import KNNImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import OrdinalEncoder
from sklearn.preprocessing import LabelEncoder

df = pd.DataFrame({
    'age': [25, None, 40, 35, None],
    'income': [30000, 45000, None, 80000, 52000],
    'city': ['Chennai', 'Mumbai', None, 'Chennai', 'Delhi'],
    'size': ['S', 'L', 'M', 'S', 'L']
})

print("Data: ", df)

imputer = SimpleImputer(strategy='median')
df['age'] = imputer.fit_transform(df[['age']])

print("Dataframe after imputer: ", df)

imputer = SimpleImputer(strategy='most_frequent')
df['city'] = imputer.fit_transform(df[['city']]).ravel()

print("DataFrame after imputer in city:", df)

knn = KNNImputer(n_neighbors=2)
df[['age', 'income']] = knn.fit_transform(df[['age', 'income']])
print("DataFrame after using knn imputation:", df)

encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')

city_encoded = encoder.fit_transform(df[['city']])
city_columns = encoder.get_feature_names_out(['city'])
city_df = pd.DataFrame(
    city_encoded,
    columns=city_columns,
    index=df.index
)
df = pd.concat([df.drop('city', axis=1), city_df], axis=1)
print("After OneHotEncoding city:")
print(df)

ordinal = OrdinalEncoder(
    categories=[['S', 'M', 'L']]
)
df[['size']] = ordinal.fit_transform(df[['size']])
print("After OrdinalEncoding size:")
print(df)

df['purchased'] = ['Yes', 'No', 'Yes', 'No', 'Yes']
label = LabelEncoder()
df['purchased'] = label.fit_transform(df['purchased'])
print("After LabelEncoding target:")
print(df)

print("Final Encoded DataFrame:")
print(df)


