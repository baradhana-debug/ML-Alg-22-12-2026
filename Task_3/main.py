import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

np.random.seed(42)
n = 200
customer_id = range(1, n + 1)
start_date = pd.Timestamp('2020-01-01')
end_date = pd.Timestamp('2025-12-31')

signup_date = start_date + pd.to_timedelta(
    np.random.randint(
        0,
        (end_date - start_date).days + 1,
        n
    ),
    unit='D'
)
last_purchase_date = signup_date + pd.to_timedelta(
    np.random.randint(1, 1000, n),
    unit='D'
)
total_spend = np.random.lognormal(
    mean=8,
    sigma=1,
    size=n
)
visits = np.random.randint(1, 51, n)
churned = np.random.choice(
    [0, 1],
    size=n,
    p=[0.65, 0.35]
)

df = pd.DataFrame({
    'customer_id': customer_id,
    'signup_date': signup_date,
    'last_purchase_date': last_purchase_date,
    'total_spend': total_spend,
    'visits': visits,
    'churned': churned
})

print("Original Customer Dataset:")
print(df)
print("\nDataset Shape:")
print(df.shape)
print("\nDataset Information:")
print(df.info())



df['signup_date'] = pd.to_datetime(df['signup_date'])

df['last_purchase_date'] = pd.to_datetime(
    df['last_purchase_date']
)

reference_date = pd.Timestamp('2026-01-01')
df['signup_year'] = df['signup_date'].dt.year
df['signup_month'] = df['signup_date'].dt.month
df['signup_weekday'] = df['signup_date'].dt.weekday
df['days_since_last_purchase'] = (
    reference_date - df['last_purchase_date']
).dt.days
print("DataFrame after creating date features:")
print(df.head(10))

df['spend_per_visit'] = (
    df['total_spend'] / df['visits']
)

print("DataFrame after creating spend_per_visit:")
print(df[['total_spend', 'visits', 'spend_per_visit']].head(10))

df['log_total_spend'] = np.log1p(df['total_spend'])
print("Before and After Log Transformation:")
print(
    df[['total_spend', 'log_total_spend']].head(10)
)

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
sns.histplot(
    df['total_spend'],
    bins=30,
    kde=True,
    color='blue'
)
plt.title('Before Log Transformation')
plt.xlabel('Total Spend')
plt.ylabel('Frequency')
plt.subplot(1, 2, 2)
sns.histplot(
    df['log_total_spend'],
    bins=30,
    kde=True,
    color='green'
)
plt.title('After Log Transformation')
plt.xlabel('Log Total Spend')
plt.ylabel('Frequency')
plt.tight_layout()
plt.show()

new_features = [
    'signup_year',
    'signup_month',
    'signup_weekday',
    'days_since_last_purchase',
    'spend_per_visit',
    'log_total_spend'
]
correlation = df[new_features + ['churned']].corr()
target_correlation = correlation['churned'].drop('churned')
correlation_table = pd.DataFrame({
    'Feature': target_correlation.index,
    'Correlation with Churn': target_correlation.values
})

correlation_table['Absolute Correlation'] = (
    correlation_table['Correlation with Churn'].abs()
)

correlation_table = correlation_table.sort_values(
    by='Absolute Correlation',
    ascending=False
)
print("Correlation Table:")
print(correlation_table.to_string(index=False))

plt.figure(figsize=(10, 5))
sns.barplot(
    data=correlation_table,
    x='Correlation with Churn',
    y='Feature',
    hue='Feature',
    palette='viridis',
    legend=False
)
plt.title('Correlation of New Features with Churn')
plt.xlabel('Correlation')
plt.ylabel('Features')
plt.axvline(
    x=0,
    color='red',
    linestyle='--'
)
plt.tight_layout()
plt.show()



print("Final Customer Dataset:")
print(df.head(20))
print("\nFinal Dataset Shape:")
print(df.shape)
print("\nFinal Dataset Columns:")
print(df.columns.tolist())