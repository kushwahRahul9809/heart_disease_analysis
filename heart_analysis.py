import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
df = pd.read_csv("heart_data.csv")

print("First 5 rows:\n", df.head())

# Basic Info
print("\nShape:", df.shape)
print("\nMissing Values:\n", df.isnull().sum())

# Data Cleaning
if 'id' in df.columns:
    df.drop("id", axis=1, inplace=True)

df.fillna(df.mean(numeric_only=True), inplace=True)

# Target variable
df['target'] = df['num'].apply(lambda x: 1 if x > 0 else 0)

# Visualization
sns.countplot(x='target', data=df)
plt.title("Heart Disease Distribution")
plt.show()

plt.figure(figsize=(8,5))
sns.histplot(data=df, x='age', hue='target', bins=30)
plt.show()

plt.figure(figsize=(8,5))
sns.boxplot(x='target', y='chol', data=df)
plt.show()

plt.figure(figsize=(8,5))
sns.countplot(x='sex', hue='target', data=df)
plt.show()

plt.figure(figsize=(10,6))
sns.heatmap(df.corr(numeric_only=True), annot=True)
plt.show()

# Machine Learning
X = df.select_dtypes(include=['int64','float64']).drop(['num','target'], axis=1)
y = df['target']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nReport:\n", classification_report(y_test, y_pred))