
# Importing necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score
)

# LOAD DATASET
df = pd.read_csv("disease_diagnosis.csv")

print("First 5 Rows")
print(df.head())

print("\nShape:")
print(df.shape)

print("\nDataset Info:")
print(df.info())

print("\nSummary Statistics:")
print(df.describe())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:", df.duplicated().sum())

# Remove duplicates
df = df.drop_duplicates()

print("\nColumns in Dataset:")
print(df.columns.tolist())


# SET TARGET COLUMN

# Replace with your actual target column name
target_col = "Disease"


# EDA (Exploratory Data Analysis)
plt.figure(figsize=(8,5))
sns.countplot(x=df[target_col])
plt.title("Target Variable Distribution")
plt.xticks(rotation=45)
plt.show()

plt.figure(figsize=(10,8))
sns.heatmap(
    df.select_dtypes(include=np.number).corr(),
    annot=True,
    cmap="coolwarm"
)
plt.title("Correlation Heatmap")
plt.show()

df.hist(figsize=(15,10))
plt.tight_layout()
plt.show()

num_cols = df.select_dtypes(include=np.number).columns

for col in num_cols:
    plt.figure(figsize=(6,3))
    sns.boxplot(x=df[col])
    plt.title(f"Boxplot - {col}")
    plt.show()

# ENCODE CATEGORICAL DATA
encoder = LabelEncoder()

for col in df.columns:
    if df[col].dtype == "object":
        df[col] = encoder.fit_transform(df[col])


# FEATURES AND TARGET
X = df.drop(target_col, axis=1)
y = df[target_col]

# SCALING
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# TRAIN TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.2,
    random_state=42
)

# KNN MODEL
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)

knn_pred = knn.predict(X_test)

knn_acc = accuracy_score(y_test, knn_pred)
knn_f1 = f1_score(y_test, knn_pred, average="weighted")

print("\nKNN Accuracy:", knn_acc)
print("KNN F1 Score:", knn_f1)
print(classification_report(y_test, knn_pred))

cm = confusion_matrix(y_test, knn_pred)
ConfusionMatrixDisplay(cm).plot()
plt.title("KNN Confusion Matrix")
plt.show()

# RANDOM FOREST MODEL
rf = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf.fit(X_train, y_train)

rf_pred = rf.predict(X_test)

rf_acc = accuracy_score(y_test, rf_pred)
rf_f1 = f1_score(y_test, rf_pred, average="weighted")

print("\nRandom Forest Accuracy:", rf_acc)
print("Random Forest F1 Score:", rf_f1)
print(classification_report(y_test, rf_pred))

cm = confusion_matrix(y_test, rf_pred)
ConfusionMatrixDisplay(cm).plot()
plt.title("Random Forest Confusion Matrix")
plt.show()

# MODEL COMPARISON
comparison = pd.DataFrame({
    "Model": ["KNN", "Random Forest"],
    "Accuracy": [knn_acc, rf_acc],
    "F1 Score": [knn_f1, rf_f1]
})

print(comparison)

comparison.plot(
    x="Model",
    y=["Accuracy", "F1 Score"],
    kind="bar",
    figsize=(8,5)
)

plt.title("Model Comparison")
plt.show()

# FEATURE IMPORTANCE
importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": rf.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print(importance)

plt.figure(figsize=(10,6))
sns.barplot(
    data=importance,
    x="Importance",
    y="Feature"
)

plt.title("Feature Importance")
plt.show()
