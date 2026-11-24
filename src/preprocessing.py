
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# 1. Load dataset
df = pd.read_csv("data/creditcard.csv")

print("Original dataset:", df.shape)

# 2. Remove duplicate records
df = df.drop_duplicates()

print("After removing duplicates:", df.shape)
print("Remaining duplicates:", df.duplicated().sum())

# 3. Check missing values
print("Missing values:", df.isnull().sum().sum())

# 4. Separate input features and target
X = df.drop("Class", axis=1)
y = df["Class"]

print("Input features shape:", X.shape)
print("Target shape:", y.shape)

# 5. Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)

print("Training class distribution:")
print(y_train.value_counts())

print("Testing class distribution:")
print(y_test.value_counts())

# 6. Scale Time and Amount
scaler = StandardScaler()

columns_to_scale = ["Time", "Amount"]

X_train = X_train.copy()
X_test = X_test.copy()

X_train[columns_to_scale] = scaler.fit_transform(
    X_train[columns_to_scale]
)

X_test[columns_to_scale] = scaler.transform(
    X_test[columns_to_scale]
)

print("Scaling completed")

# 7. Save scaler
joblib.dump(scaler, "models/scaler.pkl")

# 8. Save processed datasets
X_train.to_csv("data/X_train.csv", index=False)
X_test.to_csv("data/X_test.csv", index=False)

y_train.to_csv("data/y_train.csv", index=False)
y_test.to_csv("data/y_test.csv", index=False)

print("\nPreprocessing completed successfully!")
