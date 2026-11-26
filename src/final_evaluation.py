
import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)

# Load test data
X_test = pd.read_csv("data/X_test.csv")
y_test = pd.read_csv("data/y_test.csv").squeeze("columns")

# Load final trained model
model = joblib.load("models/final_model.pkl")

# Predict fraud probabilities
probabilities = model.predict_proba(X_test)[:, 1]

# Apply selected threshold
threshold = 0.4
y_pred = (probabilities >= threshold).astype(int)

# Evaluation
print("\n===== FINAL MODEL EVALUATION =====")
print("Threshold:", threshold)
print("Accuracy:", round(accuracy_score(y_test, y_pred), 4))
print("Precision:", round(precision_score(y_test, y_pred), 4))
print("Recall:", round(recall_score(y_test, y_pred), 4))
print("F1 Score:", round(f1_score(y_test, y_pred), 4))
print("PR-AUC:", round(average_precision_score(y_test, probabilities), 4))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))
