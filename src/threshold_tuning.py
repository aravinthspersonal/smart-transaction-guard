
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    average_precision_score
)

# Load training data
X_train = pd.read_csv("data/X_train.csv")
y_train = pd.read_csv("data/y_train.csv").squeeze()

# Load test data (we will NOT use it for tuning)
X_test = pd.read_csv("data/X_test.csv")

# Split training data into training and validation
X_subtrain, X_val, y_subtrain, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.2,
    random_state=42,
    stratify=y_train
)

# Train Random Forest on subtraining data
model = joblib.load("models/random_forest.pkl")

# Note: This saved model was trained on the full training set.
# We must train a fresh model on subtraining data instead.
from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(
    n_estimators=100,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

model.fit(X_subtrain, y_subtrain)

# Predict fraud probabilities on validation data
y_probability = model.predict_proba(X_val)[:, 1]

# Evaluate different thresholds
thresholds = [0.5, 0.4, 0.3, 0.2, 0.1]

print("\nTHRESHOLD TUNING RESULTS")

for threshold in thresholds:
    y_pred = (y_probability >= threshold).astype(int)

    precision = precision_score(y_val, y_pred, zero_division=0)
    recall = recall_score(y_val, y_pred, zero_division=0)
    f1 = f1_score(y_val, y_pred, zero_division=0)

    print("\nThreshold:", threshold)
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))
    print("Confusion Matrix:")
    print(confusion_matrix(y_val, y_pred))

print(
    "\nValidation PR-AUC:",
    round(average_precision_score(y_val, y_probability), 4)
)
joblib.dump(model, "models/final_model.pkl")
print("Final candidate model saved!")