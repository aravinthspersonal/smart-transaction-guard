
import os
import pandas as pd
import joblib
import matplotlib.pyplot as plt

print("Starting feature importance analysis...")

# Load trained model
model = joblib.load("models/final_model.pkl")
print("Model loaded successfully!")

# Load test dataset
X_test = pd.read_csv("data/X_test.csv")
print("Test dataset loaded:", X_test.shape)

# Calculate feature importance
importance = pd.DataFrame({
    "Feature": X_test.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

# Create reports folder
os.makedirs("reports", exist_ok=True)

# Save CSV
importance.to_csv(
    "reports/feature_importance.csv",
    index=False
)

# Plot top 15 features
top_features = importance.head(15)

plt.figure(figsize=(10, 7))
plt.barh(
    top_features["Feature"][::-1],
    top_features["Importance"][::-1]
)

plt.title("Random Forest Feature Importance")
plt.xlabel("Importance")
plt.ylabel("Features")
plt.tight_layout()

plt.savefig("reports/feature_importance.png", dpi=300)

print("\nTop 15 Features:")
print(top_features.to_string(index=False))

print("\nSUCCESS! Reports saved.")

plt.show()
