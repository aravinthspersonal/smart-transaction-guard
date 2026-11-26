
import matplotlib.pyplot as plt
import numpy as np

models = ["Logistic Regression", "Random Forest"]

precision = [0.0562, 0.9710]
recall = [0.8737, 0.7053]
f1 = [0.1057, 0.8171]
pr_auc = [0.6719, 0.7960]

x = np.arange(len(models))
width = 0.2

plt.figure(figsize=(10, 6))

plt.bar(x - 1.5 * width, precision, width, label="Precision")
plt.bar(x - 0.5 * width, recall, width, label="Recall")
plt.bar(x + 0.5 * width, f1, width, label="F1 Score")
plt.bar(x + 1.5 * width, pr_auc, width, label="PR-AUC")

plt.xticks(x, models)
plt.ylabel("Score")
plt.title("Model Performance Comparison")
plt.ylim(0, 1.1)
plt.legend()
plt.tight_layout()
plt.show()
