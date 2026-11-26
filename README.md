# Smart Transaction Guard
### An Explainable Machine Learning-Based Credit Card Fraud Detection and Risk Analysis System

![Python](https://img.shields.io/badge/Python-3.9-blue)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Scikit--learn-orange)
![API](https://img.shields.io/badge/API-FastAPI-009688)
![Status](https://img.shields.io/badge/Project-Completed-success)

## 1. Project Overview

Smart Transaction Guard is a machine learning-based credit card fraud detection system designed to identify potentially fraudulent transactions and classify their risk levels.

The project uses historical credit card transaction data to train and evaluate machine learning models. It compares Logistic Regression and Random Forest algorithms, applies threshold tuning to improve fraud detection performance, and deploys the selected model through a FastAPI REST API.

The system accepts transaction features, calculates the probability of fraud, and returns a prediction along with a risk classification.

**Main capabilities:**
- Credit card transaction data analysis.
- Data cleaning and preprocessing.
- Machine learning model development.
- Model comparison and performance evaluation.
- Classification threshold optimization.
- Fraud probability prediction.
- Risk classification using a trained model.
- REST API deployment using FastAPI.

## 2. Problem Statement

Credit card fraud is a major challenge in digital financial transactions. Fraudulent transactions are relatively rare compared with legitimate transactions, making fraud detection a highly imbalanced classification problem.

Traditional accuracy-based evaluation can be misleading because a model may achieve high accuracy while failing to detect fraudulent transactions.

The objective of this project is to develop a machine learning system that can identify suspicious transactions while balancing fraud detection performance and false alarms.

## 3. Project Objectives

1. Analyze historical credit card transaction data.
2. Understand the imbalance between legitimate and fraudulent transactions.
3. Clean and preprocess the dataset.
4. Develop Logistic Regression and Random Forest classification models.
5. Compare models using precision, recall, F1-score, and PR-AUC.
6. Tune the classification threshold to balance precision and recall.
7. Evaluate the final model on an independent test dataset.
8. Identify important features influencing model predictions.
9. Deploy the trained model through a FastAPI application.

## 4. Dataset Description

**Dataset:** European Credit Card Fraud Detection Dataset  
**Source:** Kaggle

Dataset link: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

The original dataset contains:

| Attribute | Value |
|---|---:|
| Total transactions | 284,807 |
| Total features | 30 |
| Target column | Class |
| Legitimate transactions | 284,315 |
| Fraudulent transactions | 492 |

### Dataset Features

The dataset contains:

- `Time`: Seconds elapsed between the first transaction and the transaction.
- `V1` to `V28`: Anonymized numerical features obtained through PCA transformation.
- `Amount`: Transaction amount.
- `Class`: Target variable.

**Target variable:**

| Class | Meaning |
|---|---|
| 0 | Legitimate transaction |
| 1 | Fraudulent transaction |

The V1–V28 features are anonymized PCA components. Their original real-world meanings are not available in the dataset.

### Class Distribution

The dataset is highly imbalanced:

- Legitimate transactions: 284,315
- Fraudulent transactions: 492
- Fraud percentage: Approximately 0.173%

This imbalance makes recall, precision, F1-score, and Precision-Recall AUC particularly important evaluation metrics.

## 5. Technologies and Tools Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Seaborn | Exploratory data visualization |
| Scikit-learn | Machine learning and preprocessing |
| Joblib | Saving and loading trained models |
| FastAPI | REST API development |
| Uvicorn | Running the API server |
| VS Code | Development environment |
| Git and GitHub | Version control and project hosting |
| Jupyter / Python scripts | Data analysis and experimentation |

## 6. Project Workflow

The project follows this workflow:

1. Dataset collection.
2. Exploratory Data Analysis.
3. Data cleaning.
4. Train-test splitting.
5. Feature scaling.
6. Model training.
7. Model comparison.
8. Threshold tuning.
9. Final model evaluation.
10. Feature importance analysis.
11. Model serialization.
12. FastAPI deployment.
13. API testing using Swagger UI.

## 7. Exploratory Data Analysis (EDA)

Exploratory Data Analysis was performed to understand the dataset, identify data quality issues, and examine transaction patterns.

### 7.1 Dataset Inspection

The original dataset was inspected using:

- `head()`
- `info()`
- `describe()`
- `shape`
- `isnull().sum()`

**Observations:**
- Original dataset shape: 284,807 rows and 31 columns.
- No missing values were identified.
- The dataset contains 30 input features and one target variable.

### 7.2 Class Distribution Analysis

The target variable was analyzed to understand the imbalance between legitimate and fraudulent transactions.

**Observation:** Fraudulent transactions represent approximately 0.173% of the original dataset.

### 7.3 Transaction Amount Analysis

Transaction amounts were analyzed separately for legitimate and fraudulent transactions.

| Statistic | Legitimate | Fraud |
|---|---:|---:|
| Mean amount | 88.29 | 122.21 |
| Median amount | 22.00 | 9.25 |
| Maximum amount | 25,691.16 | 2,125.87 |

**Observation:** Fraudulent transactions have a higher average amount but a lower median amount than legitimate transactions. Transaction amount alone cannot reliably identify fraud.

### 7.4 Duplicate Analysis

The original dataset contained 1,081 duplicate rows.

These duplicates were removed during preprocessing.

### 7.5 Outlier Analysis

The Interquartile Range (IQR) method was used to examine outliers in the transaction amount feature.

A total of 31,904 potential outliers were identified.

These observations were not automatically removed because unusual transaction amounts may contain useful information for fraud detection.

### 7.6 Correlation Analysis

A correlation heatmap was used to examine relationships between numerical features.

This helped visualize correlations among the anonymized PCA components and other numerical variables.

## 8. Data Preprocessing

Preprocessing was performed before model training.

### 8.1 Duplicate Removal

Duplicate records were removed to avoid repeated observations affecting model training and evaluation.

After removing duplicates:

- Dataset shape: 283,726 rows and 31 columns.

### 8.2 Feature and Target Separation

The dataset was separated into:

- `X`: Input features.
- `y`: Target variable (`Class`).

The target column was excluded from the input features.

### 8.3 Train-Test Split

The dataset was divided into training and testing sets using:

- Test size: 20%
- Random state: 42
- Stratification: Enabled

Stratification preserves the fraud-to-legitimate transaction ratio across the training and testing sets.

| Dataset | Rows | Features |
|---|---:|---:|
| Training | 226,980 | 30 |
| Testing | 56,746 | 30 |

### 8.4 Feature Scaling

StandardScaler was applied only to:

- `Time`
- `Amount`

The scaler was fitted using the training data and then applied to the test data.

This prevents data leakage from the test set into preprocessing.

The fitted scaler was saved using Joblib for reuse during API predictions.

## 9. Machine Learning Model Development

Two classification algorithms were implemented and evaluated.

### 9.1 Logistic Regression

Logistic Regression was implemented as the baseline classification model.

Configuration:

- Class weighting: `balanced`
- Maximum iterations: 1000
- Random state: 42

Class weighting was used to account for the imbalanced target classes.

**Test results:**

| Metric | Result |
|---|---:|
| Accuracy | 97.524% |
| Precision | 5.623% |
| Recall | 87.368% |
| F1-score | 10.567% |
| Average Precision | 0.6719 |

**Observation:**

Logistic Regression achieved high recall, identifying many fraudulent transactions. However, it also generated a large number of false positives.

### 9.2 Random Forest Classifier

Random Forest was implemented as the second classification model.

Configuration:

- Number of estimators: 100
- Class weighting: `balanced`
- Random state: 42
- Parallel processing: Enabled

**Test results:**

| Metric | Result |
|---|---:|
| Accuracy | 99.9471% |
| Precision | 97.101% |
| Recall | 70.526% |
| F1-score | 81.707% |
| Average Precision | 0.7960 |

**Observation:**

Random Forest achieved significantly higher precision and F1-score than Logistic Regression, while maintaining a lower false-positive count.

It was selected for further threshold tuning.

## 10. Model Comparison

Both models were compared using the following metrics:

- Accuracy
- Precision
- Recall
- F1-score
- Average Precision (PR-AUC)

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Accuracy | 97.524% | 99.9471% |
| Precision | 5.623% | 97.101% |
| Recall | 87.368% | 70.526% |
| F1-score | 10.567% | 81.707% |
| Average Precision | 0.6719 | 0.7960 |

**Conclusion:**

Random Forest demonstrated better overall performance for this project based on precision, F1-score, and Average Precision.

However, Logistic Regression achieved higher recall in the baseline comparison.

Random Forest was selected for further optimization.

## 11. Classification Threshold Tuning

The default classification threshold of 0.5 was not treated as fixed.

Threshold tuning was performed using a separate validation split from the training data.

The purpose was to find a threshold that balances:

- Precision: How many predicted fraud transactions were actually fraudulent.
- Recall: How many actual fraud transactions were detected.
- F1-score: Balance between precision and recall.

### Validation Results

| Threshold | Precision | Recall | F1-score |
|---|---:|---:|---:|
| 0.5 | 96.77% | 78.95% | 86.96% |
| 0.4 | 96.97% | 84.21% | 90.14% |
| 0.3 | 94.20% | 85.53% | 89.66% |
| 0.2 | 94.20% | 85.53% | 89.66% |
| 0.1 | 84.62% | 86.84% | 85.71% |

**Selected threshold: 0.4**

The threshold of 0.4 achieved the highest validation F1-score among the tested thresholds while maintaining high precision.

This threshold was then used for final evaluation on the untouched test dataset.

## 12. Final Model Evaluation

The selected Random Forest model was evaluated on the independent test dataset using a threshold of 0.4.

### Final Test Results

| Metric | Result |
|---|---:|
| Threshold | 0.4 |
| Accuracy | 99.95% |
| Precision | 95.77% |
| Recall | 71.58% |
| F1-score | 81.93% |
| PR-AUC | 0.8029 |

### Confusion Matrix

| | Predicted Legitimate | Predicted Fraud |
|---|---:|---:|
| Actual Legitimate | 56,648 | 3 |
| Actual Fraud | 27 | 68 |

### Interpretation

Out of 95 actual fraudulent transactions:

- 68 were correctly detected.
- 27 were missed by the model.

Out of 56,651 legitimate transactions:

- 56,648 were correctly classified.
- 3 were incorrectly flagged as fraudulent.

**Key observation:**

The final model achieved high precision, meaning that most transactions flagged as fraud were actually fraudulent.

However, the model missed 27 fraudulent transactions. Improving fraud recall while controlling false positives is an important area for future development.

## 13. Feature Importance Analysis

Random Forest feature importance was extracted to identify which input features contributed most to the model's decisions.

The top 15 features were visualized using a horizontal bar chart.

### Feature Importance Graph

![Random Forest Feature Importance](reports/feature_importance.png)

### Top Important Features

Based on the generated feature importance graph, the leading features were:

1. V14
2. V10
3. V12
4. V4
5. V17

**Observation:**

V14 had the highest feature importance score, followed by V10 and V12.

These results indicate which features contributed most to the Random Forest's learned splits.

Feature importance scores do not establish causation, and the anonymized PCA features cannot be directly interpreted as specific transaction characteristics.

## 14. Model Serialization

The trained models and preprocessing scaler were saved using Joblib.

Saved model files include:

- `models/logistic_regression.pkl`
- `models/random_forest.pkl`
- `models/scaler.pkl`
- `models/final_model.pkl`

The final trained model and scaler are loaded by the prediction pipeline so that new transaction inputs receive the same preprocessing used during model development.

## 15. FastAPI Deployment

FastAPI was used to deploy the trained machine learning model as a REST API.

The API accepts transaction features, applies preprocessing, performs model prediction, and returns the result in JSON format.

### API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Home endpoint and API status |
| GET | `/health` | Health check |
| POST | `/predict` | Predict transaction fraud risk |

### Prediction Process

1. The user submits transaction features.
2. The API validates the required feature names.
3. The prediction module loads the saved model and scaler.
4. `Time` and `Amount` are scaled.
5. The Random Forest model calculates the fraud probability.
6. The probability is compared against the selected threshold of 0.4.
7. The API returns the prediction and risk level.

### Risk Classification

| Condition | Prediction | Risk Level |
|---|---|---|
| Fraud probability >= 0.4 | Fraud | HIGH |
| Fraud probability < 0.4 | Legitimate | LOW |

These are the current two risk categories implemented in the API.

## 16. API Testing Using Swagger UI

The API was tested using the interactive Swagger UI provided by FastAPI.

Swagger documentation:

`http://127.0.0.1:8000/docs`

A successful prediction request returned HTTP status code `200`.

### Sample Prediction Response

```json
{
  "prediction": "Legitimate",
  "fraud_probability": 0,
  "threshold": 0.4,
  "risk_level": "LOW"
}
```

This response is an example from the tested sample transaction. Predictions and probabilities depend on the submitted input features.

### API Validation

The API also checks for missing or unexpected feature names and returns HTTP 400 when the submitted feature set does not match the required input schema.

## 17. Project Directory Structure

```text
Smart-Transaction-Guard/
│
├── data/
│   ├── creditcard.csv
│   ├── X_train.csv
│   ├── X_test.csv
│   ├── y_train.csv
│   └── y_test.csv
│
├── models/
│   ├── logistic_regression.pkl
│   ├── random_forest.pkl
│   ├── scaler.pkl
│   └── final_model.pkl
│
├── notebooks/
│   └── eda.py
│
├── reports/
│   ├── feature_importance.png
│   └── feature_importance.csv
│
├── src/
│   ├── preprocessing.py
│   ├── train.py
│   ├── random_forest.py
│   ├── model_comparison.py
│   ├── threshold_tuning.py
│   ├── final_evaluation.py
│   ├── feature_importance.py
│   ├── predict.py
│   └── main.py
│
├── README.md
├── requirements.txt
└── .gitignore
```

## 18. Installation and Execution

### Prerequisites

- Python 3.9 or compatible Python version.
- Git.
- VS Code or another Python IDE.

### Step 1: Clone the Repository

```bash
git clone https://github.com/aravinthspersonal/smart-transaction-guard.git
```

```bash
cd smart-transaction-guard
```

### Step 2: Create a Virtual Environment

Windows PowerShell:

```powershell
python -m venv venv
```

Activate it:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 3: Install Dependencies

```powershell
pip install -r requirements.txt
```

### Step 4: Prepare the Dataset

Download the European Credit Card Fraud Detection dataset from Kaggle.

Place `creditcard.csv` inside the `data/` directory.

Run preprocessing if you want to regenerate the training and testing datasets:

```powershell
python src/preprocessing.py
```

### Step 5: Start the FastAPI Server

From the project root directory:

```powershell
python -m uvicorn main:app --app-dir src
```

### Step 6: Open Swagger UI

Visit:

`http://127.0.0.1:8000/docs`

Use the `/predict` endpoint to submit a transaction and receive the prediction.

**Note:** The prediction API requires the saved model files and scaler in the `models/` directory. The dataset and generated training files are not required for inference once these model artifacts are available.

## 19. Limitations

- The dataset contains anonymized PCA-transformed features, limiting direct interpretation of the original transaction attributes.
- The dataset is highly imbalanced.
- The final model missed 27 fraudulent transactions in the test set.
- The current system uses a fixed classification threshold of 0.4.
- Risk classification currently has only HIGH and LOW categories.
- The system uses historical dataset features rather than live banking transaction data.
- The current API is a demonstration and is not integrated with any real bank or payment gateway.
- Random Forest feature importance is not a full explainability method and does not establish causal relationships.

## 20. Future Enhancements

Possible improvements include:

1. Integrating SHAP for more detailed model explainability.
2. Developing a web dashboard using HTML, CSS, and JavaScript.
3. Adding transaction history and risk monitoring.
4. Exploring advanced class-imbalance handling techniques.
5. Improving fraud recall while controlling false positives.
6. Introducing additional risk categories.
7. Deploying the API to a cloud platform.
8. Exploring real-time transaction monitoring with a secure payment-system integration.

## 21. Conclusion

Smart Transaction Guard demonstrates an end-to-end machine learning workflow for credit card fraud detection.

The project covers exploratory data analysis, data preprocessing, model development, model comparison, threshold tuning, independent test evaluation, feature importance analysis, and API deployment.

Among the evaluated models, Random Forest demonstrated stronger overall precision, F1-score, and Average Precision than Logistic Regression.

The final model achieved:

- 99.95% accuracy.
- 95.77% precision.
- 71.58% recall.
- 81.93% F1-score.
- 0.8029 PR-AUC.

The project provided practical experience in machine learning, imbalanced classification, model evaluation, data preprocessing, and deploying machine learning models through REST APIs.

---

## 22. Author

**Aravinth S**

B.Tech – Electronics and Communication Engineering

GitHub: https://github.com/aravinthspersonal

**Project:** Smart Transaction Guard

**Domain:** Machine Learning | Artificial Intelligence | Fraud Detection | FastAPI

---

*This project was developed for educational and portfolio purposes. It is not intended to make real financial decisions or replace production-grade fraud detection systems.*