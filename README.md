# Telco Customer Churn Prediction

## Overview
Customer churn is a major challenge for telecom companies, as acquiring new customers is more expensive than retaining existing ones.  
This project builds a machine learning–based churn prediction system that identifies customers likely to leave the service, enabling proactive retention strategies.

The project follows a **clean, reproducible ML workflow** with **separate training and evaluation scripts**.

---

## Objective
To predict whether a telecom customer will **churn (Yes/No)** based on:
- Customer demographics
- Subscribed services
- Billing and contract information

---

## Project Structure
icssr/
│
├── archive/
│ └── WA_Fn-UseC_-Telco-Customer-Churn.csv
│
├── train_model.py # Model training script
├── evaluate_model.py # Model evaluation script
├── trained_rf_model.pkl # Saved trained model
├── FINAL_EVALUATION_RESULTS.xlsx
└── README.md


---

## Dataset
- **Name:** Telco Customer Churn Dataset  
- **Source:** Kaggle  
- **Total Records:** 7,043  
- **Target Variable:** `Churn` (Yes / No)  
- **Class Distribution:** Imbalanced (Non-churn majority)

---

## Methodology

### Data Preprocessing
- Dropped non-informative column: `customerID`
- Converted `TotalCharges` to numeric format
- Handled missing values using **median imputation**
- Applied **one-hot encoding** to categorical features

---

### Train / Test Split
- **Strategy:** Stratified Train–Test Split  
- **Training Set:** 80%  
- **Test Set:** 20%  

```python
train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

Model Training

Model: Random Forest Classifier

Reason for selection:

Handles non-linear feature interactions

Robust on tabular business data

Performs well with imbalanced datasets

Model training is performed in: train_model.py
The trained model is saved as: trained_rf_model.pkl
