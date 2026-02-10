# ==========================================
# TRAINING FILE: train_model.py
# ==========================================

import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier

# ------------------------------------------
# 1. Load Dataset
# ------------------------------------------
df = pd.read_csv("archive/WA_Fn-UseC_-Telco-Customer-Churn.csv")

# ------------------------------------------
# 2. Data Cleaning
# ------------------------------------------
df.drop(columns=["customerID"], inplace=True)

df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())

# ------------------------------------------
# 3. Feature / Target Split
# ------------------------------------------
X = df.drop("Churn", axis=1)
y = df["Churn"].map({"Yes": 1, "No": 0})

X = pd.get_dummies(X, drop_first=True)

# ------------------------------------------
# 4. Train-Test Split
# ------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ------------------------------------------
# 5. Handle Missing Values
# ------------------------------------------
imputer = SimpleImputer(strategy="median")
X_train = imputer.fit_transform(X_train)
X_test = imputer.transform(X_test)

# ------------------------------------------
# 6. Train Optimized Random Forest
# ------------------------------------------
rf = RandomForestClassifier(
    n_estimators=900,
    max_depth=18,
    min_samples_split=4,
    min_samples_leaf=2,
    max_features="sqrt",
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

rf.fit(X_train, y_train)

# ------------------------------------------
# 7. Save Model & Test Data
# ------------------------------------------
with open("trained_rf_model.pkl", "wb") as f:
    pickle.dump((rf, X_test, y_test), f)

print("✅ Model trained and saved as trained_rf_model.pkl")
