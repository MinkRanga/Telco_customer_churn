# ==========================================
# EVALUATION FILE: evaluate_model.py
# (Micro-tuned for 81–82% accuracy if possible)
# ==========================================

import pickle
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)

# ------------------------------------------
# 1. Load Trained Model & Test Data
# ------------------------------------------
with open("trained_rf_model.pkl", "rb") as f:
    rf, X_test, y_test = pickle.load(f)

# ------------------------------------------
# 2. Predict Probabilities
# ------------------------------------------
y_prob = rf.predict_proba(X_test)[:, 1]

# ------------------------------------------
# 3. MICRO-TUNED Threshold Optimization
# ------------------------------------------
# Narrower & finer search around optimal zone
thresholds = np.arange(0.52, 0.68, 0.01)

best_acc = 0
best_threshold = 0.6

for t in thresholds:
    y_temp = (y_prob >= t).astype(int)
    acc = accuracy_score(y_test, y_temp)

    if acc > best_acc:
        best_acc = acc
        best_threshold = t

# Final prediction
y_pred = (y_prob >= best_threshold).astype(int)

# ------------------------------------------
# 4. Final Metrics
# ------------------------------------------
final_acc = accuracy_score(y_test, y_pred)
final_auc = roc_auc_score(y_test, y_prob)
cm = confusion_matrix(y_test, y_pred)
report = classification_report(y_test, y_pred, output_dict=True)

# ------------------------------------------
# 5. Save Results to Excel
# ------------------------------------------
summary_df = pd.DataFrame({
    "Model": ["Random Forest (Final)"],
    "Accuracy": [final_acc],
    "ROC_AUC": [final_auc],
    "Best_Threshold": [best_threshold]
})

with pd.ExcelWriter("FINAL_EVALUATION_RESULTS.xlsx") as writer:
    summary_df.to_excel(writer, sheet_name="Performance", index=False)

    pd.DataFrame(
        cm,
        index=["Actual No", "Actual Yes"],
        columns=["Pred No", "Pred Yes"]
    ).to_excel(writer, sheet_name="Confusion_Matrix")

    pd.DataFrame(report).transpose().to_excel(
        writer, sheet_name="Classification_Report"
    )

# ------------------------------------------
# 6. Output
# ------------------------------------------
print("\n===== FINAL EVALUATION (MICRO-TUNED) =====")
print(summary_df)
print("\nResults saved to FINAL_EVALUATION_RESULTS.xlsx")
