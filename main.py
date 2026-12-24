# ============================================================
# ML-4: MODEL EVALUATION
# Cross Validation, Confusion Matrix, ROC-AUC and PR Curve
# ============================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, ConfusionMatrixDisplay,
    roc_curve, roc_auc_score,
    precision_recall_curve, average_precision_score,
    classification_report
)

# Create output folders
os.makedirs("graphs", exist_ok=True)
os.makedirs("results", exist_ok=True)

print("=" * 65)
print("ML-4: MODEL EVALUATION")
print("=" * 65)

# ------------------------------------------------------------
# 1. GENERATE IMBALANCED DATASET
# ------------------------------------------------------------

print("\n1. DATASET INFORMATION")

X, y = make_classification(
    n_samples=5000,
    n_features=20,
    n_informative=8,
    n_redundant=5,
    n_classes=2,
    weights=[0.90, 0.10],
    random_state=42
)

print("Total samples:", len(X))
print("Total features:", X.shape[1])

print("\nClass distribution:")
print(pd.Series(y).value_counts().sort_index())

# ------------------------------------------------------------
# 2. TRAIN-TEST SPLIT
# ------------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    stratify=y,
    random_state=42
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

# ------------------------------------------------------------
# 3. DEFINE TWO CLASSIFICATION MODELS
# ------------------------------------------------------------

models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=42
        ))
    ]),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
}

# ------------------------------------------------------------
# 4. STRATIFIED 5-FOLD CROSS VALIDATION
# ------------------------------------------------------------

print("\n2. STRATIFIED 5-FOLD CROSS VALIDATION")

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scoring = {
    "accuracy": "accuracy",
    "f1": "f1"
}

cv_results = []

for name, model in models.items():

    scores = cross_validate(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring
    )

    accuracy_mean = scores["test_accuracy"].mean()
    accuracy_std = scores["test_accuracy"].std()

    f1_mean = scores["test_f1"].mean()
    f1_std = scores["test_f1"].std()

    print(f"\n{name}")
    print(f"Accuracy: {accuracy_mean:.4f} ± {accuracy_std:.4f}")
    print(f"F1 Score: {f1_mean:.4f} ± {f1_std:.4f}")

    cv_results.append({
        "Model": name,
        "Accuracy Mean": accuracy_mean,
        "Accuracy Std": accuracy_std,
        "F1 Mean": f1_mean,
        "F1 Std": f1_std
    })

cv_df = pd.DataFrame(cv_results)
cv_df.to_csv("results/cross_validation_results.csv", index=False)

# ------------------------------------------------------------
# 5. TRAIN MODELS AND EVALUATE ON TEST SET
# ------------------------------------------------------------

print("\n3. TEST SET MODEL EVALUATION")

evaluation_results = []
roc_data = {}
pr_data = {}

for name, model in models.items():

    print("\n" + "-" * 50)
    print(name)
    print("-" * 50)

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    auc = roc_auc_score(y_test, y_prob)
    avg_precision = average_precision_score(y_test, y_prob)

    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print(f"ROC-AUC:   {auc:.4f}")
    print(f"Average Precision: {avg_precision:.4f}")

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    evaluation_results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC-AUC": auc,
        "Average Precision": avg_precision
    })

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Class 0", "Class 1"]
    )

    disp.plot(cmap="Blues", values_format="d")
    plt.title(f"Confusion Matrix - {name}")
    plt.tight_layout()

    filename = name.lower().replace(" ", "_")
    plt.savefig(f"graphs/confusion_matrix_{filename}.png")
    plt.close()

    # ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_data[name] = (fpr, tpr, auc)

    # Precision-Recall Curve
    pr_precision, pr_recall, _ = precision_recall_curve(
        y_test, y_prob
    )

    pr_data[name] = (
        pr_recall,
        pr_precision,
        avg_precision
    )

# ------------------------------------------------------------
# 6. PLOT ROC CURVES
# ------------------------------------------------------------

plt.figure(figsize=(8, 6))

for name, (fpr, tpr, auc) in roc_data.items():
    plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})")

plt.plot([0, 1], [0, 1], "k--", label="Random Classifier")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("graphs/roc_curve.png")
plt.close()

# ------------------------------------------------------------
# 7. PLOT PRECISION-RECALL CURVES
# ------------------------------------------------------------

plt.figure(figsize=(8, 6))

for name, (recall, precision, ap) in pr_data.items():
    plt.plot(recall, precision, label=f"{name} (AP = {ap:.3f})")

plt.axhline(
    y=np.mean(y_test),
    linestyle="--",
    color="black",
    label="Positive Class Baseline"
)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve Comparison")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("graphs/precision_recall_curve.png")
plt.close()

# ------------------------------------------------------------
# 8. SAVE MODEL COMPARISON
# ------------------------------------------------------------

evaluation_df = pd.DataFrame(evaluation_results)
evaluation_df.to_csv("results/model_comparison.csv", index=False)

print("\n4. FINAL MODEL COMPARISON")
print(evaluation_df.to_string(index=False))

# ------------------------------------------------------------
# 9. FINAL SUMMARY
# ------------------------------------------------------------

print("\n5. IMPORTANT OBSERVATIONS")
print("The dataset contains imbalanced classes.")
print("Accuracy alone may hide poor minority-class detection.")
print("Precision-Recall curves help evaluate minority-class performance.")
print("Cross-validation measures consistency across multiple folds.")

print("\nAll graphs and CSV results have been saved successfully!")
print("=" * 65)
