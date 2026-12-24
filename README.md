# ML-4: Model Evaluation Toolkit

## Project Overview

This project demonstrates a comprehensive model evaluation toolkit using Python and Scikit-learn. It focuses on evaluating classification models using cross-validation and important performance metrics.

The project uses an imbalanced binary classification dataset to demonstrate why accuracy alone is not sufficient for evaluating machine learning models.

Two classification algorithms, Logistic Regression and Random Forest, are compared using multiple evaluation techniques.

## Objectives

- Implement Stratified 5-Fold Cross-Validation.
- Evaluate models using accuracy, precision, recall, and F1-score.
- Generate and visualize confusion matrices.
- Plot ROC curves and calculate ROC-AUC scores.
- Generate Precision-Recall curves.
- Understand the challenges of imbalanced classification.
- Compare two models and select the better-performing model.

## Dataset Information

A synthetic imbalanced classification dataset was generated using Scikit-learn's `make_classification()` function.

| Description | Value |
|---|---:|
| Total samples | 5,000 |
| Total features | 20 |
| Class 0 samples | 4,482 |
| Class 1 samples | 518 |
| Training samples | 4,000 |
| Testing samples | 1,000 |
| Train-test split | 80:20 |

The dataset contains approximately 89.64% majority-class samples and 10.36% minority-class samples.

## Models Implemented

### 1. Logistic Regression

A linear classification algorithm used as the first model. StandardScaler and balanced class weights were applied.

### 2. Random Forest Classifier

An ensemble learning algorithm that combines multiple decision trees to improve classification performance. Balanced class weights were also used.

## Methodology

1. Generate an imbalanced binary classification dataset.
2. Divide the dataset into training and testing sets using stratified sampling.
3. Define Logistic Regression and Random Forest models.
4. Perform Stratified 5-Fold Cross-Validation.
5. Calculate mean and standard deviation of accuracy and F1-score.
6. Train both models on the training dataset.
7. Evaluate predictions on the held-out test dataset.
8. Generate confusion matrices.
9. Plot ROC and Precision-Recall curves.
10. Compare model performance and identify the better model.

## Evaluation Metrics

| Metric | Description |
|---|---|
| Accuracy | Measures overall correct predictions. |
| Precision | Measures how many predicted positive cases were actually positive. |
| Recall | Measures how many actual positive cases were detected. |
| F1-score | Harmonic mean of precision and recall. |
| Confusion Matrix | Shows true positives, true negatives, false positives, and false negatives. |
| ROC-AUC | Measures the model's ability to distinguish between classes. |
| Average Precision | Summarizes the precision-recall curve. |

## Cross-Validation Results

Stratified 5-Fold Cross-Validation was used to evaluate model consistency.

| Model | Accuracy Mean | Accuracy Std | F1 Mean | F1 Std |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.8020 | 0.0076 | 0.4342 | 0.0048 |
| Random Forest | 0.9623 | 0.0027 | 0.7933 | 0.0209 |

## Test Set Results

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Accuracy | 0.7890 | 0.9590 |
| Precision | 0.2743 | 0.8706 |
| Recall | 0.6250 | 0.7115 |
| F1-score | 0.3812 | 0.7831 |
| ROC-AUC | 0.7895 | 0.9666 |
| Average Precision | 0.5861 | 0.8643 |

## Visualizations

The project generates the following graphs:

### 1. Confusion Matrix - Logistic Regression
![Logistic Regression Confusion Matrix](graphs/confusion_matrix_logistic_regression.png)

### 2. Confusion Matrix - Random Forest
![Random Forest Confusion Matrix](graphs/confusion_matrix_random_forest.png)

### 3. ROC Curve Comparison
![ROC Curve](graphs/roc_curve.png)

### 4. Precision-Recall Curve Comparison
![Precision Recall Curve](graphs/precision_recall_curve.png)

## Why Accuracy Alone Is Misleading

The dataset is imbalanced, with approximately 90% of samples belonging to Class 0.

A classifier predicting every sample as Class 0 would achieve approximately 89.64% accuracy while failing to detect any minority-class samples.

Therefore, accuracy alone cannot provide a complete picture of model performance.

Precision, recall, F1-score, confusion matrices, and Precision-Recall curves are important for understanding minority-class detection.

Precision-Recall analysis is particularly useful when the positive class is rare.

## Model Comparison and Deployment Decision

Random Forest outperformed Logistic Regression across most evaluation metrics.

It achieved 95.90% test accuracy, 87.06% precision, 71.15% recall, and a 78.31% F1-score. Its ROC-AUC was 0.9666, compared with 0.7895 for Logistic Regression.

Random Forest also achieved a higher average precision score of 0.8643.

Based on these results, Random Forest is the preferred model for this experiment because it provides a stronger balance between precision and recall and better overall classification performance.

However, if missing minority-class cases is particularly costly, further recall optimization and classification threshold tuning would be necessary before deployment.

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn

## Project Structure

```text
ML-4-Model-Evaluation/
│
├── main.py
├── requirements.txt
├── README.md
│
├── graphs/
│   ├── confusion_matrix_logistic_regression.png
│   ├── confusion_matrix_random_forest.png
│   ├── roc_curve.png
│   └── precision_recall_curve.png
│
└── results/
    ├── cross_validation_results.csv
    └── model_comparison.csv
```

## How to Run the Project

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the project folder

```bash
cd ML-4-Model-Evaluation
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the program

```bash
python main.py
```

The program generates evaluation graphs and saves the comparison results in the `graphs` and `results` folders.

## Conclusion

This project provided practical experience in evaluating machine learning classification models beyond simple accuracy.

By implementing cross-validation, confusion matrices, ROC-AUC, and Precision-Recall curves, I learned how to assess model reliability and handle imbalanced datasets.

The comparison showed that Random Forest performed better than Logistic Regression on this dataset.

**This project strengthened my understanding of model evaluation, classification metrics, and selecting suitable machine learning models based on actual performance.**