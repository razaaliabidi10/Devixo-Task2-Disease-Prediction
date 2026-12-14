# Task 2: Cardiovascular Disease Prediction

Devixo Solutions AI/ML Internship Program. Author: Raza Ali Abidi

## Objective
Build, tune and compare machine learning models that predict cardiovascular disease.

## Dataset
[Cardiovascular Disease dataset](https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset) (Kaggle), 70,000 records, 11 features and 1 target.

## Workflow
1. Checked missing values (none) and removed 24 duplicate records.
2. Removed 1,402 rows with impossible blood pressure, height or weight.
3. Converted age to years and added BMI.
4. Encoded categorical features, scaled numerical features, split 80/20 (stratified).
5. Tuned five models with GridSearchCV (5-fold, ROC-AUC).

## Results
| Model | Training time (s) | CV ROC-AUC | Accuracy | Precision | Recall | F1 | Test ROC-AUC |
|---|---|---|---|---|---|---|---|
| XGBoost | 0.876 | 0.801 | 0.733 | 0.75 | 0.691 | 0.72 | 0.803 |
| Random Forest | 7.214 | 0.8 | 0.735 | 0.758 | 0.683 | 0.719 | 0.803 |
| KNN | 0.041 | 0.794 | 0.731 | 0.757 | 0.671 | 0.711 | 0.796 |
| Decision Tree | 0.251 | 0.793 | 0.728 | 0.739 | 0.696 | 0.717 | 0.796 |
| Logistic Regression | 0.205 | 0.792 | 0.727 | 0.754 | 0.665 | 0.707 | 0.792 |

## Recommendation
**XGBoost** has the highest cross-validated ROC-AUC (0.801), but the five models are very close.
Its test recall is 0.691, so many patients with disease are still missed. This is a learning project, not a medical tool.

![Metrics](images/metric_comparison.png)
![Confusion matrices](images/confusion_matrices.png)
![Exploratory plots](images/eda_plots.png)
![Correlation heatmap](images/correlation_heatmap.png)

## How to run
Open `Task2_Cardio_Model_Comparison.ipynb` in Google Colab and select Run all.
