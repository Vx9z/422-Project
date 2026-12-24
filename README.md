# CSE-422 — Student Mental Health Prediction

Artificial Intelligence (CSE 422) lab project. Predicts students' mental-health
severity levels (Anxiety / Stress / Depression) from a survey dataset using
supervised and unsupervised machine learning.

## Dataset (`13.csv`)

- **1,977** survey responses × **37** columns
- **5 demographic features:** Age, Gender, Academic Year, Current CGPA, Waiver/Scholarship
- **3 clinical scales** (Likert 0–3), each pre-scored:

| Scale | Instrument | Items | Label column | Classes |
|-------|-----------|-------|--------------|---------|
| Anxiety | GAD-7 | 7 | `Anxiety Label` | Minimal / Mild / Moderate / Severe |
| Stress | PSS-10 | 10 | `Stress Label` | Low / Moderate / High |
| Depression | PHQ-9 | 10 | `Depression Label` | No / Minimal / Mild / Moderate / Moderately Severe / Severe |

## Models

- Neural Network (MLPClassifier)
- Decision Tree
- Categorical Naive Bayes
- Logistic Regression (multinomial)
- k-means clustering (unsupervised)

## Evaluation

Confusion matrix, Accuracy, Precision, Recall, F1, ROC curve + AUC.
