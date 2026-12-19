# Week 3 – Supervised Prediction Comparison

## 1. Project Overview

This project compares supervised machine learning algorithms for classification and regression problems.

The Wine dataset is used to classify wine samples into categories. A fictional delivery dataset is used to predict delivery time based on delivery distance.

The results are educational experiments and should not be considered evidence of performance in a real-world delivery system.

## 2. Algorithms Used

### Classification
- Logistic Regression
- K-Nearest Neighbors (KNN)
- Support Vector Machine (SVM)

### Regression
- Dummy Regressor
- Linear Regression
- Polynomial Regression

## 3. Input and Target

### Classification
- Dataset: Built-in Wine dataset from Scikit-learn.
- Features: 13 chemical measurements.
- Target: Wine category (0, 1, or 2).

### Regression
- Dataset: 20 fictional delivery records.
- Feature: Delivery distance.
- Target: Delivery time in minutes.

## 4. Actual Results

### Classification

| Model | Validation Accuracy |
|---|---:|
| Logistic Regression | 1.0000 |
| KNN | 0.9722 |
| SVM | 0.9722 |

Selected model: Logistic Regression.

Held-out test accuracy: 0.9722.

### Regression

| Model | Validation MAE |
|---|---:|
| Dummy Regressor | 12.5000 |
| Linear Regression | 0.4331 |
| Polynomial Regression | 0.3801 |

Selected model: Polynomial Regression.

Held-out test MAE: 0.8035.

## 5. Observations

1. Logistic Regression achieved the highest validation accuracy.
2. Polynomial Regression achieved the lowest validation MAE.
3. Polynomial degree 2 performed slightly better than degree 3.
4. Dummy Regression produced higher prediction errors.
5. Classification produces categories, while regression produces numerical values.

## 6. Testing

Four unit tests were executed successfully.

- Prediction shape validation.
- Valid classification category checking.
- Accuracy range checking.
- Empty input boundary testing.

Test result: 4 tests passed.

## 7. Output Files

The outputs folder contains:

- classification_validation.csv
- classification_test_predictions.csv
- regression_validation.csv
- regression_test_predictions.csv

## 8. Dependencies

- Python
- NumPy
- Pandas
- Scikit-learn

Install dependencies:

```bash
py -m pip install numpy pandas scikit-learn
```

## 9. Execution

Run the main program from the week-03 folder:

```bash
py src/supervised_comparison.py
```

Run unit tests:

```bash
py -m unittest discover -s tests -v
```

## 10. Limitations

The regression dataset contains only 20 fictional records. The results may change with different data splits and samples.

The Wine dataset is a small educational dataset and does not represent all real-world classification problems.

The models should not be assumed to perform similarly in real deployment environments.

## 11. Data Provenance

The Wine dataset is loaded from Scikit-learn.

The delivery-time dataset is manually created using fictional numerical values for educational purposes.