import numpy as np
import pandas as pd

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures

from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.dummy import DummyRegressor

from sklearn.metrics import accuracy_score, mean_absolute_error, mean_squared_error, r2_score


# --------------------------------------------------
# 1. CLASSIFICATION DATASET
# --------------------------------------------------

wine = load_wine()

X = wine.data
y = wine.target

# Split the data into training, validation and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train, test_size=0.25, random_state=42, stratify=y_train
)

print("\nCLASSIFICATION")
print("----------------")

print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Testing samples:", len(X_test))


# --------------------------------------------------
# 2. COMPARE CLASSIFICATION MODELS
# --------------------------------------------------

classifiers = {
    "Logistic Regression": make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000)
    ),

    "KNN": make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=5)
    ),

    "SVM": make_pipeline(
        StandardScaler(),
        SVC()
    )
}

classification_results = []

best_model = None
best_accuracy = -1
best_model_name = ""

for name, model in classifiers.items():

    model.fit(X_train, y_train)

    predictions = model.predict(X_val)

    accuracy = accuracy_score(y_val, predictions)

    classification_results.append({
        "Model": name,
        "Validation Accuracy": accuracy
    })

    print(name, "Validation Accuracy:", accuracy)

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model = model
        best_model_name = name


# Save classification validation results
pd.DataFrame(classification_results).to_csv(
    "outputs/classification_validation.csv", index=False
)


# --------------------------------------------------
# 3. FINAL CLASSIFICATION TEST
# --------------------------------------------------

X_development = np.concatenate((X_train, X_val))
y_development = np.concatenate((y_train, y_val))

best_model.fit(X_development, y_development)

test_predictions = best_model.predict(X_test)

test_accuracy = accuracy_score(y_test, test_predictions)

print("\nSelected Classification Model:", best_model_name)
print("Held-out Test Accuracy:", test_accuracy)
print("Prediction Shape:", test_predictions.shape)

classification_test = pd.DataFrame({
    "Actual Class": y_test,
    "Predicted Class": test_predictions
})

classification_test.to_csv(
    "outputs/classification_test_predictions.csv", index=False
)


# --------------------------------------------------
# 4. SYNTHETIC REGRESSION DATASET
# --------------------------------------------------

# Fictional delivery data
distance = np.array([
    2, 4, 5, 7, 8, 10, 12, 14, 15, 17,
    19, 20, 22, 24, 25, 27, 29, 30, 32, 35
])

delivery_time = np.array([
    12, 16, 18, 21, 23, 27, 30, 34, 35, 39,
    42, 43, 47, 50, 52, 55, 60, 62, 65, 70
])

X_reg = distance.reshape(-1, 1)
y_reg = delivery_time

# Split into training, validation and testing data
X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
    X_reg, y_reg, test_size=0.20, random_state=42
)

X_train_reg, X_val_reg, y_train_reg, y_val_reg = train_test_split(
    X_train_reg, y_train_reg, test_size=0.25, random_state=42
)

print("\nREGRESSION")
print("----------")

print("Training samples:", len(X_train_reg))
print("Validation samples:", len(X_val_reg))
print("Testing samples:", len(X_test_reg))


# --------------------------------------------------
# 5. COMPARE REGRESSION MODELS
# --------------------------------------------------

regression_models = {
    "Dummy Regressor": DummyRegressor(strategy="mean"),

    "Linear Regression": LinearRegression(),

    "Polynomial Regression": make_pipeline(
        PolynomialFeatures(degree=2, include_bias=False),
        LinearRegression()
    )
}

regression_results = []

best_regression_model = None
best_regression_error = float("inf")
best_regression_name = ""

for name, model in regression_models.items():

    model.fit(X_train_reg, y_train_reg)

    predictions = model.predict(X_val_reg)

    mae = mean_absolute_error(y_val_reg, predictions)
    rmse = np.sqrt(mean_squared_error(y_val_reg, predictions))
    r2 = r2_score(y_val_reg, predictions)

    regression_results.append({
        "Model": name,
        "Validation MAE": mae,
        "Validation RMSE": rmse,
        "Validation R2": r2
    })

    print("\n", name)
    print("MAE:", mae)
    print("RMSE:", rmse)
    print("R2 Score:", r2)

    if mae < best_regression_error:
        best_regression_error = mae
        best_regression_model = model
        best_regression_name = name


# Save regression validation results
pd.DataFrame(regression_results).to_csv(
    "outputs/regression_validation.csv", index=False
)


# --------------------------------------------------
# 6. POLYNOMIAL DEGREE COMPARISON
# --------------------------------------------------

print("\nPOLYNOMIAL DEGREE COMPARISON")
print("----------------------------")

for degree in [2, 3]:

    model = make_pipeline(
        PolynomialFeatures(degree=degree, include_bias=False),
        LinearRegression()
    )

    model.fit(X_train_reg, y_train_reg)

    predictions = model.predict(X_val_reg)

    mae = mean_absolute_error(y_val_reg, predictions)

    print("Degree:", degree, "| Validation MAE:", mae)


# --------------------------------------------------
# 7. FINAL REGRESSION TEST
# --------------------------------------------------

X_reg_development = np.concatenate((X_train_reg, X_val_reg))
y_reg_development = np.concatenate((y_train_reg, y_val_reg))

best_regression_model.fit(
    X_reg_development, y_reg_development
)

final_predictions = best_regression_model.predict(X_test_reg)

test_mae = mean_absolute_error(y_test_reg, final_predictions)
test_rmse = np.sqrt(mean_squared_error(y_test_reg, final_predictions))
test_r2 = r2_score(y_test_reg, final_predictions)

print("\nSelected Regression Model:", best_regression_name)
print("Held-out Test MAE:", test_mae)
print("Held-out Test RMSE:", test_rmse)
print("Held-out Test R2:", test_r2)
print("Prediction Shape:", final_predictions.shape)

regression_test = pd.DataFrame({
    "Distance": X_test_reg.flatten(),
    "Actual Delivery Time": y_test_reg,
    "Predicted Delivery Time": final_predictions
})

regression_test.to_csv(
    "outputs/regression_test_predictions.csv", index=False
)


# --------------------------------------------------
# 8. FINAL OBSERVATIONS
# --------------------------------------------------

print("\nFINAL OBSERVATIONS")
print("------------------")

print("Classification selects:", best_model_name)
print("Regression selects:", best_regression_name)

print("\nClassification predicts categories.")
print("Regression predicts numerical delivery times.")

print("\nAll results saved successfully.")
