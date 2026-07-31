import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

from sklearn.ensemble import (
    RandomForestClassifier,
    AdaBoostClassifier,
    GradientBoostingClassifier
)

from xgboost import XGBClassifier


# ==========================
# LOAD DATASET
# ==========================

df = pd.read_csv("diabetes.csv")

print("First 5 Rows")
print(df.head())

print("\nShape")
print(df.shape)

print("\nMissing Values")
print(df.isnull().sum())


# ==========================
# FEATURES & TARGET
# ==========================

X = df.drop("Outcome", axis=1)
y = df["Outcome"]

columns = X.columns.tolist()


# ==========================
# FEATURE SCALING
# ==========================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)


# ==========================
# TRAIN TEST SPLIT
# ==========================

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTrain Shape :", X_train.shape)
print("Test Shape :", X_test.shape)


# ======================================================
# MANUAL HYPERPARAMETER SEARCH (SVM)
# ======================================================

print("\n========== Manual Search ==========")

C_values = [1, 10, 20]
kernels = ["linear", "rbf"]

manual_results = []

best_accuracy = 0
best_model = None

for c in C_values:
    for kernel in kernels:

        model = SVC(C=c, kernel=kernel)

        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)

        manual_results.append([c, kernel, acc])

        if acc > best_accuracy:
            best_accuracy = acc
            best_model = model

manual_df = pd.DataFrame(
    manual_results,
    columns=["C", "Kernel", "Accuracy"]
)

print(manual_df)

print("\nBest Manual Accuracy :", best_accuracy)


# ======================================================
# GRID SEARCH
# ======================================================

print("\n========== Grid Search ==========")

param_grid = {
    "C": [1, 10, 20],
    "kernel": ["linear", "rbf"]
}

grid = GridSearchCV(
    SVC(),
    param_grid,
    cv=5
)

grid.fit(X_train, y_train)

print("Best Parameters :", grid.best_params_)
print("Best Score :", grid.best_score_)

svm = grid.best_estimator_

y_pred_svm = svm.predict(X_test)

svm_accuracy = accuracy_score(y_test, y_pred_svm)


# ======================================================
# RANDOM SEARCH
# ======================================================

print("\n========== Random Search ==========")

random = RandomizedSearchCV(
    SVC(),
    param_distributions=param_grid,
    n_iter=5,
    cv=5,
    random_state=42
)

random.fit(X_train, y_train)

print("Best Parameters :", random.best_params_)
print("Best Score :", random.best_score_)


# ======================================================
# RANDOM FOREST
# ======================================================

print("\n========== Random Forest ==========")

rf = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf.fit(X_train, y_train)

y_pred_rf = rf.predict(X_test)

rf_accuracy = accuracy_score(y_test, y_pred_rf)

print("Accuracy :", rf_accuracy)


# ======================================================
# ADABOOST
# ======================================================

print("\n========== AdaBoost ==========")

ada = AdaBoostClassifier(
    n_estimators=100,
    random_state=42
)

ada.fit(X_train, y_train)

y_pred_ada = ada.predict(X_test)

ada_accuracy = accuracy_score(y_test, y_pred_ada)

print("Accuracy :", ada_accuracy)


# ======================================================
# GRADIENT BOOSTING
# ======================================================

print("\n========== Gradient Boosting ==========")

gb = GradientBoostingClassifier(
    n_estimators=100,
    learning_rate=0.1,
    random_state=42
)

gb.fit(X_train, y_train)

y_pred_gb = gb.predict(X_test)

gb_accuracy = accuracy_score(y_test, y_pred_gb)

print("Accuracy :", gb_accuracy)


# ======================================================
# XGBOOST
# ======================================================

print("\n========== XGBoost ==========")

xgb = XGBClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=3,
    random_state=42,
    eval_metric="logloss"
)

xgb.fit(X_train, y_train)

y_pred_xgb = xgb.predict(X_test)

xgb_accuracy = accuracy_score(y_test, y_pred_xgb)

print("Accuracy :", xgb_accuracy)


# ======================================================
# COMPARISON TABLE
# ======================================================

comparison = pd.DataFrame({
    "Algorithm": [
        "SVM",
        "Random Forest",
        "AdaBoost",
        "Gradient Boosting",
        "XGBoost"
    ],
    "Accuracy": [
        svm_accuracy,
        rf_accuracy,
        ada_accuracy,
        gb_accuracy,
        xgb_accuracy
    ]
})

print("\n==============================")
print("Model Comparison")
print("==============================")

print(comparison)

best_algorithm = comparison.loc[
    comparison["Accuracy"].idxmax()
]

print("\nBest Model")
print(best_algorithm)


# ======================================================
# SAVE BEST MODEL
# ======================================================

best_name = best_algorithm["Algorithm"]

if best_name == "SVM":
    final_model = svm

elif best_name == "Random Forest":
    final_model = rf

elif best_name == "AdaBoost":
    final_model = ada

elif best_name == "Gradient Boosting":
    final_model = gb

else:
    final_model = xgb

joblib.dump(final_model, "model.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(columns, "columns.pkl")

print("\nModel Saved Successfully")