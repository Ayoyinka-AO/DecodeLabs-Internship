import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, precision_recall_curve, auc
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline

# ----------------------------------------------------
# 1. GENERATE SYNTHETIC FRAUD DATASET
# ----------------------------------------------------
np.random.seed(42)
n_samples = 100000
n_features = 10

# Create highly imbalanced features (99% legitimate, 1% fraud)
X_raw = np.random.randn(n_samples, n_features)
y_raw = np.random.choice([0, 1], size=n_samples, p=[0.99, 0.01])

# Inject signal into fraud cases so the models can actually learn
X_raw[y_raw == 1] += np.random.uniform(1.5, 3.0, size=(sum(y_raw == 1), n_features))

columns = [f'V{i}' for i in range(1, n_features + 1)]
df = pd.DataFrame(X_raw, columns=columns)
df['Amount'] = np.random.exponential(scale=50, size=n_samples)
df['Class'] = y_raw

# ----------------------------------------------------
# 2. DATA PREPARATION
# ----------------------------------------------------
X = df.drop(columns=['Class'])
y = df['Class']

# Stratify split to preserve the 1% minority class ratio in both sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# ----------------------------------------------------
# 3. PIPELINE CONSTRUCTION
# ----------------------------------------------------
lr_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('smote', SMOTE(random_state=42)),
    ('classifier', LogisticRegression(max_iter=1000, random_state=42))
])

rf_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('smote', SMOTE(random_state=42)),
    ('classifier', RandomForestClassifier(random_state=42))
])

# ----------------------------------------------------
# 4. HYPERPARAMETER TUNING WITH GRID SEARCH
# ----------------------------------------------------
lr_param_grid = {'classifier__C': [0.01, 0.1, 1, 10]}
rf_param_grid = {'classifier__n_estimators': [100, 200], 'classifier__max_depth': [5, 10]}


print("--- Tuning Logistic Regression Pipeline ---")
lr_grid = GridSearchCV(lr_pipeline, lr_param_grid, cv=3, scoring='roc_auc', n_jobs=-1)
lr_grid.fit(X_train, y_train)

print("--- Tuning Random Forest Pipeline ---")
rf_grid = GridSearchCV(rf_pipeline, rf_param_grid, cv=3, scoring='roc_auc', n_jobs=-1)
rf_grid.fit(X_train, y_train)

# ----------------------------------------------------
# 5. CLEAN EVALUATION FUNCTION
# ----------------------------------------------------
def evaluate_fraud_model(model, X_test, y_test, name):
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    
    # Calculate Precision-Recall Area Under Curve (PR-AUC)
    precision_vals, recall_vals, _ = precision_recall_curve(y_test, y_proba)
    pr_auc = auc(recall_vals, precision_vals)
    roc_auc = roc_auc_score(y_test, y_proba)
    
    print(f"\n================ {name} Performance ================")
    print(classification_report(y_test, y_pred, target_names=['Legit', 'Fraud']))
    print(f"ROC-AUC Score: {roc_auc:.4f}")
    print(f"PR-AUC Score:  {pr_auc:.4f}")

# ----------------------------------------------------
# 6. RUN EVALUATIONS
# ----------------------------------------------------
evaluate_fraud_model(lr_grid.best_estimator_, X_test, y_test, "Logistic Regression (with SMOTE)")
evaluate_fraud_model(rf_grid.best_estimator_, X_test, y_test, "Random Forest (with SMOTE)")

# ----------------------------------------------------
# 7. EXTRACT INTERPRETABLE INSIGHTS (COEFFICIENTS & IMPORTANCES)
# ----------------------------------------------------
# Extract Logistic Regression Weights Safely
best_lr_model = lr_grid.best_estimator_.named_steps['classifier']
if hasattr(best_lr_model, 'coef_'):
    print("\n================ Logistic Regression Coefficients ================")
    coefficients = best_lr_model.coef_[0]
    for col, coef in zip(X.columns, coefficients):
        print(f"{col}: {coef:.4f}")

# Extract Random Forest Feature Importances Safely
best_rf_model = rf_grid.best_estimator_.named_steps['classifier']
if hasattr(best_rf_model, 'feature_importances_'):
    print("\n================ Random Forest Feature Importances ================")
    importances = best_rf_model.feature_importances_
    for col, imp in zip(X.columns, importances):
        print(f"{col}: {imp:.4f}")
