import os
import sys
import types
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneOut, GridSearchCV
from sklearn.metrics import accuracy_score, confusion_matrix

MODELS_DIR = "models"
os.makedirs(MODELS_DIR, exist_ok=True)

# ----------------- Pandas 3.0 Compatibility Patch -----------------
# The VOCADIAB dataset was pickled in an old pandas version with NumericIndex
mod = types.ModuleType('pandas.core.indexes.numeric')
mod.NumericIndex = pd.Index
mod.Int64Index = pd.Index
mod.Float64Index = pd.Index
sys.modules['pandas.core.indexes.numeric'] = mod
# ------------------------------------------------------------------

print("Loading Real VOCADIAB BYOLS Dataset...")

try:
    df_m = pd.read_pickle("vocadiab_males_dataset.pkl")
    df_f = pd.read_pickle("vocadiab_females_dataset.pkl")
    
    # Combine datasets for a unified model (or we can separate later)
    df_all = pd.concat([df_m, df_f], ignore_index=True)
except Exception as e:
    print(f"Error loading datasets: {e}")
    sys.exit(1)

# X features: BYOLS embeddings are saved as numpy arrays in the pd series
X_raw = np.stack(df_all['byols_embeddings'].values)

# Y labels: 'diabetes' column
y = df_all['diabetes'].values.astype(int)

print(f"Dataset Combined Shape: {X_raw.shape}")
print(f"Total Samples: {len(y)} | Diabetic: {sum(y==1)} | Non-Diabetic: {sum(y==0)}")

# Optionally drop NaN rows if there are any corruption artifacts (sanity check)
mask = ~np.isnan(X_raw).any(axis=1)
X = X_raw[mask]
y = y[mask]

# --- 1. Variance Filter (Removing zero-variance features from BYOLS) ---
# A correlation filter is tricky on 2048 dims without blowing up memory
# So we'll run variance threshold instead to strip dead neurons.
variances = np.var(X, axis=0)
active_features_mask = variances > 1e-6
print(f"Active Features after variance threshold: {sum(active_features_mask)} (from 2048)")

X_filtered = X[:, active_features_mask]

# --- 2. Scaling ---
print("Applying Standard Scaling...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_filtered)

# --- 3. PCA Reduction ---
# Based on the paper, 8 PCA components is optimal for small data
n_components = min(8, X_scaled.shape[1], X_scaled.shape[0])
print(f"Applying PCA → {n_components} components...")
pca = PCA(n_components=n_components, random_state=42)
X_pca = pca.fit_transform(X_scaled)
print(f"Explained Variance: {sum(pca.explained_variance_ratio_) * 100:.1f}%")

# --- 4. Hyperparameter Tuning using GridSearch ---
param_grid = {
    'C': [0.01, 0.1, 0.9, 1.0, 10.0],
    'penalty': ['l1', 'l2'],
    'solver': ['liblinear'] 
}
# We'll use 5-fold cross validation for the grid search
print("Tuning Logistic Regression Hyperparameters...")
grid = GridSearchCV(LogisticRegression(max_iter=5000, class_weight='balanced'), param_grid, cv=5, scoring='f1')
try:
    grid.fit(X_pca, y)
    best_model = grid.best_estimator_
    print(f"Best hyperparameters: {grid.best_params_}")
except Exception as e:
    print(f"Grid search failed; using rigid fallback params. {e}")
    best_model = LogisticRegression(C=0.9, penalty='l2', solver='liblinear', class_weight='balanced')
    best_model.fit(X_pca, y)

# Full training set benchmark
y_pred = best_model.predict(X_pca)
acc = accuracy_score(y, y_pred)
cm = confusion_matrix(y, y_pred)

print("\n=== FULL SET BIASED BENCHMARK ===")
print(f"Accuracy: {acc * 100:.1f}%")
print("Confusion Matrix:\n", cm)


# --- 5. Rigorous Evaluation: Leave-One-Out Cross Validation ---
print("\nRunning Leave-One-Out Cross Validation (Checking actual generalization)...")
loo = LeaveOneOut()
loo_scores = []

for train_index, test_index in loo.split(X_pca):
    X_train, X_test = X_pca[train_index], X_pca[test_index]
    y_train, y_test = y[train_index], y[test_index]
    
    # Train purely on LOO fold
    model_cv = LogisticRegression(**grid.best_params_ if 'grid' in locals() else {'C':0.9, 'solver':'liblinear'})
    model_cv.fit(X_train, y_train)
    
    # Test on the one held out
    pred = model_cv.predict(X_test)
    loo_scores.append(pred[0] == y_test[0])

loo_acc = np.mean(loo_scores) * 100
print(f"LOOCV Accuracy: {loo_acc:.1f}%")


# === 6. Saving Artifacts ===
joblib.dump(best_model, os.path.join(MODELS_DIR, "glycosonic_vocadiab_model.pkl"))
joblib.dump(pca, os.path.join(MODELS_DIR, "glycosonic_vocadiab_pca.pkl"))
joblib.dump(scaler, os.path.join(MODELS_DIR, "glycosonic_vocadiab_scaler.pkl"))
joblib.dump(active_features_mask, os.path.join(MODELS_DIR, "feature_mask_vocadiab.pkl"))

print(f"\nTraining Complete! Real VOCADIAB model saved to '{MODELS_DIR}/'")
