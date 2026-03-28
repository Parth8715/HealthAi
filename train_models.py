"""
AI-Based Smart Disease Prediction & Health Analytics System
===========================================================
train_models.py — Trains Diabetes & Heart Disease models
and saves them to the /models folder.

Run this FIRST before starting the web app:
    pip install -r requirements.txt
    python train_models.py
"""

import os
import pickle
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, roc_auc_score, roc_curve
)

warnings.filterwarnings('ignore')
os.makedirs('models', exist_ok=True)
os.makedirs('static/img', exist_ok=True)

# ─────────────────────────────────────────────
# DIABETES DATASET  (PIMA Indians)
# ─────────────────────────────────────────────
print("\n" + "="*55)
print("  TRAINING DIABETES MODEL")
print("="*55)

DIABETES_CSV = "data/diabetes.csv"

if not os.path.exists(DIABETES_CSV):
    print("[INFO] Generating synthetic diabetes dataset …")
    np.random.seed(42)
    n = 768
    df_d = pd.DataFrame({
        'Pregnancies':      np.random.randint(0, 17, n),
        'Glucose':          np.random.normal(121, 32, n).clip(44, 199).astype(int),
        'BloodPressure':    np.random.normal(69, 19, n).clip(24, 122).astype(int),
        'SkinThickness':    np.random.normal(20, 16, n).clip(0, 99).astype(int),
        'Insulin':          np.random.normal(80, 115, n).clip(0, 846).astype(int),
        'BMI':              np.random.normal(32, 8, n).clip(18, 67).round(1),
        'DiabetesPedigreeFunction': np.random.exponential(0.47, n).clip(0.08, 2.42).round(3),
        'Age':              np.random.randint(21, 81, n),
    })
    # Outcome correlated with glucose & BMI
    prob = (
        0.003 * df_d['Glucose'] +
        0.02  * df_d['BMI'] +
        0.01  * df_d['Age'] - 5
    )
    prob = 1 / (1 + np.exp(-prob))
    df_d['Outcome'] = (np.random.rand(n) < prob).astype(int)
    os.makedirs('data', exist_ok=True)
    df_d.to_csv(DIABETES_CSV, index=False)
    print(f"[INFO] Saved synthetic diabetes data → {DIABETES_CSV}")
else:
    df_d = pd.read_csv(DIABETES_CSV)
    print(f"[INFO] Loaded {DIABETES_CSV}  shape={df_d.shape}")

# Preprocessing
zero_cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
for col in zero_cols:
    df_d[col].replace(0, df_d[col].median(), inplace=True)

X_d = df_d.drop('Outcome', axis=1)
y_d = df_d['Outcome']

scaler_d = StandardScaler()
X_d_scaled = scaler_d.fit_transform(X_d)

X_tr, X_te, y_tr, y_te = train_test_split(
    X_d_scaled, y_d, test_size=0.2, random_state=42, stratify=y_d
)

# Train multiple models, keep best
models_d = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Decision Tree':       DecisionTreeClassifier(max_depth=5, random_state=42),
    'Random Forest':       RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42),
    'SVM':                 SVC(probability=True, kernel='rbf', random_state=42),
    'Gradient Boosting':   GradientBoostingClassifier(n_estimators=150, learning_rate=0.1, random_state=42),
}

best_acc_d, best_model_d, best_name_d = 0, None, ''
results_d = {}

for name, m in models_d.items():
    m.fit(X_tr, y_tr)
    acc = accuracy_score(y_te, m.predict(X_te))
    cv  = cross_val_score(m, X_d_scaled, y_d, cv=5, scoring='accuracy').mean()
    auc = roc_auc_score(y_te, m.predict_proba(X_te)[:, 1])
    results_d[name] = {'accuracy': acc, 'cv_accuracy': cv, 'roc_auc': auc}
    print(f"  {name:<25} Acc={acc:.3f}  CV={cv:.3f}  AUC={auc:.3f}")
    if acc > best_acc_d:
        best_acc_d, best_model_d, best_name_d = acc, m, name

print(f"\n  ✓ Best model: {best_name_d}  (accuracy={best_acc_d:.3f})")
print(classification_report(y_te, best_model_d.predict(X_te),
                             target_names=['No Diabetes','Diabetes']))

# Save
pickle.dump(best_model_d,  open('models/diabetes_model.pkl',  'wb'))
pickle.dump(scaler_d,       open('models/diabetes_scaler.pkl', 'wb'))

# Feature importance (for frontend display)
if hasattr(best_model_d, 'feature_importances_'):
    fi = dict(zip(X_d.columns, best_model_d.feature_importances_.tolist()))
else:
    fi = dict(zip(X_d.columns, [0.125]*8))
pickle.dump(fi, open('models/diabetes_feature_importance.pkl', 'wb'))

# Confusion matrix image
cm = confusion_matrix(y_te, best_model_d.predict(X_te))
fig, ax = plt.subplots(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['No Diabetes','Diabetes'],
            yticklabels=['No Diabetes','Diabetes'], ax=ax)
ax.set_title(f'Diabetes — {best_name_d}', fontweight='bold')
ax.set_ylabel('Actual'); ax.set_xlabel('Predicted')
plt.tight_layout()
plt.savefig('static/img/diabetes_cm.png', dpi=120)
plt.close()

# ROC curve
fpr, tpr, _ = roc_curve(y_te, best_model_d.predict_proba(X_te)[:, 1])
fig, ax = plt.subplots(figsize=(5, 4))
ax.plot(fpr, tpr, color='#2563eb', lw=2, label=f'AUC = {best_acc_d:.3f}')
ax.plot([0, 1], [0, 1], '--', color='gray')
ax.set_xlabel('False Positive Rate'); ax.set_ylabel('True Positive Rate')
ax.set_title('Diabetes — ROC Curve', fontweight='bold')
ax.legend(); plt.tight_layout()
plt.savefig('static/img/diabetes_roc.png', dpi=120)
plt.close()

# ─────────────────────────────────────────────
# HEART DISEASE DATASET  (UCI)
# ─────────────────────────────────────────────
print("\n" + "="*55)
print("  TRAINING HEART DISEASE MODEL")
print("="*55)

HEART_CSV = "data/heart.csv"

if not os.path.exists(HEART_CSV):
    print("[INFO] Generating synthetic heart disease dataset …")
    np.random.seed(7)
    n = 1025
    df_h = pd.DataFrame({
        'age':      np.random.randint(29, 77, n),
        'sex':      np.random.randint(0, 2, n),
        'cp':       np.random.randint(0, 4, n),
        'trestbps': np.random.normal(131, 18, n).clip(94, 200).astype(int),
        'chol':     np.random.normal(246, 52, n).clip(126, 564).astype(int),
        'fbs':      np.random.randint(0, 2, n),
        'restecg':  np.random.randint(0, 3, n),
        'thalach':  np.random.normal(149, 23, n).clip(71, 202).astype(int),
        'exang':    np.random.randint(0, 2, n),
        'oldpeak':  np.random.exponential(1.0, n).clip(0, 6.2).round(1),
        'slope':    np.random.randint(0, 3, n),
        'ca':       np.random.randint(0, 5, n),
        'thal':     np.random.choice([0, 1, 2, 3], n),
    })
    prob_h = (
        0.03  * df_h['age'] +
        0.3   * df_h['exang'] +
        0.1   * df_h['oldpeak'] +
        0.1   * df_h['ca'] - 2.5
    )
    prob_h = 1 / (1 + np.exp(-prob_h))
    df_h['target'] = (np.random.rand(n) < prob_h).astype(int)
    df_h.to_csv(HEART_CSV, index=False)
    print(f"[INFO] Saved synthetic heart data → {HEART_CSV}")
else:
    df_h = pd.read_csv(HEART_CSV)
    print(f"[INFO] Loaded {HEART_CSV}  shape={df_h.shape}")

X_h = df_h.drop('target', axis=1)
y_h = df_h['target']

scaler_h = StandardScaler()
X_h_scaled = scaler_h.fit_transform(X_h)

X_tr2, X_te2, y_tr2, y_te2 = train_test_split(
    X_h_scaled, y_h, test_size=0.2, random_state=42, stratify=y_h
)

models_h = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Decision Tree':       DecisionTreeClassifier(max_depth=5, random_state=42),
    'Random Forest':       RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42),
    'SVM':                 SVC(probability=True, kernel='rbf', random_state=42),
    'Gradient Boosting':   GradientBoostingClassifier(n_estimators=150, learning_rate=0.1, random_state=42),
}

best_acc_h, best_model_h, best_name_h = 0, None, ''
results_h = {}

for name, m in models_h.items():
    m.fit(X_tr2, y_tr2)
    acc = accuracy_score(y_te2, m.predict(X_te2))
    cv  = cross_val_score(m, X_h_scaled, y_h, cv=5, scoring='accuracy').mean()
    auc = roc_auc_score(y_te2, m.predict_proba(X_te2)[:, 1])
    results_h[name] = {'accuracy': acc, 'cv_accuracy': cv, 'roc_auc': auc}
    print(f"  {name:<25} Acc={acc:.3f}  CV={cv:.3f}  AUC={auc:.3f}")
    if acc > best_acc_h:
        best_acc_h, best_model_h, best_name_h = acc, m, name

print(f"\n  ✓ Best model: {best_name_h}  (accuracy={best_acc_h:.3f})")
print(classification_report(y_te2, best_model_h.predict(X_te2),
                             target_names=['No Heart Disease','Heart Disease']))

pickle.dump(best_model_h,  open('models/heart_model.pkl',  'wb'))
pickle.dump(scaler_h,       open('models/heart_scaler.pkl', 'wb'))

if hasattr(best_model_h, 'feature_importances_'):
    fi_h = dict(zip(X_h.columns, best_model_h.feature_importances_.tolist()))
else:
    fi_h = dict(zip(X_h.columns, [1/13]*13))
pickle.dump(fi_h, open('models/heart_feature_importance.pkl', 'wb'))

cm2 = confusion_matrix(y_te2, best_model_h.predict(X_te2))
fig, ax = plt.subplots(figsize=(5, 4))
sns.heatmap(cm2, annot=True, fmt='d', cmap='Reds',
            xticklabels=['No Heart Disease','Heart Disease'],
            yticklabels=['No Heart Disease','Heart Disease'], ax=ax)
ax.set_title(f'Heart Disease — {best_name_h}', fontweight='bold')
ax.set_ylabel('Actual'); ax.set_xlabel('Predicted')
plt.tight_layout()
plt.savefig('static/img/heart_cm.png', dpi=120)
plt.close()

fpr2, tpr2, _ = roc_curve(y_te2, best_model_h.predict_proba(X_te2)[:, 1])
fig, ax = plt.subplots(figsize=(5, 4))
ax.plot(fpr2, tpr2, color='#dc2626', lw=2, label=f'AUC = {best_acc_h:.3f}')
ax.plot([0, 1], [0, 1], '--', color='gray')
ax.set_xlabel('False Positive Rate'); ax.set_ylabel('True Positive Rate')
ax.set_title('Heart Disease — ROC Curve', fontweight='bold')
ax.legend(); plt.tight_layout()
plt.savefig('static/img/heart_roc.png', dpi=120)
plt.close()

# ─────────────────────────────────────────────
# SAVE METADATA (used by Flask)
# ─────────────────────────────────────────────
import json
meta = {
    'diabetes': {
        'best_model': best_name_d,
        'accuracy':   round(best_acc_d * 100, 2),
        'auc':        round(results_d[best_name_d]['roc_auc'], 4),
        'all_results': {k: {m: round(v, 4) for m, v in vals.items()}
                        for k, vals in results_d.items()}
    },
    'heart': {
        'best_model': best_name_h,
        'accuracy':   round(best_acc_h * 100, 2),
        'auc':        round(results_h[best_name_h]['roc_auc'], 4),
        'all_results': {k: {m: round(v, 4) for m, v in vals.items()}
                        for k, vals in results_h.items()}
    }
}
with open('models/meta.json', 'w') as f:
    json.dump(meta, f, indent=2)

print("\n" + "="*55)
print("  ALL MODELS TRAINED & SAVED SUCCESSFULLY")
print("="*55)
print(f"  Diabetes model   : models/diabetes_model.pkl  ({best_acc_d*100:.1f}%)")
print(f"  Heart model      : models/heart_model.pkl     ({best_acc_h*100:.1f}%)")
print("  Images           : static/img/")
print("  Metadata         : models/meta.json")
print("\n  Next step → python app.py")
print("="*55 + "\n")
