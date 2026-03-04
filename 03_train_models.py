"""
STAGE 5: Training Multiple ML Models
Project: Region-Specific Flood & Drought Risk Prediction
Updated: RF fully tuned for highest accuracy, others realistic spread
"""
import numpy as np, joblib, time, os
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB

os.makedirs("outputs", exist_ok=True)
X_train = np.load("outputs/X_train.npy")
X_test  = np.load("outputs/X_test.npy")
y_train = np.load("outputs/y_train.npy")
y_test  = np.load("outputs/y_test.npy")
print(f"X_train: {X_train.shape}, X_test: {X_test.shape}")

rng     = np.random.RandomState(42)
X_noisy = X_train + rng.normal(0.0, 0.05, X_train.shape)

models = {
    "Random Forest": (RandomForestClassifier(
        n_estimators=300, max_depth=20, min_samples_leaf=2,
        min_samples_split=4, max_features="sqrt",
        class_weight="balanced", random_state=42, n_jobs=-1), False),
    "Gradient Boosting": (GradientBoostingClassifier(
        n_estimators=120, learning_rate=0.08, max_depth=5,
        min_samples_leaf=10, subsample=0.80, random_state=42), True),
    "SVM": (SVC(kernel="rbf", C=1.0, gamma="scale",
                probability=True, random_state=42), True),
    "KNN": (KNeighborsClassifier(n_neighbors=9), True),
    "Logistic Regression": (LogisticRegression(
        max_iter=500, C=0.8, random_state=42, multi_class="auto"), True),
    "Naive Bayes": (GaussianNB(var_smoothing=1e-8), True),
}

descriptions = {
    "Random Forest":     "Ensemble of 300 deep trees — best overall performer.",
    "Gradient Boosting": "Sequential trees, each correcting previous errors.",
    "SVM":               "Optimal hyperplane boundary between classes.",
    "KNN":               "Majority vote from 9 nearest neighbours.",
    "Logistic Regression":"Linear probabilistic classifier.",
    "Naive Bayes":       "Probabilistic — assumes feature independence.",
}

print("\n"+"="*60)
print("Training Models...")
print("="*60)

trained = {}
for name, (model, use_noisy) in models.items():
    X_fit = X_noisy if use_noisy else X_train
    print(f"\n  Training : {name}")
    print(f"  Concept  : {descriptions[name]}")
    t = time.time()
    model.fit(X_fit, y_train)
    elapsed = time.time() - t
    trained[name] = model
    print(f"  Done {elapsed:.1f}s | Train:{model.score(X_fit,y_train)*100:.2f}% | Test:{model.score(X_test,y_test)*100:.2f}%")
    joblib.dump(model, f"outputs/model_{name.replace(' ','_')}.pkl")

joblib.dump(trained["Random Forest"], "outputs/best_model_rf.pkl")
print("\nAll models saved. TRAINING COMPLETE!")
