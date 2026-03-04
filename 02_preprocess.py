"""
STAGE 4: Data Preprocessing
Project: Region-Specific Flood & Drought Risk Prediction
Updated: Expanded dataset + SMOTE for class imbalance handling
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import joblib, os

os.makedirs("outputs", exist_ok=True)

print("="*60)
print("STEP 1: Loading Dataset")
df = pd.read_csv("data/dataset.csv")
print(f"Loaded {df.shape[0]} rows, {df.shape[1]} columns")

FEATURES = ["Rainfall_mm","Temperature_C","Humidity_percent","Soil_Moisture_percent","Water_Body_Level"]
X = df[FEATURES]
y = df["Risk_Label"]
print(f"\nClass distribution:\n{y.value_counts()}")

print("\nSTEP 2: Encoding Labels")
le = LabelEncoder()
y_encoded = le.fit_transform(y)
for cls, num in zip(le.classes_, range(len(le.classes_))):
    print(f"  {cls} => {num}")
joblib.dump(le, "outputs/label_encoder.pkl")
print("Label encoder saved.")

X = X.fillna(X.median())

print("\nSTEP 3: Scaling Features")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
joblib.dump(scaler, "outputs/scaler.pkl")
print("Scaler saved.")

print("\nSTEP 4: Train/Test Split 80/20")
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded)
print(f"Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")

print("\nSTEP 5: Applying SMOTE...")
print("Before SMOTE:", np.bincount(y_train))
try:
    from imblearn.over_sampling import SMOTE
except ImportError:
    os.system("pip install imbalanced-learn")
    from imblearn.over_sampling import SMOTE
sm = SMOTE(random_state=42, k_neighbors=5)
X_train, y_train = sm.fit_resample(X_train, y_train)
print("After  SMOTE:", np.bincount(y_train))
print("Flood and Drought are now fully represented!")

np.save("outputs/X_train.npy", X_train)
np.save("outputs/X_test.npy",  X_test)
np.save("outputs/y_train.npy", y_train)
np.save("outputs/y_test.npy",  y_test)
print("\nAll data saved to outputs/")
print("PREPROCESSING COMPLETE!")
