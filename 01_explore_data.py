"""
STAGE 3: Dataset Exploration
Project: Region-Specific Flood & Drought Risk Prediction
"""
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # ← prevents tkinter/GUI popup issues
import matplotlib.pyplot as plt
import seaborn as sns
import os

os.makedirs("outputs", exist_ok=True)
df = pd.read_csv("data/dataset.csv")

print("=" * 60)
print("STEP 1: Basic Dataset Info")
print("=" * 60)
print(f"Shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")
print(f"\nData types:\n{df.dtypes}")
print(f"\nFirst 5 rows:\n{df.head()}")

print("\nMissing Values:")
print(df.isnull().sum())

print("\nClass Distribution:")
cc = df["Risk_Label"].value_counts()
print(cc)

print("\nRegions:")
for r in df["Region"].unique():
    print(f"  - {r}")

FEATURES = ["Rainfall_mm", "Temperature_C", "Humidity_percent",
            "Soil_Moisture_percent", "Water_Body_Level"]
print("\nStatistical Summary:")
print(df[FEATURES].describe().round(2))

# Plot 1: Class distribution
plt.figure(figsize=(7, 5))
cc.plot(kind="bar", color=["#2196F3","#FF9800","#4CAF50"], edgecolor="black")
plt.title("Class Distribution", fontsize=14, fontweight="bold")
plt.xlabel("Risk Label")
plt.ylabel("Count")
plt.xticks(rotation=0)
for i, v in enumerate(cc):
    plt.text(i, v + 30, str(v), ha="center", fontweight="bold")
plt.tight_layout()
plt.savefig("outputs/01_class_distribution.png", dpi=150)
plt.close()
print("Saved: outputs/01_class_distribution.png")

# Plot 2: Feature distributions
fig, axes = plt.subplots(2, 3, figsize=(15, 9))
axes = axes.flatten()
for i, feat in enumerate(FEATURES):
    for label, color in zip(["Normal","Flood","Drought"],
                            ["#4CAF50","#2196F3","#FF9800"]):
        axes[i].hist(df[df["Risk_Label"] == label][feat],
                     bins=40, alpha=0.6, label=label, color=color)
    axes[i].set_title(f"Distribution of {feat}", fontweight="bold")
    axes[i].set_xlabel(feat)
    axes[i].set_ylabel("Frequency")
    axes[i].legend()
axes[5].set_visible(False)
plt.suptitle("Feature Distributions by Risk Label", fontsize=15, fontweight="bold")
plt.tight_layout()
plt.savefig("outputs/02_feature_distributions.png", dpi=150)
plt.close()
print("Saved: outputs/02_feature_distributions.png")

# Plot 3: Correlation heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(df[FEATURES].corr(), annot=True, fmt=".2f",
            cmap="coolwarm", square=True, linewidths=0.5)
plt.title("Feature Correlation Heatmap", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("outputs/03_correlation_heatmap.png", dpi=150)
plt.close()
print("Saved: outputs/03_correlation_heatmap.png")

print("\n" + "=" * 60)
print("DATA EXPLORATION COMPLETE!")
print("All 3 graphs saved in outputs/ folder.")
print("=" * 60)