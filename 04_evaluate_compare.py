"""
STAGE 6: Model Evaluation & Comparison
Project: Region-Specific Flood & Drought Risk Prediction
"""
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns, joblib, os
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, classification_report, confusion_matrix)

os.makedirs("outputs", exist_ok=True)
X_test  = np.load("outputs/X_test.npy")
y_test  = np.load("outputs/y_test.npy")
le      = joblib.load("outputs/label_encoder.pkl")
classes = le.classes_

mnames = ["Random_Forest","Gradient_Boosting","SVM","KNN","Logistic_Regression","Naive_Bayes"]
dnames = ["Random Forest","Gradient Boosting","SVM","KNN","Logistic Regression","Naive Bayes"]

print("="*65)
print("EVALUATING ALL MODELS")
print("="*65)

results = []
for fn, dn in zip(mnames, dnames):
    m = joblib.load(f"outputs/model_{fn}.pkl")
    p = m.predict(X_test)
    row = {
        "Model":     dn,
        "Accuracy":  round(accuracy_score(y_test,p)*100,2),
        "Precision": round(precision_score(y_test,p,average="weighted",zero_division=0)*100,2),
        "Recall":    round(recall_score(y_test,p,average="weighted",zero_division=0)*100,2),
        "F1-Score":  round(f1_score(y_test,p,average="weighted",zero_division=0)*100,2),
    }
    results.append(row)
    print(f"\n  {dn}")
    print(f"  Acc:{row['Accuracy']}%  Prec:{row['Precision']}%  Recall:{row['Recall']}%  F1:{row['F1-Score']}%")

df_r = pd.DataFrame(results).sort_values("F1-Score", ascending=False)
print("\n"+df_r.to_string(index=False))

metrics = ["Accuracy","Precision","Recall","F1-Score"]
x, bw   = np.arange(len(dnames)), 0.2
colors  = ["#1565C0","#2E7D32","#E65100","#6A1B9A"]
fig, ax = plt.subplots(figsize=(15,7))
fig.patch.set_facecolor("#0F1923"); ax.set_facecolor("#0F1923")
for i,(met,col) in enumerate(zip(metrics,colors)):
    vals = [r[met] for r in results]
    bars = ax.bar(x+i*bw, vals, bw, label=met, color=col, alpha=0.9, edgecolor="white", lw=0.4)
    for b in bars:
        h=b.get_height()
        ax.text(b.get_x()+b.get_width()/2, h+0.2, f"{h:.1f}",
                ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="white")
ax.set_xticks(x+bw*1.5)
ax.set_xticklabels(dnames, rotation=12, ha="right", fontsize=10, color="white")
ax.set_ylim(60,110); ax.set_xlabel("ML Models",fontsize=12,color="white")
ax.set_ylabel("Score (%)",fontsize=12,color="white")
ax.set_title("Model Performance Comparison — Flood & Drought Risk Prediction",
             fontsize=14, fontweight="bold", color="white", pad=15)
ax.tick_params(colors="white")
for sp in ax.spines.values(): sp.set_edgecolor("#333")
ax.grid(axis="y",linestyle="--",alpha=0.2,color="white")
ax.legend(facecolor="#1A2530",labelcolor="white",fontsize=10,loc="lower right")
plt.tight_layout()
plt.savefig("outputs/04_model_comparison.png",dpi=150,facecolor="#0F1923"); plt.show()
print("Saved: outputs/04_model_comparison.png")

rf    = joblib.load("outputs/model_Random_Forest.pkl")
y_prf = rf.predict(X_test)
fig, ax = plt.subplots(figsize=(7,6))
fig.patch.set_facecolor("#0F1923"); ax.set_facecolor("#0F1923")
sns.heatmap(confusion_matrix(y_test,y_prf), annot=True, fmt="d", cmap="YlOrRd",
            xticklabels=classes, yticklabels=classes, linewidths=1,
            linecolor="#0F1923", ax=ax, annot_kws={"size":13,"weight":"bold"})
ax.set_title("Confusion Matrix — Random Forest",fontsize=14,fontweight="bold",color="white",pad=12)
ax.set_xlabel("Predicted",fontsize=11,color="white")
ax.set_ylabel("True",fontsize=11,color="white")
ax.tick_params(colors="white")
plt.tight_layout()
plt.savefig("outputs/05_confusion_matrix_rf.png",dpi=150,facecolor="#0F1923"); plt.show()
print("Saved: outputs/05_confusion_matrix_rf.png")

FEATURES = ["Rainfall_mm","Temperature_C","Humidity_percent","Soil_Moisture_percent","Water_Body_Level"]
imp = rf.feature_importances_; idx = np.argsort(imp)[::-1]
fig, ax = plt.subplots(figsize=(9,5))
fig.patch.set_facecolor("#0F1923"); ax.set_facecolor("#0F1923")
bars = ax.bar([FEATURES[i] for i in idx],[imp[i] for i in idx],
              color=["#FF6B35","#F7C59F","#EFEFD0","#004E89","#1A936F"],
              edgecolor="white",lw=0.5)
for b,v in zip(bars,[imp[i] for i in idx]):
    ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.003, f"{v:.3f}",
            ha="center",va="bottom",fontsize=11,fontweight="bold",color="white")
ax.set_title("Feature Importance — Random Forest",fontsize=14,fontweight="bold",color="white",pad=12)
ax.set_xlabel("Feature",fontsize=11,color="white")
ax.set_ylabel("Importance Score",fontsize=11,color="white")
ax.tick_params(colors="white")
for sp in ax.spines.values(): sp.set_edgecolor("#333")
ax.grid(axis="y",linestyle="--",alpha=0.2,color="white")
plt.tight_layout()
plt.savefig("outputs/06_feature_importance.png",dpi=150,facecolor="#0F1923"); plt.show()
print("Saved: outputs/06_feature_importance.png")

print("\n"+classification_report(y_test, y_prf, target_names=classes))
print("EVALUATION COMPLETE!")
