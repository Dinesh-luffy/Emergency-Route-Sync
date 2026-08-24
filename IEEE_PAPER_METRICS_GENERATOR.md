# IEEE Conference Paper - Evaluation Metrics & Graphs Generator

This script is specifically designed to generate **publication-ready, high-resolution (300 DPI)** graphs for your IEEE conference paper. It formats the plots using academic standards (serif fonts, clear labels, distinct colors) and computes all the necessary metrics (Precision, Recall, F1-Score, AUC).

## Instructions
1. Open your Kaggle Notebook where you just trained the models.
2. Create a **new code cell** at the very bottom.
3. Paste the entire script below and run it.
4. It will generate `.png` and `.pdf` files in the Kaggle output directory.
5. Use the download link at the end of the script to download a zip file containing all your professional graphs!

```python
# Install onnxruntime if not present in Kaggle
!pip install -q onnxruntime

import os
import shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (classification_report, confusion_matrix, 
                             roc_curve, auc, precision_recall_curve, average_precision_score)
import torch
from IPython.display import FileLink, display

# =====================================================================
# IEEE PLOT SETTINGS (Publication Quality)
# =====================================================================
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'DejaVu Serif'],
    'font.size': 12,
    'axes.labelsize': 14,
    'axes.titlesize': 16,
    'legend.fontsize': 12,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight'
})

os.makedirs('/kaggle/working/ieee_graphs', exist_ok=True)
out_dir = '/kaggle/working/ieee_graphs'

print("=== Generating IEEE Conference Quality Metrics ===")

# =====================================================================
# 1. GATHER PREDICTIONS (loads the EXACT held-out test split saved during
#    training, in models/crash_detector/train_colab / CRASH_DETECTOR_KAGGLE_TRAINING.md
#    — it does NOT re-derive its own split.)
# =====================================================================
# Why this matters: the previous version of this script re-split X_stats/y
# from scratch with train_test_split(random_state=42). Windows have 50%
# overlap, so a fresh random re-split (even with the "same" seed) is a
# second independent opportunity for near-duplicate windows to land on
# both sides — this is exactly what produced the earlier suspicious
# 1.0000 accuracy/precision/recall/F1/ROC-AUC for BOTH models. Loading the
# test_split.npz file persisted by the training script guarantees this
# script evaluates on genuinely held-out data.
test_split = np.load("/kaggle/working/models/saved_model/test_split.npz", allow_pickle=True)
X_test = test_split['X_test_stat']
X_raw_test = test_split['X_test_raw']
y_test = test_split['y_test']
src_test = test_split['src_test'] if 'src_test' in test_split.files else None
print(f"Loaded held-out test split: {len(y_test)} windows ({int(y_test.sum())} crash)")
if src_test is not None:
    print(f"  sources: kaggle={int((src_test=='kaggle').sum())}, uah={int((src_test=='uah').sum())}")

# Load saved Random Forest to get exact predictions
rf_model = joblib.load("/kaggle/working/models/saved_model/crash_detector_rf.joblib")
scaler = joblib.load("/kaggle/working/models/saved_model/crash_detector_scaler.joblib")
X_test_scaled = scaler.transform(X_test)

# RF Predictions
rf_preds = rf_model.predict(X_test_scaled)
rf_probs = rf_model.predict_proba(X_test_scaled)[:, 1]

# CNN Predictions (Using the saved ONNX model)
import onnxruntime as ort

onnx_path = "/kaggle/working/models/saved_model/crash_detector_cnn.onnx"
print(f"Loading ONNX model from {onnx_path}...")
ort_session = ort.InferenceSession(onnx_path)

X_raw_onnx = X_raw_test.astype(np.float32)
cnn_probs = []

for i in range(len(X_raw_onnx)):
    # Add batch dimension: (1, 8, 100)
    inputs = {ort_session.get_inputs()[0].name: np.expand_dims(X_raw_onnx[i], axis=0)}
    prob = ort_session.run(None, inputs)[0][0][0]
    cnn_probs.append(prob)
    
cnn_probs = np.array(cnn_probs)
cnn_preds = (cnn_probs >= 0.5).astype(int)

# =====================================================================
# 2. CONFUSION MATRICES (Side-by-Side Comparison)
# =====================================================================
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

cm_rf = confusion_matrix(y_test, rf_preds)
cm_cnn = confusion_matrix(y_test, cnn_preds)

sns.heatmap(cm_rf, annot=True, fmt='d', cmap='Blues', ax=axes[0], cbar=False,
            annot_kws={"size": 14}, xticklabels=['Normal', 'Crash'], yticklabels=['Normal', 'Crash'])
axes[0].set_title('Random Forest')
axes[0].set_xlabel('Predicted Label')
axes[0].set_ylabel('True Label')

sns.heatmap(cm_cnn, annot=True, fmt='d', cmap='Oranges', ax=axes[1], cbar=False,
            annot_kws={"size": 14}, xticklabels=['Normal', 'Crash'], yticklabels=['Normal', 'Crash'])
axes[1].set_title('Hybrid CNN-BiLSTM-Attn')
axes[1].set_xlabel('Predicted Label')

plt.suptitle('Confusion Matrix Comparison for Crash Detection', y=1.05)
plt.savefig(f'{out_dir}/confusion_matrices.pdf')
plt.savefig(f'{out_dir}/confusion_matrices.png')
plt.show()

# =====================================================================
# 3. ROC CURVE (Receiver Operating Characteristic)
# =====================================================================
fpr_rf, tpr_rf, _ = roc_curve(y_test, rf_probs)
roc_auc_rf = auc(fpr_rf, tpr_rf)

fpr_cnn, tpr_cnn, _ = roc_curve(y_test, cnn_probs)
roc_auc_cnn = auc(fpr_cnn, tpr_cnn)

plt.figure(figsize=(7, 6))
plt.plot(fpr_rf, tpr_rf, color='steelblue', lw=2, linestyle='--', label=f'Random Forest (AUC = {roc_auc_rf:.4f})')
plt.plot(fpr_cnn, tpr_cnn, color='darkorange', lw=2.5, label=f'Hybrid CNN-BiLSTM-Attn (AUC = {roc_auc_cnn:.4f})')
plt.plot([0, 1], [0, 1], color='gray', lw=1, linestyle=':')

plt.xlim([-0.02, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate (FPR)')
plt.ylabel('True Positive Rate (TPR)')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc="lower right")
plt.grid(alpha=0.3)
plt.savefig(f'{out_dir}/roc_curve_comparison.pdf')
plt.savefig(f'{out_dir}/roc_curve_comparison.png')
plt.show()

# =====================================================================
# 4. PRECISION-RECALL CURVE (Crucial for Imbalanced Datasets)
# =====================================================================
precision_rf, recall_rf, _ = precision_recall_curve(y_test, rf_probs)
ap_rf = average_precision_score(y_test, rf_probs)

precision_cnn, recall_cnn, _ = precision_recall_curve(y_test, cnn_probs)
ap_cnn = average_precision_score(y_test, cnn_probs)

plt.figure(figsize=(7, 6))
plt.plot(recall_rf, precision_rf, color='steelblue', lw=2, linestyle='--', label=f'Random Forest (AP = {ap_rf:.4f})')
plt.plot(recall_cnn, precision_cnn, color='darkorange', lw=2.5, label=f'Hybrid CNN-BiLSTM-Attn (AP = {ap_cnn:.4f})')

plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision-Recall (PR) Curve')
plt.legend(loc="lower left")
plt.grid(alpha=0.3)
plt.savefig(f'{out_dir}/pr_curve_comparison.pdf')
plt.savefig(f'{out_dir}/pr_curve_comparison.png')
plt.show()

# =====================================================================
# 5. METRICS TABLE EXPORT (LaTeX and CSV)
# =====================================================================
report_cnn = classification_report(y_test, cnn_preds, output_dict=True)
report_rf = classification_report(y_test, rf_preds, output_dict=True)

metrics = {
    'Model': ['Random Forest', 'Hybrid CNN-BiLSTM-Attn'],
    'Accuracy': [report_rf['accuracy'], report_cnn['accuracy']],
    'Precision (Crash)': [report_rf['1']['precision'], report_cnn['1']['precision']],
    'Recall (Crash)': [report_rf['1']['recall'], report_cnn['1']['recall']],
    'F1-Score (Crash)': [report_rf['1']['f1-score'], report_cnn['1']['f1-score']],
    'ROC AUC': [roc_auc_rf, roc_auc_cnn]
}

# =====================================================================
# 5b. WITHIN-SOURCE EVALUATION — the honest test of crash detection
# =====================================================================
# Every positive window comes from the Kaggle crash file; ~99% of negatives
# come from UAH. A model can therefore score well on the OVERALL test set by
# learning to identify the data source (sensor noise floor, mounting, firmware
# characteristics) rather than by learning crash physics.
#
# The decisive question is whether the model separates crash from non-crash
# WITHIN the Kaggle source alone -- same file, same sensor, same noise floor,
# where source identity carries zero information about the label.
#
# If within-Kaggle performance collapses toward chance while overall
# performance stays high, the overall number is measuring source recognition,
# NOT crash detection, and must not be reported as a crash-detection result.
from sklearn.metrics import roc_auc_score

if src_test is not None:
    k_mask = (src_test == 'kaggle')
    y_k = y_test[k_mask]
    print("\n" + "="*62)
    print("WITHIN-KAGGLE-SOURCE EVALUATION (the honest crash-detection test)")
    print("="*62)
    print(f"Kaggle-only test windows: {k_mask.sum()} ({int(y_k.sum())} crash, "
          f"{int((y_k==0).sum())} non-crash)")

    if y_k.sum() == 0 or (y_k == 0).sum() == 0:
        print("[WARNING] Kaggle-only test subset has only one class present --")
        print("[WARNING] cannot compute within-source metrics. The overall metrics")
        print("[WARNING] below CANNOT be shown to reflect crash detection rather")
        print("[WARNING] than source identification. Treat them as provisional.")
    else:
        for name, preds_all, probs_all in [("Random Forest", rf_preds, rf_probs),
                                            ("Hybrid CNN-BiLSTM-Attn", cnn_preds, cnn_probs)]:
            p, pr = preds_all[k_mask], probs_all[k_mask]
            try:
                auc_k = roc_auc_score(y_k, pr)
            except Exception:
                auc_k = float('nan')
            tp = int(((p == 1) & (y_k == 1)).sum())
            fp = int(((p == 1) & (y_k == 0)).sum())
            fn = int(((p == 0) & (y_k == 1)).sum())
            prec = tp / max(1, tp + fp)
            rec = tp / max(1, tp + fn)
            print(f"\n  {name} (within Kaggle only):")
            print(f"    ROC-AUC   = {auc_k:.4f}")
            print(f"    Precision = {prec:.4f}   Recall = {rec:.4f}")
            print(f"    TP={tp} FP={fp} FN={fn}")
            if not np.isnan(auc_k) and auc_k < 0.7:
                print(f"    [WARNING] Within-source AUC is near chance while the overall")
                print(f"    [WARNING] score is high -- this model is likely identifying the")
                print(f"    [WARNING] data SOURCE, not detecting crashes. Do not report the")
                print(f"    [WARNING] overall number as a crash-detection result.")
    print("="*62 + "\n")

df_metrics = pd.DataFrame(metrics)

# Leakage sanity check: on held-out data, real IMU crash detection does not
# score a perfect 1.0000 across the board. If this fires, do not use these
# numbers in the paper — re-check the split before trusting anything below.
numeric_cols = ['Accuracy', 'Precision (Crash)', 'Recall (Crash)', 'F1-Score (Crash)', 'ROC AUC']
if (df_metrics[numeric_cols] >= 0.999).all(axis=None):
    print("\n[WARNING] All metrics are >=0.999 for every model — this is a leakage red flag, not a good result.")
    print("[WARNING] Do not report these numbers until you've confirmed test_split.npz windows never overlap train/val.")

df_metrics.to_csv(f'{out_dir}/evaluation_metrics.csv', index=False)

# Generate LaTeX table code for the paper
latex_table = df_metrics.to_latex(index=False, float_format="%.4f", caption="Performance Comparison of Crash Detection Models", label="tab:metrics")
with open(f'{out_dir}/metrics_table.tex', 'w') as f:
    f.write(latex_table)

print("\n=== METRICS SAVED ===")
print("LaTeX table generated for easy copy-pasting into your IEEE template!")

# =====================================================================
# 6. ZIP AND DOWNLOAD
# =====================================================================
shutil.make_archive('/kaggle/working/ieee_paper_graphs', 'zip', out_dir)
print("\n✅ All graphs and metrics generated successfully!")
print("Click the link below to download your IEEE Publication Package:")
display(FileLink(r'ieee_paper_graphs.zip'))
```
