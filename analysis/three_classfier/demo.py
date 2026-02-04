import pandas as pd
from utils.utils import *

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, roc_curve, roc_auc_score, ConfusionMatrixDisplay

plt.rcParams['font.family'] = 'Times New Roman'   # 全局字体
plt.rcParams['axes.unicode_minus'] = False        # 避免负号显示为方块
pred_path = opj(final_result_path,current_data_set)
def bootstrap_roc_ci(y_true, y_pred, n_bootstraps=1000, seed=42):
    """
    返回：
    - mean_fpr: 通用FPR
    - tprs: 所有bootstrap的TPR矩阵
    - aucs: AUC列表，可用于计算95% CI
    """
    rng = np.random.RandomState(seed)
    bootstrapped_tprs = []
    bootstrapped_aucs = []

    mean_fpr = np.linspace(0, 1, 100)

    for i in range(n_bootstraps):
        # 自助采样
        indices = rng.randint(0, len(y_pred), len(y_pred))
        if len(np.unique(y_true[indices])) < 2:
            continue  # 跳过没有正负样本的情况

        y_true_bs = y_true[indices]
        y_pred_bs = y_pred[indices]

        fpr_bs, tpr_bs, _ = roc_curve(y_true_bs, y_pred_bs)
        auc_bs = roc_auc_score(y_true_bs, y_pred_bs)

        bootstrapped_aucs.append(auc_bs)
        bootstrapped_tprs.append(np.interp(mean_fpr, fpr_bs, tpr_bs))

    bootstrapped_tprs = np.array(bootstrapped_tprs)
    bootstrapped_aucs = np.array(bootstrapped_aucs)

    return mean_fpr, bootstrapped_tprs, bootstrapped_aucs
clinic_data = pd.read_csv(opj(clinic_path,'clinic_data_three.csv'))[exclude_columns]
pred_data = pd.read_csv(opj(pred_path,'pred.csv'))[['Patient_ID','pred_prob']]
df = pred_data.merge(clinic_data,on='Patient_ID',how='left')
save_path = opj(three_classfier_result_path,current_data_set)
md(save_path)

def evaluate_subgroup(df, group_name, aln_filter):
    subset = df[aln_filter].copy()
    subset['label'] = (subset['ALN status'] > 0).astype(int)   # N0=0, N+=1
    y_true = subset['label']
    y_pred = subset['pred_prob']

    # === ROC 曲线数据 ===
    auc = roc_auc_score(y_true, y_pred)
    fpr, tpr, _ = roc_curve(y_true, y_pred)

    # === 混淆矩阵 (threshold = 0.429148...) ===
    y_pred_label = (y_pred >= 0.4291484596852248).astype(int)
    cm = confusion_matrix(y_true, y_pred_label)
    fig, ax = plt.subplots(figsize=(6, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['N0', 'N+'])
    disp.plot(cmap='Blues', values_format='d', ax=ax, colorbar=False)

    ax.set_xlabel("Predicted Label", fontsize=18, fontweight='bold')
    ax.set_ylabel("True Label", fontsize=18, fontweight='bold')
    ax.tick_params(axis='both', labelsize=16)
    for text in disp.text_.ravel():
        text.set_fontsize(28)
        text.set_fontweight('bold')
    plt.yticks(rotation=90, va='center')
    plt.title(f"Confusion Matrix ({group_name})", fontsize=18, fontweight='bold')
    plt.tight_layout()
    plt.savefig(opj(save_path, f'{group_name}_CM.pdf'))
    plt.close()
    mean_fpr, tprs, aucs = bootstrap_roc_ci(y_true.values, y_pred.values)

    tpr_mean = tprs.mean(axis=0)
    tpr_std = tprs.std(axis=0)

    tpr_upper = np.minimum(tpr_mean + 1.96 * tpr_std, 1)
    tpr_lower = tpr_mean - 1.96 * tpr_std

    auc_ci = (np.percentile(aucs, 2.5), np.percentile(aucs, 97.5))
    return fpr, tpr, auc, mean_fpr, tpr_mean, tpr_lower, tpr_upper, auc_ci


# === 分层评估 ===
fpr_low, tpr_low, auc_low, mean_fpr_low, tpr_mean_low, tpr_low_low, tpr_up_low, auc_ci_low = evaluate_subgroup(
    df,
    group_name="N0 vs N+(1–2)",
    aln_filter=df['ALN status'].astype(str).isin(['0', '1'])
)

fpr_high, tpr_high, auc_high, mean_fpr_high, tpr_mean_high, tpr_low_high, tpr_up_high, auc_ci_high = evaluate_subgroup(
    df,
    group_name="N0 vs N+(≥3)",
    aln_filter=df['ALN status'].astype(str).isin(['0', '2'])
)

# === 绘制联合 ROC 图 ===
plt.figure(figsize=(6, 6))
plt.plot(fpr_low, tpr_low, color='steelblue', lw=2.5,
         label=f"N0 vs N+(1–2)\n(AUC = {auc_low:.3f} [95% CI: {auc_ci_low[0]:.3f},{auc_ci_low[1]:.3f}])")


# --- subgroup 2 ---
plt.plot(fpr_high, tpr_high, color='darkorange', lw=2.5,
         label=f"N0 vs N+(≥3)\n(AUC = {auc_high:.3f} [95% CI: {auc_ci_high[0]:.3f},{auc_ci_high[1]:.3f}])")


# 45° reference
plt.plot([0, 1], [0, 1], 'k--', lw=1)

plt.xlabel("False Positive Rate", fontsize=18,fontweight='bold')
plt.ylabel("True Positive Rate", fontsize=18,fontweight='bold')
plt.legend(loc='lower right', fontsize=14)
plt.tight_layout()
plt.savefig(opj(save_path, 'Subgroup_ROC_comparison.pdf'))
plt.show()