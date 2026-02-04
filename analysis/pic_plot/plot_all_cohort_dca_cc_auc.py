import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
from config.config import *
from utils.data_split import DataSplitUtil
from utils.utils import *
import joblib
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score,roc_curve, precision_recall_curve, f1_score
from sklearn.utils import resample
import warnings
from sklearn.metrics import balanced_accuracy_score
warnings.filterwarnings("ignore", category=UserWarning, message=".*does not have valid feature names.*")
from sklearn.metrics import (
    roc_curve, auc,
    accuracy_score, f1_score, precision_score, recall_score,
    roc_auc_score, confusion_matrix
)
plt.rcParams['font.family'] = 'Times New Roman'   # 全局字体
plt.rcParams['axes.unicode_minus'] = False        # 避免负号显示为方块
from sklearn.metrics import brier_score_loss
def find_best_threshold_by_youden(y_true, y_scores):
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    J = tpr - fpr
    ix = np.argmax(J)
    return thresholds[ix]
def get_ensemble_cv_train_preds(train_preds_all_models, train_trues_all_models):
    model_names = list(train_preds_all_models.keys())
    seeds = list(train_preds_all_models[model_names[0]].keys())
    n_folds = len(train_preds_all_models[model_names[0]][seeds[0]])

    preds_per_fold = {}
    labels_per_fold = {}

    for seed in seeds:
        for fold in range(n_folds):
            preds_per_fold[(seed, fold)] = []
            labels_per_fold[(seed, fold)] = train_trues_all_models[model_names[0]][seed][fold]

    for name in model_names:
        for seed in seeds:
            for fold in range(n_folds):
                preds_per_fold[(seed, fold)].append(train_preds_all_models[name][seed][fold])

    avg_preds_per_fold = {}
    for key in preds_per_fold:
        preds_stack = np.vstack(preds_per_fold[key])
        avg_preds_per_fold[key] = np.mean(preds_stack, axis=0)

    all_avg_preds = np.concatenate(list(avg_preds_per_fold.values()))
    all_labels = np.concatenate(list(labels_per_fold.values()))

    fpr, tpr, _ = roc_curve(all_labels, all_avg_preds)
    roc_auc = auc(fpr, tpr)
    ci_low, ci_up = bootstrap_auc_ci(all_labels, all_avg_preds)

    print(f" Ensemble Training CV AUC: {roc_auc:.4f} (95% CI [{ci_low:.4f}, {ci_up:.4f}])")
    return all_avg_preds, all_labels, fpr, tpr, roc_auc, ci_low, ci_up
def bootstrap_metric_ci(y_true, y_scores, metric_fn, threshold=None, n_bootstraps=200, ci=0.95, random_state=42):
        """
        使用 bootstrap 计算二分类指标的置信区间
        y_true: array-like, 真实标签
        y_scores: array-like, 预测概率
        metric_fn: 函数，返回单个指标（如 accuracy, sensitivity 等）
                signature: metric_fn(y_true, y_scores, threshold)
        threshold: 分类阈值
        n_bootstraps: 重采样次数
        ci: 置信水平
        """
        rng = np.random.RandomState(random_state)
        bootstrapped_scores = []
        n = len(y_true)
        for _ in range(n_bootstraps):
            indices = rng.choice(np.arange(n), size=n, replace=True)
            if len(np.unique(y_true[indices])) < 2:
                continue
            if threshold is not None:
                score = metric_fn(y_true[indices], y_scores[indices], threshold)
            else:
                score = metric_fn(y_true[indices], y_scores[indices])
            bootstrapped_scores.append(score)
        
        alpha = (1 - ci) / 2
        lower = np.percentile(bootstrapped_scores, 100 * alpha)
        upper = np.percentile(bootstrapped_scores, 100 * (1 - alpha))
        return lower, upper
def compute_metrics(y_true, y_scores, threshold):
    y_pred = (y_scores >= threshold).astype(int)
    acc = accuracy_score(y_true, y_pred)
    sens = recall_score(y_true, y_pred)  # TPR
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0
    ppv  = tp / (tp + fp) if (tp + fp) > 0 else 0
    npv  = tn / (tn + fn) if (tn + fn) > 0 else 0
    f1   = f1_score(y_true, y_pred)
    bas = balanced_accuracy_score(y_true, y_pred)
    return acc, sens, spec, ppv, npv, f1,bas
best_threshold_by_youden = 0.43608559384336765
# ========== 置信区间计算函数 ==========
def bootstrap_auc_ci(y_true, y_scores, n_bootstraps=200, ci=0.95, random_state=42):
    rng = np.random.RandomState(random_state)
    bootstrapped_scores = []
    n = len(y_true)
    for _ in range(n_bootstraps):
        indices = rng.choice(np.arange(n), size=n, replace=True)
        if len(np.unique(y_true[indices])) < 2:
            continue
        fpr, tpr, _ = roc_curve(y_true[indices], y_scores[indices])
        score = auc(fpr, tpr)
        bootstrapped_scores.append(score)
    alpha = (1 - ci) / 2
    lower = np.percentile(bootstrapped_scores, 100 * alpha)
    upper = np.percentile(bootstrapped_scores, 100 * (1 - alpha))
    return lower, upper
def plot_train_auc(save_path):
    # seeds_list = [1761, 1844, 517, 565, 651, 1843, 248, 1462, 767, 855, 1447, 1651, 1800, 358, 989, 1318, 1320, 1659,
                #  1879]
    seeds_list = [4890,4418,3999,637,508,422,1602,3919,620,3361]
    path = opj(weight_result_path,"ensemble_model")    
    model_pipelines = joblib.load(opj(path,'model_pipelines_all.joblib'))
    train_preds_all_models = joblib.load(opj(path,'train_preds_all_models.joblib'))
    train_trues_all_models = joblib.load(opj(path,'train_trues_all_models.joblib'))
    plt.figure(figsize=(10, 8))
    # 训练集 ROC
    for name in model_pipelines.keys():
        # 收集该模型所有验证预测
        all_preds = []
        all_labels = []
        for seed in seeds_list:
            for fold_preds in train_preds_all_models[name][seed].values():
                all_preds.append(fold_preds)
            for fold_trues in train_trues_all_models[name][seed].values():
                all_labels.append(fold_trues)
        all_preds = np.concatenate(all_preds)
        all_labels = np.concatenate(all_labels)

        fpr, tpr, _ = roc_curve(all_labels, all_preds)
        roc_auc = auc(fpr, tpr)
        ci_low, ci_up = bootstrap_auc_ci(all_labels, all_preds)

        plt.plot(fpr, tpr, label=f"{name.replace('Logistic','Logistic Regression').replace('MLP','Multilayer Perceptron').replace('KNN','K-Nearest Neighbors').replace('AdaBoost','Adaptive Boosting').replace('CatBoost','Categorical Boosting')}\n(AUC = {roc_auc:.3f} [95% CI: {ci_low:.3f},{ci_up:.3f}])")

    # 训练集集成
    train_avg_preds, train_labels, train_fpr, train_tpr, train_auc, train_ci_low, train_ci_up = get_ensemble_cv_train_preds(
        train_preds_all_models, train_trues_all_models)
    
    best_thresh = find_best_threshold_by_youden(train_labels, train_avg_preds)
    print(f">> Best threshold from training set (Youden): {best_thresh}")
    plt.plot(train_fpr, train_tpr, linewidth=2, color="black",
            label=f"Ensemble Model\n(AUC = {train_auc:.3f} [95% CI: {train_ci_low:.3f},{train_ci_up:.3f}])")
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.plot([0, 1], [0, 1], "--", color="grey")
    plt.xlabel("False Positive Rate", fontsize=20,fontweight='bold')
    plt.ylabel("True Positive Rate", fontsize=20,fontweight='bold')
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    plt.title(f"Internal Training Cohort(N = {int(len(train_labels)/10)})",fontsize=22,fontweight='bold')
    leg = plt.legend(loc="lower right", fontsize=18)
    for text in leg.get_texts():
        if "Ensemble Model" in text.get_text():
            text.set_fontweight('bold')
    plt.gca().set_aspect('equal', adjustable='box')
    plt.savefig(opj(save_path,f"roc_train.pdf"))
    plt.close()
    # 训练集指标计算
    acc, sens, spec, ppv, npv, f1,bas = compute_metrics(train_labels, train_avg_preds, best_thresh)

    acc_ci = bootstrap_metric_ci(train_labels, train_avg_preds,
                                lambda y, s, t: compute_metrics(y, s, t)[0],
                                threshold=best_thresh)
    sens_ci = bootstrap_metric_ci(train_labels, train_avg_preds,
                                lambda y, s, t: compute_metrics(y, s, t)[1],
                                threshold=best_thresh)
    spec_ci = bootstrap_metric_ci(train_labels, train_avg_preds,
                                lambda y, s, t: compute_metrics(y, s, t)[2],
                                threshold=best_thresh)
    ppv_ci = bootstrap_metric_ci(train_labels, train_avg_preds,
                                lambda y, s, t: compute_metrics(y, s, t)[3],
                                threshold=best_thresh)
    npv_ci = bootstrap_metric_ci(train_labels, train_avg_preds,
                                lambda y, s, t: compute_metrics(y, s, t)[4],
                                threshold=best_thresh)
    f1_ci = bootstrap_metric_ci(train_labels, train_avg_preds,
                                lambda y, s, t: compute_metrics(y, s, t)[5],
                                threshold=best_thresh)
    bas_ci = bootstrap_metric_ci(train_labels, train_avg_preds,
                                lambda y, s, t: compute_metrics(y, s, t)[6],
                                threshold=best_thresh)

    acc_str = f"{acc:.3f} [{acc_ci[0]:.3f},{acc_ci[1]:.3f}]"
    sens_str = f"{sens:.3f} [{sens_ci[0]:.3f},{sens_ci[1]:.3f}]"
    spec_str = f"{spec:.3f} [{spec_ci[0]:.3f},{spec_ci[1]:.3f}]"
    ppv_str = f"{ppv:.3f} [{ppv_ci[0]:.3f},{ppv_ci[1]:.3f}]"
    npv_str = f"{npv:.3f} [{npv_ci[0]:.3f},{npv_ci[1]:.3f}]"
    f1_str = f"{f1:.3f} [{f1_ci[0]:.3f},{f1_ci[1]:.3f}]"
    auc_str = f"{train_auc:.3f} [{train_ci_low:.3f},{train_ci_up:.3f}]"
    bas_str = f"{bas:.3f} [{bas_ci[0]:.3f},{bas_ci[1]:.3f}]"

    train_metrics_dict = {
        'Threshold': [best_thresh],
        'Accuracy': [acc_str],
        'Sensitivity': [sens_str],
        'Specificity': [spec_str],
        'PPV': [ppv_str],
        'NPV': [npv_str],
        'F1': [f1_str],
        'AUC': [auc_str],
        'Balance_Accuracy_score':[bas_str]
    }

    train_metrics_df = pd.DataFrame(train_metrics_dict)
    train_metrics_df.to_csv(opj(save_path, "train_metrics.csv"), index=False)

def brier_score_ci(y_true, y_prob, n_bootstraps=1000, seed=42):
    rng = np.random.RandomState(seed)
    brier_scores = []

    for i in range(n_bootstraps):
        idx = rng.randint(0, len(y_true), len(y_true))
        if len(np.unique(y_true[idx])) < 2:
            continue
        bs = brier_score_loss(y_true[idx], y_prob[idx])
        brier_scores.append(bs)

    brier_scores = np.array(brier_scores)
    bs_mean = brier_score_loss(y_true, y_prob)
    ci_lower = np.percentile(brier_scores, 2.5)
    ci_upper = np.percentile(brier_scores, 97.5)

    return bs_mean, (ci_lower, ci_upper)

def plot_test_auc_without_label(X_test,y_test,test_avg_proba,save_path):
    test_fpr, test_tpr, _ = roc_curve(y_test, test_avg_proba)
    path = opj(weight_result_path,"ensemble_model")    
    model_pipelines = joblib.load(opj(path,'model_pipelines_all.joblib'))

    imp = joblib.load(opj(path,'imputer_median.pkl'))
    X_test_imputed = pd.DataFrame(
        imp.transform(X_test),
        columns=X_test.columns,
        index=X_test.index
    )
    # 归一化分别处理
    scaler = joblib.load(opj(path,'scaler_standard.pkl'))
    X_test_scalered = pd.DataFrame(
        scaler.transform(X_test_imputed),
        columns=X_test.columns,
        index=X_test.index
    )
    
    plt.figure(figsize=(10, 8))
    for name in model_pipelines.keys():
        X_process = X_test_imputed
        if name in need_standard_set:
            X_process = X_test_scalered
        # 多个模型pipeline的预测平均
        proba_list = []
        for mdl in model_pipelines[name]:
            proba_list.append(mdl.predict_proba(X_process)[:, 1])
        avg_proba = np.mean(proba_list, axis=0)


        # 集成的预测平均
        fpr, tpr, _ = roc_curve(y_test, avg_proba)
        roc_auc = auc(fpr, tpr)

        plt.plot(fpr, tpr)


    plt.plot(test_fpr, test_tpr,  color="black", linewidth=2)
    plt.plot([0, 1], [0, 1], "--", color="grey")
    # 去除所有视觉元素
    plt.axis('off')                # 隐藏坐标轴
    plt.grid(False)                # 隐藏网格
    plt.title("")                  # 不显示标题

    # 移除图例（防止小框）
    legend = plt.gca().get_legend()
    if legend:
        legend.remove()

    # 移除边框线
    for spine in plt.gca().spines.values():
        spine.set_visible(False)
    plt.savefig(opj(save_path,f"roc_test_without_label.pdf"))

def plot_test_auc(X_test,y_test,test_avg_proba,save_path):
    test_fpr, test_tpr, _ = roc_curve(y_test, test_avg_proba)
    test_auc = auc(test_fpr, test_tpr)
    path = opj(weight_result_path,"ensemble_model")    
    model_pipelines = joblib.load(opj(path,'model_pipelines_all.joblib'))

    imp = joblib.load(opj(path,'imputer_median.pkl'))
    X_test_imputed = pd.DataFrame(
        imp.transform(X_test),
        columns=X_test.columns,
        index=X_test.index
    )
    # 归一化分别处理
    scaler = joblib.load(opj(path,'scaler_standard.pkl'))
    X_test_scalered = pd.DataFrame(
        scaler.transform(X_test_imputed),
        columns=X_test.columns,
        index=X_test.index
    )
    
    plt.figure(figsize=(10, 8))
    for name in model_pipelines.keys():
        X_process = X_test_imputed
        if name in need_standard_set:
            X_process = X_test_scalered
        # 多个模型pipeline的预测平均
        proba_list = []
        for mdl in model_pipelines[name]:
            proba_list.append(mdl.predict_proba(X_process)[:, 1])
        avg_proba = np.mean(proba_list, axis=0)


        # 集成的预测平均
        fpr, tpr, _ = roc_curve(y_test, avg_proba)
        roc_auc = auc(fpr, tpr)
        ci_low, ci_up = bootstrap_auc_ci(y_test.values, avg_proba)

        plt.plot(fpr, tpr, label=f"{name.replace('Logistic','Logistic Regression').replace('MLP','Multilayer Perceptron').replace('KNN','K-Nearest Neighbors').replace('AdaBoost','Adaptive Boosting').replace('CatBoost','Categorical Boosting')}\n(AUC = {roc_auc:.3f} [95% CI: {ci_low:.3f},{ci_up:.3f}])")


    test_ci_low, test_ci_up = bootstrap_auc_ci(y_test.values, test_avg_proba)
    plt.plot(test_fpr, test_tpr,  color="black", linewidth=2,
            label=f"Ensemble Model\n(AUC = {test_auc:.3f} [95% CI: {test_ci_low:.3f},{test_ci_up:.3f}])")
    leg = plt.legend(loc="lower right", fontsize=18)
    for text in leg.get_texts():
        if "Ensemble Model" in text.get_text():
            text.set_fontweight('bold')
    plt.gca().set_aspect('equal', adjustable='box')

    # 设置x/y范围确保对角线完整
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.plot([0, 1], [0, 1], "--", color="grey")
    plt.xlabel("False Positive Rate", fontsize=20,fontweight='bold')
    plt.ylabel("True Positive Rate", fontsize=20,fontweight='bold')
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    title = f'Internal Validation Cohort (N = {len(y_test)})' if current_data_set == 'BCNB' else f'External Validation Cohort (N = {len(y_test)})'
    plt.title(title, fontsize=22,fontweight='bold')
    plt.savefig(opj(save_path,f"roc_test.pdf"))


    acc, sens, spec, ppv, npv, f1,bas = compute_metrics(y_test.values, test_avg_proba, best_threshold_by_youden)
    
    acc_ci = bootstrap_metric_ci(y_test.values, test_avg_proba,
                                lambda y, s, t: compute_metrics(y, s, t)[0],
                                threshold=best_threshold_by_youden)
    sens_ci = bootstrap_metric_ci(y_test.values, test_avg_proba,
                                lambda y, s, t: compute_metrics(y, s, t)[1],
                                threshold=best_threshold_by_youden)
    spec_ci = bootstrap_metric_ci(y_test.values, test_avg_proba,
                                lambda y, s, t: compute_metrics(y, s, t)[2],
                                threshold=best_threshold_by_youden)
    ppv_ci = bootstrap_metric_ci(y_test.values, test_avg_proba,
                                lambda y, s, t: compute_metrics(y, s, t)[3],
                                threshold=best_threshold_by_youden)
    npv_ci = bootstrap_metric_ci(y_test.values, test_avg_proba,
                                lambda y, s, t: compute_metrics(y, s, t)[4],
                                threshold=best_threshold_by_youden)
    f1_ci = bootstrap_metric_ci(y_test.values, test_avg_proba,
                                lambda y, s, t: compute_metrics(y, s, t)[5],
                                threshold=best_threshold_by_youden)
    bas_ci = bootstrap_metric_ci(y_test.values, test_avg_proba,
                                    lambda y, s, t: compute_metrics(y, s, t)[6],
                                    threshold=best_threshold_by_youden)
    acc_str = f"{acc:.3f} [{acc_ci[0]:.3f},{acc_ci[1]:.3f}]"
    sens_str = f"{sens:.3f} [{sens_ci[0]:.3f},{sens_ci[1]:.3f}]"
    spec_str = f"{spec:.3f} [{spec_ci[0]:.3f},{spec_ci[1]:.3f}]"
    ppv_str = f"{ppv:.3f} [{ppv_ci[0]:.3f},{ppv_ci[1]:.3f}]"
    npv_str = f"{npv:.3f} [{npv_ci[0]:.3f},{npv_ci[1]:.3f}]"
    f1_str = f"{f1:.3f} [{f1_ci[0]:.3f},{f1_ci[1]:.3f}]"
    auc_str = f"{test_auc:.3f} [{test_ci_low:.3f},{test_ci_up:.3f}]"
    bas_str = f"{bas:.3f} [{bas_ci[0]:.3f},{bas_ci[1]:.3f}]"

    # 保存为 DataFrame
    test_metrics_dict = {
        'Threshold': [best_threshold_by_youden],
        'Accuracy': [acc_str],
        'Sensitivity': [sens_str],
        'Specificity': [spec_str],
        'PPV': [ppv_str],
        'NPV': [npv_str],
        'F1': [f1_str],
        'AUC': [auc_str],
        'Balance_Accuracy_score':[bas_str]
    }

    metrics_df = pd.DataFrame(test_metrics_dict)
    metrics_df.to_csv(opj(save_path, "test_metrics.csv"), index=False)


def plot_model_prob_distribution(y_test,test_avg_proba,save_path):
    df_plot = pd.DataFrame({
        "Predicted Probability": test_avg_proba,
        "Status": ["Non-ALNM" if y==0 else "ALNM" for y in y_test]
    })
    import seaborn as sns
    # fig, ax = plt.subplots(figsize=(6, 5))
    # sns.violinplot(
    #     x="Status", 
    #     y="Predicted Probability", 
    #     data=df_plot,
    #     inner="box",   # 在小提琴里面加boxplot
    #     cut=0,         # 限制不外延
    #     ax=ax
    # )

    # ax.set_title(f"Internal Validation Cohort ")
    # ax.set_xlabel("")
    # ax.set_ylabel("Predicted Probability")
    # ax.grid(True, axis="y", linestyle="--", alpha=0.7)

    # fig.tight_layout()
    # fig.savefig(opj(save_path, f"probability_violin.pdf"))
    # plt.close(fig)
    
    
    from statsmodels.distributions.empirical_distribution import ECDF
    plt.subplots(figsize=(10,8))
    for status, group in df_plot.groupby("Status"):
        ecdf = ECDF(group["Predicted Probability"])
        plt.plot(ecdf.x, ecdf.y, label=status,linewidth=3)
    plt.xlabel("Predicted Probability",fontsize=20,fontweight='bold')
    plt.ylabel("Cumulative Probability",fontsize=20,fontweight='bold')
    x_min = 0  # 或 df_plot["Predicted Probability"].min()
    x_max = 1  # 或 df_plot["Predicted Probability"].max()
    plt.xlim(x_min, x_max)
    plt.xticks(np.arange(x_min, x_max+0.01, 0.2), fontsize=16)  # 以0.2递增
    plt.yticks(fontsize=16)
    plt.axvline(best_threshold_by_youden, color="black", linestyle="--", label=f"Threshold={best_threshold_by_youden:.3f}",linewidth=3)
    plt.legend(fontsize=20)
    # plt.grid(True, linestyle="--", alpha=0.7)
    plt.grid(False)
    plt.savefig(opj(save_path, f"cdf.pdf"))

def find_useful_range(df):
    """
    找到模型曲线高于 Treat all 和 Treat none 的区间
    """
    mask = (df["net_benefit_model"] > df["net_benefit_all"]) & \
           (df["net_benefit_model"] > df["net_benefit_none"])

    if not mask.any():
        return None

    # 找连续区间
    useful_thresholds = df["threshold"][mask]
    return useful_thresholds.min(), useful_thresholds.max()

def plot_dca(y_test,test_avg_proba,save_path):
    # 初始化图像和结果容器
    plt.figure(figsize=(7, 7))
    plot_thresholds = np.linspace(0.01, 0.99, 100)
    n = len(y_test)
    prevalence = sum(y_test) / n  # 样本中阳性比例

    net_benefit_model = []
    net_benefit_all = []
    net_benefit_none = []

    for pt in plot_thresholds:
        y_pred = (test_avg_proba >= pt).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
        net_benefit = (tp / n) - (fp / n) * (pt / (1 - pt))
        net_benefit_model.append(net_benefit)
        net_benefit_all.append(prevalence - (1 - prevalence) * (pt / (1 - pt)))
        net_benefit_none.append(0)
    # 绘制当前模型的 DCA 曲线
    plt.plot(plot_thresholds, net_benefit_model,label="Ensemble Model",linewidth=3)
    # 添加 treat all 和 treat none 的曲线（只绘一次）
    plt.plot(plot_thresholds, net_benefit_all, linestyle='--', color='red', label='Treat All',linewidth=3)
    plt.plot(plot_thresholds, net_benefit_none, linestyle='--', color='black', label='Treat None',linewidth=3)
    plt.ylim(-0.1, 0.4)
    plt.xticks(fontsize=16)  # x轴刻度值字体大小
    plt.yticks(fontsize=16)  # y轴刻度值字体大小

    plt.xlim(0, 1)
    plt.xlabel('Threshold Probability',fontsize=18,fontweight='bold')
    plt.ylabel('Net Benefit',fontsize=18,fontweight='bold')
    plt.legend(fontsize=20, frameon=False)
    plt.grid(False)

    # 保存 DCA 图
    dca_plot_path = opj(save_path, 'dca.pdf')
    plt.savefig(dca_plot_path, dpi=300, bbox_inches='tight')
    plt.close()
    return pd.DataFrame({
        "threshold": plot_thresholds,
        "net_benefit_model": net_benefit_model,
        "net_benefit_all": net_benefit_all,
        "net_benefit_none": net_benefit_none
    })

def plot_dca_clean(y_test,test_avg_proba,save_path):
    plt.figure(figsize=(7, 7))
    plot_thresholds = np.linspace(0.01, 0.99, 100)
    n = len(y_test)
    prevalence = sum(y_test) / n

    net_benefit_model, net_benefit_all, net_benefit_none = [], [], []

    for pt in plot_thresholds:
        y_pred = (test_avg_proba >= pt).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
        net_benefit_model.append((tp / n) - (fp / n) * (pt / (1 - pt)))
        net_benefit_all.append(prevalence - (1 - prevalence) * (pt / (1 - pt)))
        net_benefit_none.append(0)

    # 绘制三条曲线
    plt.plot(plot_thresholds, net_benefit_model, color=(75/255, 116/255, 178/255), linewidth=3)
    plt.plot(plot_thresholds, net_benefit_all, color='red', linestyle='--', linewidth=2)
    plt.plot(plot_thresholds, net_benefit_none, color='black', linestyle='--', linewidth=2)

    # 去除所有边框、坐标轴、背景
    plt.ylim(-0.1, 0.4)
    plt.xlim(0, 1)
    plt.axis('off')
    plt.grid(False)
    plt.box(False)
    plt.tight_layout(pad=0)

    # 保存为干净的 PDF
    dca_plot_path = opj(save_path, 'dca_clean.pdf')
    plt.savefig(dca_plot_path, dpi=300, bbox_inches='tight', transparent=True)
    plt.close()

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
def plot_confusion_matrix(y_test,test_avg_proba,save_path):

    y_pred = (test_avg_proba >= best_threshold_by_youden).astype(int)
    
    # 计算混淆矩阵
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    print(sensitivity,spec)
    # 绘制
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Non-ALNM", "ALNM"])
    fig, ax = plt.subplots(figsize=(10, 8))
    disp.plot(cmap=plt.cm.Blues, values_format="d", ax=ax, colorbar=False)
    plt.rcParams.update({'font.family': 'Times New Roman'})  # 使用 Times New Roman 字体
    ax.set_xlabel("Predicted Label", fontsize=20, fontweight='bold')
    ax.set_ylabel("True Label", fontsize=20, fontweight='bold')
    # ax.set_title(f"Confusion Matrix (Threshold={best_threshold_by_youden:.3f})",
    #             fontsize=18, fontweight='bold')
    plt.yticks(rotation=90,va='center')  
    # 修改坐标轴刻度字体大小
    ax.tick_params(axis='both', labelsize=20)

    # 修改矩阵中数字的字体大小
    for text in disp.text_.ravel():
        text.set_fontsize(35)
        text.set_fontweight('bold')

    cm_plot_path = opj(save_path, 'confusion_matrix.pdf')
    plt.savefig(cm_plot_path, dpi=300, bbox_inches="tight")
   


def plot_calibration_curve(y_test,test_avg_proba,save_path):
    from sklearn.calibration import calibration_curve

    # 新建一张图用于绘制校准曲线
    fig_cal, ax_cal = plt.subplots(figsize=(8, 8))

    # 使用 sklearn 的 calibration_curve 计算校准点
    prob_true, prob_pred = calibration_curve(y_test, test_avg_proba, n_bins=10, strategy='uniform')
    bs, (bs_lower, bs_upper) = brier_score_ci(y_test.values, test_avg_proba)

    # 绘制当前模型的校准曲线
    ax_cal.plot(prob_pred, prob_true, marker='o',
            label=f"Ensemble Model\n(Brier = {bs:.3f} [95% CI: {bs_lower:.3f},{bs_upper:.3f}])")

    # 添加参考线（完美校准线）
    ax_cal.plot([0, 1], [0, 1], linestyle='--', color='gray', label='Perfect Calibration')

    # 图像美化
    ax_cal.set_xlabel("Predicted Probability", fontsize=20,fontweight='bold')
    ax_cal.set_ylabel("True Fraction of Positives", fontsize=20,fontweight='bold')
    ax_cal.legend(loc="lower right",fontsize=18)
    ax_cal.grid(True)
    plt.grid(False)
    # 保存图像
    calibration_plot_path = opj(save_path, 'calibration_curve.pdf')
    fig_cal.savefig(calibration_plot_path, dpi=300, bbox_inches='tight')
    plt.close(fig_cal)



def main():
    md(final_result_path)
    # 准备数据
    data = pd.read_csv(signature_score_csv_path)
    ensemble_model = joblib.load(opj(ensemble_model_weight_path,'model.joblib'))
    if current_data_set == 'BCNB':
        dp = DataSplitUtil(split_random_state_list[0])
        _, test_df = dp.get_train_test_df(data)

        y_test = test_df[target_column]
        X_test = test_df.drop(columns=exclude_columns)

        test_avg_proba = ensemble_model.predict_proba_by_dif(X_test)[:, 1]
        save_path = opj(final_result_path,current_data_set)
        md(save_path)
        df_pred = pd.DataFrame({
            'Patient_ID': test_df['Patient_ID'].values,
            'true_label': y_test.values,
            'pred_prob': test_avg_proba
        })
        df_pred.to_csv(opj(save_path,'pred.csv'), index=False)
        save_path = opj(final_result_path,current_data_set)
        md(save_path)
        plot_train_auc(save_path)
        plot_test_auc_without_label(X_test,y_test,test_avg_proba,save_path)
        plot_test_auc(X_test,y_test,test_avg_proba,save_path)
        plot_model_prob_distribution(y_test,test_avg_proba,save_path)
        plot_dca_clean(y_test,test_avg_proba,save_path)
        print(">> 模型优于 Treat All 和 Treat None 的区间：", find_useful_range(plot_dca(y_test,test_avg_proba,save_path)))
        plot_calibration_curve(y_test,test_avg_proba,save_path)
        plot_confusion_matrix(y_test,test_avg_proba,save_path)
    else:
        y_test = data[target_column]
        X_test = data.drop(columns=exclude_columns)
        test_avg_proba = ensemble_model.predict_proba_by_dif(X_test)[:, 1]
        save_path = opj(final_result_path,current_data_set)
        md(save_path)
        df_pred = pd.DataFrame({
            'Patient_ID': data['Patient_ID'].values,
            'true_label': y_test.values,
            'pred_prob': test_avg_proba
        })
        df_pred.to_csv(opj(save_path,'pred.csv'), index=False)
        save_path = opj(final_result_path,current_data_set)
        md(save_path)
        plot_test_auc(X_test,y_test,test_avg_proba,save_path)
        plot_model_prob_distribution(y_test,test_avg_proba,save_path)
        print(">> 模型优于 Treat All 和 Treat None 的区间：", find_useful_range(plot_dca(y_test,test_avg_proba,save_path)))
        plot_calibration_curve(y_test,test_avg_proba,save_path)
        plot_confusion_matrix(y_test,test_avg_proba,save_path)


if __name__ == '__main__':
    main()