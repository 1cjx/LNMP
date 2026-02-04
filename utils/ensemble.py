# ensemble.py

import numpy as np
from config.config import *
import joblib
import pandas as pd
class AverageEnsemble:
    """
    最简单的“概率平均”集成：
    pipelines: list of 已 fit 好的 Pipeline，每个 pipeline 必须有 predict_proba() 方法。
    threshold: 二分类阈值，默认 0.5，predict() 直接根据 avg_prob >= threshold 判正类。
    """
    def __init__(self, pipelines):
        if len(pipelines) == 0:
            raise ValueError("pipelines 列表不能为空")
        self.pipelines = pipelines
        path = opj(weight_result_path,"ensemble_model")    
        self.imp = joblib.load(opj(path,'imputer_median.pkl'))
        self.scaler = joblib.load(opj(path,'scaler_standard.pkl'))

    def predict_proba(self, X):
        probas = []
        for mdl in self.pipelines:
            p_i = mdl.predict_proba(X)[:, 1].reshape(-1, 1)
            probas.append(p_i)
        probas_mat = np.hstack(probas)
        avg_pos = np.mean(probas_mat, axis=1)
        avg_neg = 1.0 - avg_pos
        return np.vstack([avg_neg, avg_pos]).T


    def predict_proba_by_dif(self,X_test):
        X_test_imputed = pd.DataFrame(
            self.imp.transform(X_test),
            columns=X_test.columns,
            index=X_test.index
        )
        # 归一化分别处理
        X_test_scalered = pd.DataFrame(
            self.scaler.transform(X_test_imputed),
            columns=X_test.columns,
            index=X_test.index
        )
        proba_list = []
        for name in self.pipelines.keys():
            X_process = X_test_imputed
            if name in need_standard_set:
                X_process = X_test_scalered
            # 多个模型pipeline的预测平均
            for mdl in self.pipelines[name]:
                proba_list.append(mdl.predict_proba(X_process)[:, 1].reshape(-1, 1))
        probas_mat = np.hstack(proba_list)
        avg_pos = np.mean(probas_mat, axis=1)
        avg_neg = 1.0 - avg_pos
        return np.vstack([avg_neg, avg_pos]).T
    



class WeightedAverageEnsemble:
    """
    AUC 加权平均集成：
    - pipelines: dict {model_name: list_of_fitted_models}
    - weights: dict {model_name: weight_value (如AUC或标准化后的权重)}
    """
    def __init__(self, pipelines, weights=None):
        if len(pipelines) == 0:
            raise ValueError("pipelines 列表不能为空")
        self.pipelines = pipelines

        # 权重处理：若未传入，则默认等权重
        if weights is None:
            self.weights = {k: 1.0 for k in pipelines.keys()}
        else:
            # 标准化权重（保证总和为1）
            total = np.sum(list(weights.values()))
            self.weights = {k: v / total for k, v in weights.items()}

        path = opj(weight_result_path, "ensemble_model")
        self.imp = joblib.load(opj(path, "imputer_median.pkl"))
        self.scaler = joblib.load(opj(path, "scaler_standard.pkl"))

    def predict_proba_by_dif(self, X_test):
        X_test_imputed = pd.DataFrame(
            self.imp.transform(X_test),
            columns=X_test.columns,
            index=X_test.index
        )

        X_test_scaled = pd.DataFrame(
            self.scaler.transform(X_test_imputed),
            columns=X_test.columns,
            index=X_test.index
        )

        weighted_proba = np.zeros((len(X_test), 1))
        total_weight = 0.0

        for name, model_list in self.pipelines.items():
            X_process = X_test_imputed
            if name in need_standard_set:
                X_process = X_test_scaled

            # 当前模型组所有子模型预测的平均概率
            model_probs = []
            for mdl in model_list:
                model_probs.append(mdl.predict_proba(X_process)[:, 1].reshape(-1, 1))
            model_mean_prob = np.mean(np.hstack(model_probs), axis=1, keepdims=True)

            # 加权求和
            w = self.weights.get(name, 0)
            weighted_proba += w * model_mean_prob
            total_weight += w

        # 正负类概率
        avg_pos = weighted_proba[:, 0] / total_weight
        avg_neg = 1.0 - avg_pos
        return np.vstack([avg_neg, avg_pos]).T
