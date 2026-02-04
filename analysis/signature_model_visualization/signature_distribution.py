from utils.utils import *
from config.config import *
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os
import re


def feature_type(feat):
    """提取特征类型（mean / std）"""
    between = feat.split("_", 1)[1].split("(", 1)[0]
    if between == "M":
        return "mean"
    elif between == "S":
        return "std"
    return None


def compute_signature_from_roi(roi_df, coef_dict, feature_source):
    """
    对单个ROI（单行特征）计算signature值
    roi_df: 每行一个ROI特征
    coef_dict: 特征名 -> 系数
    feature_source: 'Collagen' 或 'Roi'
    """
    roi_score_list = []

    for idx, row in roi_df.iterrows():
        roi_score = 0.0
        for feat, beta in coef_dict.items():
            ftype = feature_type(feat)
            match = re.search(r"\((.*?)\)", feat)
            if not match:
                continue
            raw_feat = match.group(1)

            if raw_feat not in row:
                continue

            x = row[raw_feat]
            if np.isnan(x) or np.isinf(x):
                x = 0

            # 这里不再加权，直接使用ROI级统计特征
            if ftype in ["mean", "std"]:
                roi_score += beta * x

        roi_score_list.append(roi_score)

    result = pd.DataFrame({f"{feature_source.replace('Roi','Nuclei')}_score": roi_score_list}, index=roi_df.index)
    return result


# ==== 主程序 ====

s_list = ['Collagen', 'Roi']
# save_path = opj(base_path, 'Mutils', 'output', 'HiPS', 'BCNB', 'cTMEfeats')
save_path = opj(base_path, 'Mutils', 'output', 'HiPS', 'QL','gz')

for s in s_list:
    print(f"\n=== Processing {s} signatures ===")

    # 读取 LASSO 选择的特征列
    feat_path = opj(lasso_feature_path, str(split_random_state_list[0]),
                    str(selectK_random_state_list[0]), f'{s}.csv')
    columns = pd.read_csv(feat_path).drop(columns=exclude_columns).columns.tolist()

    filename = 'perSlideCollagenFeatures' if s == 'Collagen' else 'perSlideROISummaries'
    roi_save_path = opj(save_path, f"perROI{s.replace('Roi','Nuclei')}Distribution")
    md(roi_save_path)

    temp_path = opj(save_path, filename)
    data_list = [p.replace('.csv', '') for p in ol(temp_path)]
    data_list.sort(key=int)

    # 加载模型系数
    model_path = opj(signature_model_weight_path, s.replace('Roi', 'Nuclei'), 'model.pkl')
    model = joblib.load(model_path).get_model()
    coef = dict(zip(columns, model.coef_[0]))

    # 遍历每个 ROI 文件
    for c in data_list:
        csv_path = opj(temp_path, f'{c}.csv')
        if not os.path.exists(csv_path):
            continue

        roi_level_data = pd.read_csv(csv_path, index_col=0)
        result = compute_signature_from_roi(roi_level_data, coef, s)

        if result is not None and not result.empty:
            result.to_csv(opj(roi_save_path, f'{c}.csv'))

    print(f"→ Finished {s}, results saved in {roi_save_path}")
