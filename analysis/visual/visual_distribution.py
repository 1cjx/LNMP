
import pandas as pd 
from utils.utils import *
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
feature_list = ['Nuclei','Collagen']
p = '/home/data/cjx/LNMP/Mutils/output/HiPS'
path_list = [opj(p,'BCNB','cTMEfeats')]

highlight_rois = [
    "656_roi-3713_left-11933_top-21272_right-12451_bottom-21790",
    "711_roi-209_left-4669_top-5188_right-5187_bottom-5706"
]


test_ids = pd.read_csv(opj(split_patient_path,str(split_random_state_list[0]),'test.csv'),  header=None).iloc[:, 0].tolist()

for feature in feature_list:
    # df_BCNB_list = []
    # df_QL_list = []
    # for path in [opj(p,'BCNB','cTMEfeats')]:
    #     dir_path = opj(path,f'perROI{feature}Distribution')
    #     csv_files = [os.path.join(dir_path, f) for f in os.listdir(dir_path) if f.endswith('.csv') and int(f.split('.')[0]) in test_ids]
    #     for file in csv_files:
    #         df = pd.read_csv(file)
    #         df_BCNB_list.append(df)
    # df_BCNB = pd.concat(df_BCNB_list)


    # for path in [opj(p,'QL','hj'),opj(p,'QL','gz')]:
    #     dir_path = opj(path,f'perROI{feature}Distribution')
    #     csv_files = [os.path.join(dir_path, f) for f in os.listdir(dir_path) if f.endswith('.csv')]
    #     for file in csv_files:
    #         df = pd.read_csv(file)
    #         df_QL_list.append(df)
    # df_list = df_BCNB_list + df_QL_list
    # # 合并所有文件
    # final_df = pd.concat(df_list, ignore_index=True)
    # x = final_df[f'{feature}_score'].dropna()

    # df_QL = pd.concat(df_QL_list)
    df_BCNB = pd.read_csv('/home/data/cjx/LNMP/data/signature/BCNB_signature_score.csv')
    
    # final_df = pd.concat([df_BCNB, df_QL], axis=0, ignore_index=True)
    final_df = df_BCNB
    x = final_df[feature].dropna()
    # lower, upper = x.quantile(0.04), x.quantile(1)
    # x_95 = x[(x >= lower) & (x <= upper)]
    plt.figure(figsize=(8, 6))

    # 绘制直方图 + 密度曲线
    sns_kde = sns.kdeplot(x, color='black', linewidth=2, alpha=0.8)




    
    x_kde, y_kde = sns_kde.lines[0].get_data()  # 提取曲线数据
    # 标题和标签
    plt.xlabel(f'{feature}_signature', fontsize=12)
    plt.ylabel('Density (%)', fontsize=12)
    # for roi in highlight_rois:
    #     val = final_df.loc[final_df["Unnamed: 0"] == roi, f"{feature}_score"].values
    #     if len(val) > 0:
    #         x = val[0]
    #         # 找到离 x 最近的曲线点
    #         idx = np.argmin(np.abs(x_kde - x))
    #         y = y_kde[idx]

    #         plt.scatter(x, y, color="red", s=60, zorder=5)
    #         # plt.text(x, y + max(y_kde)*0.02, roi.split("_")[1], rotation=45,
    #         #         fontsize=8, color="red", ha="left")
    #     plt.grid(alpha=0.3)
    sns.despine(top=True, right=True)
    plt.grid(False)  # 不要背景网格
    plt.tight_layout()
    plt.savefig(f'{feature}_distribution.pdf')