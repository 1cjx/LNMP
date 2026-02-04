from utils.utils import *
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from config.config import *
from utils.data_split import *

plt.rcParams['font.family'] = 'Times New Roman'   # 全局字体
plt.rcParams['axes.unicode_minus'] = False        # 避免负号显示为方块
# 临床的不必要侵入性手术

clinic_data = pd.read_csv('/home/data/cjx/LNMP/data/original_data/BCNB/Clinic/patient-clinical-data.csv')
dp = DataSplitUtil(split_random_state=split_random_state_list[0])
clinic_train_df,clinic_test_df = dp.get_train_test_df(clinic_data)
ql_clinic_data = pd.read_csv('/home/data/cjx/LNMP/data/original_data/QL/Clinic/used_clinical_data.csv')[clinic_test_df.columns.difference(['Histological grading', 'Number of lymph node metastases','HER2 Expression'])]
# 补充QL数据集到test_df
clinic_test_df = pd.concat([clinic_test_df, ql_clinic_data], axis=0)
clinic_test_df["ALN status simplified"] = clinic_test_df["ALN status"].replace({
    "N+(1-2)": "N+",
    "N+(>2)": "N+"
})
count_table = pd.crosstab(clinic_test_df["Surgical"], clinic_test_df["ALN status simplified"])

# 占比
prop_table = pd.crosstab(clinic_test_df["Surgical"], clinic_test_df["ALN status simplified"], normalize="index")

# 合并展示
result = count_table.astype(str) + " (" + (prop_table*100).round(1).astype(str) + "%)"
print(result)




# 模型的临床效益
best_threshold_by_youden = 0.43608559384336765

bcnb_prev = pd.read_csv('/home/data/cjx/LNMP/results/final_result/BCNB/pred.csv')
ql_prev = pd.read_csv('/home/data/cjx/LNMP/results/final_result/QL/pred.csv')

prev = pd.concat([bcnb_prev, ql_prev], axis=0)

df = pd.DataFrame({"y_true": prev['true_label'], "y_pred":  (prev['pred_prob'] >= best_threshold_by_youden).astype(int)})

# 总体预测统计
summary = df["y_pred"].value_counts().rename_axis("Predicted").reset_index(name="Count")
summary["Proportion"] = (summary["Count"] / summary["Count"].sum() * 100).round(2).astype(str) + "%"

# 真实标签分布
cross = df.groupby("y_pred")["y_true"].value_counts().unstack(fill_value=0)
cross.columns = ["Actual_N0", "Actual_N+"]

# 合并
final = summary.merge(cross, left_on="Predicted", right_index=True)

# 加上比例
final["Actual_N0_%"] = (final["Actual_N0"] / final["Count"] * 100).round(2).astype(str) + "%"
final["Actual_N+_%"] = (final["Actual_N+"] / final["Count"] * 100).round(2).astype(str) + "%"

print(final)

n = 448


import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
# 你指定的柱状图高度 (0~1之间)
values = [0.616, 0.176]  
labels = ['Invasive Surgery', 'iTME-ALN']  # 每根柱子的标签
percentages = [v * 100 for v in values]

plt.figure(figsize=(8, 8))

# 手动设置 X 轴位置，让两根柱子靠近
x = np.array([0.4, 0.6])  # 改变两根柱子的位置，使间距缩小
plt.bar(x, percentages, color=[(75/255, 116/255, 178/255),
                               (219/255, 49/255, 36/255)], width=0.1)

# 标注数值
for xi, p in zip(x, percentages):
    plt.text(xi, p + 0.5, f"{p:.1f}%({int(round(p * 0.01 * n))})",
             ha='center', va='bottom', fontsize=28)

plt.ylim(0, 80)
plt.xlim(0.3, 0.7)
plt.xticks(x, labels, fontsize=28)
plt.tick_params(axis='x', which='major', pad=10)  # 调整与x轴的距离
plt.yticks([0,20, 40, 60, 80], ['0%','20%', '40%', '60%', '80%'],fontsize=28)
plt.title("Rate of unneccessary invasive surgery", fontsize=30, fontweight='bold', pad=10,loc='center')
plt.tight_layout()
md(clinic_benefit_result_path)

plt.savefig(opj(clinic_benefit_result_path,'Rate of unneccessary invasive surgery.pdf'))
plt.close()



values = [0.384, 0.719]  
labels = ['Invasive Surgery', 'iTME-ALN']
percentages = [v * 100 for v in values]


plt.figure(figsize=(8, 8))

# 手动设置 X 轴位置，让两根柱子靠近
x = np.array([0.4, 0.6])  # 改变两根柱子的位置，使间距缩小
plt.bar(x, percentages, color=[(75/255, 116/255, 178/255),
                               (219/255, 49/255, 36/255)], width=0.1)

# 标注数值
for xi, p in zip(x, percentages):
    plt.text(xi, p + 0.5, f"{p:.1f}%({int(round(p * 0.01 * n))})",
             ha='center', va='bottom', fontsize=28)

plt.ylim(0, 80)
plt.xlim(0.3, 0.7)
plt.xticks(x, labels, fontsize=28)
plt.tick_params(axis='x', which='major', pad=10)  # 调整与x轴的距离
plt.yticks([0,20, 40, 60, 80], ['0%','20%', '40%', '60%', '80%'],fontsize=28)
plt.title("Rate of benefit", fontsize=30, fontweight='bold', pad=10,loc='center')
plt.tight_layout()
md(clinic_benefit_result_path)

plt.savefig(opj(clinic_benefit_result_path, 'Rate of benefit.pdf'))
plt.close()