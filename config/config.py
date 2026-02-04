import os
import platform
from itertools import product
def opj(*args):
    return os.path.join(*args)

# # 当前工作目录
# cwd = os.getcwd()
# 拼接出 Version4 目录的路径
linux_path = '/home/data/cjx/LNMP'
win_path = 'D:\CJX\PyTorch\LNMP'
base_path = win_path if platform.system() == 'Windows' else linux_path


data_type_list = ['CollagenFeatureSummary','RegionFeatureSummary','RoiFeatureSummary']
data_to_solve_list = ['Collagen','Region','Roi','total']
metric_type_list = ['_Means','_Stds']

# 结果保存path
result_path =  opj(base_path,'results')
regression_result_path = opj(result_path,'regression')
clinic_analysis_result_path = opj(result_path,'clinic_analysis')
final_model_select_result_path = opj(result_path,'final_model_select')
subgroup_analysis_result_path = opj(result_path,'subgroup_analysis')
final_model_ensemble_result_path = opj(result_path,'final_model_ensemble')
final_result_path = opj(result_path,'final_result')
shap_result_path = opj(result_path,'shap')
signature_construction_model_visulation_result_path = opj(result_path,'signature_construction_model_visualization')
signature_analysis_result_path = opj(result_path,'signature_analysis')
clinic_benefit_result_path = opj(result_path,'clinic_benefit')
three_classfier_result_path = opj(result_path,'three_classfier')

weight_result_path = opj(result_path,'weight')
signature_model_weight_path = opj(weight_result_path,'signature_model')
ensemble_model_weight_path = opj(weight_result_path,'ensemble_model')

target_column = 'ALN status'
exclude_columns = ['Patient_ID',target_column]



divide_result_path = opj(result_path,'divide-end')
feature_select_path = opj(base_path,'data','feature_extract')
split_patient_path = opj(base_path,'data','split_patient_ids')


lasso_feature_path = opj(feature_select_path,'lasso_feature')
rf_feature_path = opj(feature_select_path,'rf_feature')
fs_feature_path = opj(feature_select_path,'fs_feature')
mrmr_feature_path = opj(feature_select_path,'mrmr_feature')
rfe_feature_path = opj(feature_select_path,'rfe_feature')

feature_path_map = {
    'lasso': lasso_feature_path,
    'rf': rf_feature_path,
    'fs': fs_feature_path,
    'mrmr': mrmr_feature_path,
    'rfe': rfe_feature_path
}

need_standard_set = {'Logistic','SVM','MLP','KNN'}

current_data_set = 'BCNB'
# current_data_set = 'QL'
signature_score_path = opj(base_path,'data','signature')
signature_score_csv_path = opj(signature_score_path,f'{current_data_set}_signature_score.csv')

merge_data_path =  opj(base_path,'data','merge_data',current_data_set)

clinic_path = opj(base_path,'data','original_data',current_data_set,'Clinic')
clinic_data_path = opj(clinic_path,'clinic_data.csv')
patient_original_data_path = opj(clinic_path,'patient-clinical-data.csv')
feature_select_method = ['lasso']
# feature_select_method = ['lasso','rf']
# feature_select_method = ['lasso','rf','fs','mrmr','rfe']
# classifier = ['rf', 'gbm', 'nn', 'xgb', 'knn', 'ada',  'cat','logic','svm']
classifier = ['logic']
# classifier = ['logic','svm']
combinations = list(product(feature_select_method, classifier))




