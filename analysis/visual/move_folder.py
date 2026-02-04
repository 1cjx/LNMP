import os 
from utils.utils import *
import shutil
import pandas as pd
collagen_non_alnm_list = [81, 133, 140, 142, 162, 204, 208, 265, 275, 295, 303, 311, 355, 382, 397, 423, 447, 452, 467, 474, 487, 488, 505, 508, 513, 530, 541, 548, 550, 557, 608, 609, 628, 650, 676, 679, 683, 688, 702, 713, 736, 738, 754, 757, 764, 775, 792, 804, 806, 850, 851, 863, 887]

collagen_alnm_list = [79, 110, 149, 152, 163, 166, 172, 248, 284, 339, 344, 347, 359, 372, 387, 428, 443, 478, 507, 531, 604, 629, 705, 711, 788, 789, 824, 881]

path = '/home/data/cjx/LNMP/Mutils/output/visual/Collagen'


dst_root = opj(result_path,'visual','Collagen')
md(dst_root)

pred = pd.read_csv('/home/data/cjx/LNMP/results/final_result/BCNB/pred.csv')
pred['pred_label'] = pred['pred_prob'].apply(lambda x: 'ALNM' if x > 0.4291484596852248 else 'Non_ALNM')
pred_dict = dict(zip(pred['Patient_ID'], pred['pred_label']))


for _, patient_id in enumerate(collagen_alnm_list, start=1):
    src_path = os.path.join(path, f'{patient_id}_ALNM')
    if not os.path.exists(src_path):
        print(f'⚠️ 源文件夹不存在: {src_path}')
        continue

    # new_name =  f'{patient_id}_ALNM_{pred_dict[patient_id]}' if patient_id in pred_dict.keys() else f'{patient_id}_ALNM'
    new_name = f'{patient_id}_ALNM'
    dst_path = os.path.join(dst_root, new_name)

    shutil.copytree(src_path, dst_path,dirs_exist_ok=True)



for _, patient_id in enumerate(collagen_non_alnm_list, start=1):
    src_path = os.path.join(path, f'{patient_id}_Non-ALNM')
    if not os.path.exists(src_path):
        print(f'⚠️ 源文件夹不存在: {src_path}')
        continue

    # new_name =  f'{patient_id}_Non-ALNM_{pred_dict[patient_id]}' if patient_id in pred_dict.keys() else f'{patient_id}_Non-ALNM'
    new_name = f'{patient_id}_ALNM'
    dst_path = os.path.join(dst_root, new_name)

    shutil.copytree(src_path, dst_path,dirs_exist_ok=True)










nuclei_non_alnm_list =[5, 22, 44, 54, 57, 81, 90, 150, 155, 159, 167, 175, 181, 185, 189, 201, 203, 208, 227, 237, 242, 265, 271, 275, 289, 290, 303, 305, 332, 353, 377, 379, 446, 465, 493, 513, 532, 552, 557, 609, 654, 665, 678, 702, 736, 738, 761, 806, 851, 863, 887, 903, 904, 908, 915, 1013, 1019]

nuclei_alnm_list = [26, 27, 72, 73, 79, 99, 103, 106, 143, 149, 151, 152, 173, 223, 230, 231, 248,266, 301, 310, 315, 320, 358, 359, 372, 386, 391, 443, 458, 481, 484, 490, 497, 506, 531, 540,542, 553, 606, 622, 625, 629, 637, 685, 699,769, 824, 899, 914, 954, 956, 976, 1044]

path = '/home/data/cjx/LNMP/Mutils/output/visual/Nuclei'


dst_root = opj(result_path,'visual','Nuclei')
md(dst_root)

pred = pd.read_csv('/home/data/cjx/LNMP/results/final_result/BCNB/pred.csv')
pred['pred_label'] = pred['pred_prob'].apply(lambda x: 'ALNM' if x > 0.4291484596852248 else 'Non_ALNM')
pred_dict = dict(zip(pred['Patient_ID'], pred['pred_label']))


for _, patient_id in enumerate(nuclei_alnm_list, start=1):
    src_path = os.path.join(path, f'{patient_id}_ALNM')
    if not os.path.exists(src_path):
        print(f'⚠️ 源文件夹不存在: {src_path}')
        continue

    # new_name =  f'{patient_id}_ALNM_{pred_dict[patient_id]}' if patient_id in pred_dict.keys() else f'{patient_id}_ALNM'
    new_name = f'{patient_id}_ALNM'
    dst_path = os.path.join(dst_root, new_name)

    shutil.copytree(src_path, dst_path,dirs_exist_ok=True)



for _, patient_id in enumerate(nuclei_non_alnm_list, start=1):
    src_path = os.path.join(path, f'{patient_id}_Non-ALNM')
    if not os.path.exists(src_path):
        print(f'⚠️ 源文件夹不存在: {src_path}')
        continue

    # new_name =  f'{patient_id}_Non-ALNM_{pred_dict[patient_id]}' if patient_id in pred_dict.keys() else f'{patient_id}_Non-ALNM'
    new_name = f'{patient_id}_ALNM'
    dst_path = os.path.join(dst_root, new_name)

    shutil.copytree(src_path, dst_path,dirs_exist_ok=True)