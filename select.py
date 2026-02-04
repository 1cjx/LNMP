from classfier.ModelUtil import ModelUtil
from utils.data_split import DataSplitUtil
import pandas as pd
import numpy as np
from scipy.stats import ttest_ind, mannwhitneyu
from feature_extract.Lasso import LassoUtil
from feature_extract.forward_selection import ForwardSelectionUtil
from feature_extract.mRMR import MRMRUtil
from feature_extract.random_forest import RandomForestUtil
from feature_extract.rfe import RFEUtil
from utils.utils import *
import joblib
import sys
import datetime

exclude_columns = ['Patient_ID', target_column]
clinic_select_features = ['Tumour Size(cm)', 'Age(years)', 'ER', 'PR', 'HER2']

data_dict = {}

def get_feature_extract_method(dp, srs):
    method_class_map = {
        'lasso': LassoUtil,
        'rf': RandomForestUtil,
        'fs': ForwardSelectionUtil,
        'mrmr': MRMRUtil,
        'rfe': RFEUtil
    }

    done_flag_base = opj(feature_select_path, 'done', str(srs))

    for select_method in feature_select_method:
        done_flag = opj(done_flag_base, f"{select_method}.txt")
        if ope(done_flag):
            continue

        util_class = method_class_map.get(select_method)
        if util_class is None:
            continue

        util_instance = util_class(
            dp,
            split_random_state=srs,
            pic_save_path=divide_result_path
        )

        for data_type in data_type_list:
            df = pd.read_csv(
                opj(
                    '/home/data/cjx/LNMP/new_demo/data',
                    data_type.replace('FeatureSummary', '').replace('Roi', 'Nuclei') + '.csv'
                )
            )
            flag = util_instance.extract_feature(
                df,
                data_type.replace('FeatureSummary', '').replace('Roi', 'Nuclei')
            )
            if flag:
                return False

        util_instance.save_total_df()
        done(done_flag)

    return True


def compare_features_by_label(X, y, feature_list):
    df = X.copy()
    df.columns = feature_list
    df[target_column] = y
    results = []

    for feature in feature_list:
        values_0 = df[df[target_column] == 0][feature]
        values_1 = df[df[target_column] == 1][feature]

        _, t_p = ttest_ind(values_0, values_1, equal_var=False)
        _, u_p = mannwhitneyu(values_0, values_1, alternative='two-sided')

        results.append({
            'feature': feature,
            'mean_y0': np.mean(values_0),
            'mean_y1': np.mean(values_1),
            't_pvalue': t_p,
            'u_pvalue': u_p
        })

    return pd.DataFrame(results)


def getData(split_random_state, feature_select_type):
    temp_dict = {}
    select_path = feature_path_map.get(feature_select_type)

    for t in data_to_solve_list[:-1]:
        temp_dict[t] = pd.read_csv(
            opj(
                select_path,
                str(split_random_state),
                f"{t.replace('Roi', 'Nuclei')}.csv"
            )
        )

    data_dict[split_random_state] = {feature_select_type: temp_dict}


def getClinicModel(split_random_state, clf, dp, model_random_state):
    clinic_data = pd.read_csv('/home/data/cjx/LNMP/new_demo/data/Clinic.csv')
    clinic_data = clinic_data[clinic_select_features + exclude_columns]

    save_path = opj(
        divide_result_path,
        str(split_random_state),
        str(model_random_state),
        'metric',
        'Clinic'
    )

    model = ModelUtil(
        dp=dp,
        X=clinic_data,
        split_random_state=split_random_state,
        save_path=save_path,
        data_type='Clinic',
        model_type=clf,
        model_random_state=model_random_state
    ).get_model()

    path = opj(signature_model_weight_path, 'Clinic')
    md(path)
    joblib.dump(model, opj(path, 'model.pkl'))

    return model.getSignature()


def getFinalModel_by_three_to_one(
    split_random_state,
    feature_select_type,
    clf,
    dp,
    model_random_state
):
    model_dict = {}

    for t in data_to_solve_list[:-1]:
        save_path = opj(
            divide_result_path,
            str(split_random_state),
            str(model_random_state),
            feature_select_type + '+' + clf,
            t
        )

        model = ModelUtil(
            dp=dp,
            X=data_dict[split_random_state][feature_select_type][t],
            split_random_state=split_random_state,
            save_path=save_path,
            data_type=t,
            model_type=clf,
            model_random_state=model_random_state
        ).get_model()

        model_dict[t] = model

        path = opj(signature_model_weight_path, t.replace('Roi', 'Nuclei'))
        md(path)
        joblib.dump(model, opj(path, 'model.pkl'))

    train_data, test_data = None, None

    for t in data_to_solve_list[:3]:
        train_sig, test_sig = model_dict[t].getSignature()
        train_data = train_sig if train_data is None else train_data.merge(train_sig, left_index=True, right_index=True)
        test_data = test_sig if test_data is None else test_data.merge(test_sig, left_index=True, right_index=True)

    X = pd.concat([train_data, test_data], axis=0).reset_index()
    X.rename(columns={'index': 'Patient_ID'}, inplace=True)

    y_df = pd.read_csv(opj(merge_data_path, 'Roi.csv'))[['Patient_ID', target_column]]
    X = X.merge(y_df, on='Patient_ID', how='inner').sort_values('Patient_ID').reset_index(drop=True)

    X_train, X_test, _, _, _, _ = dp.split_train_and_test(X, "")

    save_path = opj(
        divide_result_path,
        str(split_random_state),
        str(model_random_state),
        feature_select_type + '+' + clf,
        'final'
    )

    getFinalModel(
        X_train,
        X_test,
        split_random_state,
        save_path,
        clf,
        dp,
        model_random_state
    )


def getFinalModel(
    wsi_train_signature,
    wsi_test_signature,
    split_random_state,
    save_path,
    clf,
    dp,
    model_random_state
):
    clinic_train, clinic_test = getClinicModel(
        split_random_state,
        clf,
        dp,
        model_random_state
    )

    train_data = wsi_train_signature.merge(clinic_train, left_index=True, right_index=True)
    test_data = wsi_test_signature.merge(clinic_test, left_index=True, right_index=True)

    X = pd.concat([train_data, test_data], axis=0).reset_index()
    X.rename(columns={'index': 'Patient_ID'}, inplace=True)

    y_df = pd.read_csv(opj(merge_data_path, 'Roi.csv'))[['Patient_ID', target_column]]
    X = X.merge(y_df, on='Patient_ID', how='inner').sort_values('Patient_ID').reset_index(drop=True)

    X.rename(columns={"Roi": "Nuclei"}, inplace=True)
    X.to_csv(signature_score_csv_path, index=False)

    ModelUtil(
        dp=dp,
        X=X,
        split_random_state=split_random_state,
        save_path=save_path,
        data_type='total',
        model_type=clf,
        model_random_state=model_random_state
    ).get_model()


def main():
    sys.stdout = Logger(
        opj(base_path, 'logs', f"{datetime.date.today()}_total.txt")
    )

    for srs in split_random_state_list:
        data = pd.read_csv(opj(base_path, 'new_demo', 'data', 'Collagen.csv'))
        dp = DataSplitUtil(df=data, split_random_state=srs)
        dp.test_split()

        if not get_feature_extract_method(dp, srs):
            continue

        for mrs in model_random_state_list:
            for fs_type, clf_type in combinations:
                getData(srs, fs_type)
                getFinalModel_by_three_to_one(
                    srs,
                    fs_type,
                    clf_type,
                    dp,
                    mrs
                )


if __name__ == '__main__':
    md(signature_model_weight_path)
    main()
