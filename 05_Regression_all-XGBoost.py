import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from scipy.stats import uniform, randint
import os, sys
import datetime
from additional_func_db import regression_model_training, write_result
from xgboost import XGBRegressor
import json

def import_dataset(station):
    if not os.path.exists('consecutive_8h_X.npy'):
        data_set = pd.read_pickle('2000-2019_with_solar_flux.pkl')
        period_select = np.logical_and(data_set['time'] >= datetime.datetime(2014, 1, 1, 0),
                                       data_set['time'] < datetime.datetime(2019, 1, 1, 0))
        if station == 'all':
            criteria = period_select
        else:
            criteria = np.logical_and(period_select, data_set.SiteID == station)
        test_set = data_set.loc[criteria][['AMB_TEMP', 'WIND_SPEED', 'WIND_DIREC', 'u', 'v', 'RH', 
                                           'water_vapor', 'CO', 'SO2', 'CH4', 'NMHC', 'NO', 'NO2',
                                           'NOx', 'PM2.5', 'PM10', 'cos_solar_zenith', 'rsds', 'O3',
                                           'time', 'SiteID']]
        if test_set.shape[0] == 0:
            print('No valid data to use!')
            return None
        test_set = test_set.loc[test_set.O3 > 0]
        for col in ['AMB_TEMP', 'CO', 'SO2', 'NO', 'NO2', 'NOx', 'CH4', 'NMHC', 'PM2.5', 'PM10']:
            test_set.loc[test_set[col] < 0, col] = 0
        test_set['hour'] = test_set.time.dt.hour
        info_set = test_set[['time', 'SiteID']]
        info_set['day'] = info_set.time.dt.day
        info_set.reset_index(inplace=True)

        # Standardize data
        scaler = StandardScaler()
        X_ori = test_set[['hour', 'AMB_TEMP', 'rsds', 'WIND_SPEED', 'WIND_DIREC', 
                          'RH', 'water_vapor', 'CO', 'SO2', 'NO', 'NO2', 'CH4', 'NMHC', 'PM2.5', 'PM10']]

        X = pd.DataFrame(scaler.fit_transform(X_ori), index=X_ori.index, columns=X_ori.columns)
        X['hour'] = test_set.hour
        Y = test_set['O3']


        new_X, new_Y, new_info, new_index = ([] for _ in range(4))
        # set the amount of consecutive hour
        extension = 8
        for i in range(X.shape[0]-extension):
            if (~ np.isnan(np.array(Y.iloc[i:i+extension])).any()):
                if (~ np.isnan(np.array(X.iloc[i:i+extension])).any()):
                    new_X.append(np.array(X.iloc[i:i+extension]))
                    new_Y.append(Y.iloc[i:i+extension].mean())
                    new_info.append(info_set.iloc[i+extension-1])

        new_info = pd.DataFrame(np.array(new_info), columns=info_set.columns)
        new_X = np.expand_dims(np.array(new_X), axis=3)
        new_Y = np.array(new_Y)
        print(new_X.shape)
        print(new_Y.shape)
        print(new_info.shape)
        np.save('consecutive_8h_X.npy', new_X)
        np.save('consecutive_8h_Y.npy', new_Y)
        pd.to_pickle(new_info, 'consecutive_8h_info.pkl')
    else:
        new_X = np.load('consecutive_8h_X.npy')
        new_Y = np.load('consecutive_8h_Y.npy')
        new_info = pd.read_pickle('consecutive_8h_info.pkl')
    return new_X, new_Y, new_info

def main():
    station = 'all'
    new_X, new_Y, new_info = import_dataset(station)
    # train-test spliting
    year_select = new_info.time.dt.year == 2018
    x_train = new_X[~year_select][:, :, 1:, :]
    x_test = new_X[year_select][:, :, 1:, :]
    x_train = x_train.reshape(x_train.shape[0], x_train.shape[1]*x_train.shape[2])
    x_test = x_test.reshape(x_test.shape[0], x_test.shape[1]*x_test.shape[2])
    y_train, y_test = new_Y[~year_select], new_Y[year_select]
    info_train = new_info.loc[~year_select]

    # cross validation rule
    with open('all_site_10-fold_for_consecutive_8h.txt', 'r') as f:
        site_list = json.loads(f.read())
    with open('all_hour_10-fold_for_consecutive_8h.txt', 'r') as f:
        hour_list = json.loads(f.read())
    with open('all_index_10-fold_for_consecutive_8h.txt', 'r') as f:
        index_list = json.loads(f.read())
    rule_dict = {'index':index_list, 'SiteID':site_list, 'hour':hour_list}
    
    # XGboost
    print('Start XGboost ...')
    model_params = {'reg_alpha': uniform(0, 1),
                    'base_score': uniform(0.25, 0.5),
                    'subsample': uniform(0.6, 0.4),
                    'n_estimators': randint(10, 200),
                    'max_depth': randint(4, 9),
                    'min_child_weight': randint(1, 5),
                    'learning_rate': list(np.logspace(np.log10(0.005), np.log10(0.5), base=10, num=25)),
                    'objective': ['reg:squarederror'],
                    }
    regression_model_training('XGBoost', XGBRegressor, model_params, station, x_train, y_train, info_train, x_test, y_test, write_result, rule_dict=rule_dict, cal_shap=True, shap_num=2500)
    print('Finish XGBoost!')
    


if __name__ == "__main__":
    main()