import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn import metrics
from sklearn.linear_model import LinearRegression
import os, sys
import datetime
from additional_func_db import result_img_presentation, write_result, slope_r2_RSME_calc
import json
import copy
import collections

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
    
    # linear regression
    for rule in ['index', 'SiteID', 'hour']:
        rule_list = rule_dict[rule]
        record = collections.defaultdict(list)
        for i in range(len(rule_list)):
            select = rule_list[i]
            train_select = np.delete(np.array(range(len(info_train['index']))), select)
            val_select = select
            temp_x_train = x_train[train_select]
            temp_x_val = x_train[val_select]
            temp_y_train = y_train[train_select]
            temp_y_val = y_train[val_select]
            lr = LinearRegression(n_jobs=8)
            lr.fit(temp_x_train, temp_y_train)
            # (id TEXT, model TEXT, exp_name TEXT, split TEXT, subset TEXT, var_name TEXT, value REAL)
            # train data
            temp_y_train_pred = lr.predict(temp_x_train)
            slope_r2_RSME_calc(write_result, y_true=temp_y_train, y_pred=temp_y_train_pred,
                               station=station, model_name='LR', exp_name=rule, split_name='train',
                               subset_name='group_{}'.format(i), append=True, append_list=record)
            # validation data
            temp_y_val_pred = lr.predict(temp_x_val)
            slope_r2_RSME_calc(write_result, y_true=temp_y_val, y_pred=temp_y_val_pred,
                               station=station, model_name='LR', exp_name=rule, split_name='val',
                               subset_name='group_{}'.format(i), append=True, append_list=record)
            temp_val_RMSE = np.sqrt(metrics.mean_squared_error(temp_y_val, temp_y_val_pred))
            if i == 0:
                least_RMSE = copy.copy(temp_val_RMSE)
                best_model = copy.deepcopy(lr)
            else:
                if temp_val_RMSE < least_RMSE:
                    least_RMSE = copy.copy(temp_val_RMSE)
                    best_model = copy.deepcopy(lr)
        model_name = 'LR'
        for dataset in ['train', 'val']:
            for calculation in ['mean', 'mean_std']:
                for item in ['slope', 'r2', 'RMSE']:
                    write_result((station, model_name, rule, dataset, calculation, item, np.mean(record['{}_{}'.format(dataset, item)])))
        y_test_pred = best_model.predict(x_test)
        slope_r2_RSME_calc(write_result, y_true=y_test, y_pred=y_test_pred,
                           station=station, model_name='LR', exp_name=rule, split_name='test',
                           subset_name='-', append=False, append_list=None)
        result_img_presentation(y_test, y_test_pred, 'LR_{}'.format(rule), np.max(y_test)+5,
                                '{}_obs_pred_comparison_{}_{}.png'.format('LR', rule, station),
                                station, rule, 'LR')
        np.save('{}_{}_y_pred.npy'.format(model_name, rule), np.array(y_test_pred))
        np.save('{}_{}_y_true.npy'.format(model_name, rule), np.array(y_test))


if __name__ == "__main__":
    main()