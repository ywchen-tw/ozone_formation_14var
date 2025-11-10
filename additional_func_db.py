import matplotlib
import matplotlib.pyplot as plt
from matplotlib import cm
import numpy as np
import pandas as pd
from scipy import stats
import os
from sklearn.model_selection import RandomizedSearchCV
import shap
import pickle
from sklearn import metrics
import random
import sqlite3
from scipy.interpolate import interpn
import collections
import copy

def cmap_map(function, cmap):
    """ Applies function (which should operate on vectors of shape 3: [r, g, b]), on colormap cmap.
    This routine will break any discontinuous points in a colormap.
    """
    cdict = cmap._segmentdata
    step_dict = {}
    # Firt get the list of points where the segments start or end
    for key in ('red', 'green', 'blue'):
        step_dict[key] = list(map(lambda x: x[0], cdict[key]))
    step_list = sum(step_dict.values(), [])
    step_list = np.array(list(set(step_list)))
    # Then compute the LUT, and apply the function to the LUT
    reduced_cmap = lambda step : np.array(cmap(step)[0:3])
    old_LUT = np.array(list(map(reduced_cmap, step_list)))
    new_LUT = np.array(list(map(function, old_LUT)))
    # Now try to make a minimal segment definition of the new LUT
    cdict = {}
    for i, key in enumerate(['red','green','blue']):
        this_cdict = {}
        for j, step in enumerate(step_list):
            if step in step_dict[key]:
                this_cdict[step] = new_LUT[j, i]
            elif new_LUT[j,i] != old_LUT[j, i]:
                this_cdict[step] = new_LUT[j, i]
        colorvector = list(map(lambda x: x + (x[1], ), this_cdict.items()))
        colorvector.sort()
        cdict[key] = colorvector

    return matplotlib.colors.LinearSegmentedColormap('colormap',cdict,1024)

def result_img_presentation(y_true, y_pred, title, x_max, img_name, station, rule, model_name, output=None):
    # prepare light_jet color map
    y_test = y_true
    light_jet = cmap_map(lambda x: x/3 + 0.66, cm.jet)
    
    # Calculate the point density
    data , x_e, y_e = np.histogram2d(y_true, y_pred, bins=25, density=True)
    z = interpn((0.5*(x_e[1:] + x_e[:-1]), 0.5*(y_e[1:]+y_e[:-1])), data, np.vstack([y_true, y_pred]).T, method="splinef2d", bounds_error=False)
    z[np.where(np.isnan(z))] = 0.0
    z[np.where(np.isinf(z))] = np.nanmax(z)
    z[np.where(z<0)] = 0.0
    # Sort the points by density, so that the densest points are plotted last
    idx = z.argsort()
    plot_x, plot_y, z = np.array(y_true)[idx], np.array(y_pred)[idx], z[idx]

    # plot figure
    os.makedirs('fig', exist_ok=True)
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_axes([0.125, 0.125, 0.825, 0.825])
    ax.scatter(plot_x, plot_y, c=z, s=15, cmap=light_jet)
    x_array = np.array([0, x_max])
    ax.plot(x_array, x_array, 'r', label='ideal')
    ax.set_xlabel(r'Obs. $\mathregular{O_3}$ (ppb)', fontsize=18)
    ax.set_ylabel(r'Pred. $\mathregular{O_3}$ (ppb)', fontsize=18)
    ax.xaxis.set_tick_params(labelsize=14)
    ax.yaxis.set_tick_params(labelsize=14)
    slope, intercept, r_value, p_value, std_err = stats.linregress(y_test, y_pred)
    ax.plot(x_array, x_array*slope+intercept, 'b', label='prediction')
    print('OLS slope:', slope)
    print('OLS intercept', intercept)
    print('OLS R2:', r_value**2)

    if output != None:
         # (id TEXT, model TEXT, exp_name TEXT, class TEXT, var_name TEXT, value REAL)
        output((station, model_name, rule, 'test', 'OLS', 'slope', slope))
        output((station, model_name, rule, 'test', 'OLS', 'R2', r_value**2))
    
    ax.set_title(title, fontsize=20)
    ax.legend(fontsize=16)
    fig.tight_layout()
    fig.savefig('fig/%s' %img_name)
    plt.close()
    
def loss_curve(x_test, y_test, y_pred, title, x_max, reg, params, img_name):
    test_score = np.zeros((params['n_estimators'],), dtype=np.float64)
    for i, y_pred in enumerate(reg.staged_predict(x_test)):
        test_score[i] = reg.loss_(y_test, y_pred)

    os.makedirs('fig', exist_ok=True)
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_axes([0.125, 0.125, 0.825, 0.825])
    ax.set_title('%s' %title , fontsize=20)
    ax.plot(np.arange(params['n_estimators']) + 1, reg.train_score_/np.std(y_test), 'b-',
             label='Train')
    ax.plot(np.arange(params['n_estimators']) + 1, test_score/np.std(y_test), 'r-',
             label='Test')
    ax.xaxis.set_tick_params(labelsize=14)
    ax.yaxis.set_tick_params(labelsize=14)
    ax.legend(loc='upper right', fontsize=16)
    ax.set_xlabel('Iterations', fontsize=18)
    ax.set_ylabel('NMSE', fontsize=18)
    fig.tight_layout() 
    fig.savefig('fig/%s' %img_name)
    plt.show()
    plt.close()
    
def shap_tree_result(model_name, model, x_test, title, rule, station, output=None, num_use=500):
    explainer = shap.TreeExplainer(model)
    x_test_use = x_test[random.sample(range(len(x_test)), num_use)]
    shap_values = explainer.shap_values(x_test_use)
    # visualize the shap explanation (use matplotlib=True to avoid Javascript)
    #shap.force_plot(explainer.expected_value, shap_values[0,:], x_train.iloc[0,:], matplotlib=True)
    # summarize the effects of all the features
    # shap_distribution
    col_name = ['AMB_TEMP', 'cos_solar_zenith', 'rsds', 'WIND_SPEED', 'WIND_DIREC', 
            'RH', 'water_vapor', 'CO', 'SO2', 'NO', 'NO2', 'CH4', 'NMHC', 'PM2.5', 'PM10']
    
    
    os.makedirs('fig', exist_ok=True)
    os.mkdir('model_result', exist_ok=True)
    plt.figure()
    shap.summary_plot(shap_values, x_test_use, show=False)
    plt.tight_layout()
    plt.savefig('fig/{}_shap_distribution-{}.png'.format(title, station))
    plt.close()
    # shap importance
    plt.figure()
    shap.summary_plot(shap_values, x_test_use, plot_type="bar", show=False)
    plt.tight_layout()
    plt.savefig('fig/{}_importance-{}.png'.format(title, station))
    plt.close()
    np.save('model_result/{}_shap_valuse_{}.npy'.format(title, station), shap_values)


def ABS_SHAP(df_shap, df, ax_use, result_name):
    #import matplotlib as plt
    # Make a copy of the input data
    shap_v = pd.DataFrame(df_shap)
    feature_list = df.columns
    shap_v.columns = feature_list
    df_v = df.copy().reset_index().drop('index',axis=1)
    
    # Determine the correlation in order to plot with different colors
    corr_list = list()
    for i in feature_list:
        b = np.corrcoef(shap_v[i],df_v[i])[1][0]
        corr_list.append(b)
    corr_df = pd.concat([pd.Series(feature_list),pd.Series(corr_list)],axis=1).fillna(0)
    # Make a data frame. Column 1 is the feature, and Column 2 is the correlation coefficient
    corr_df.columns  = ['Variable','Corr']
    corr_df['Sign'] = np.where(corr_df['Corr']>0,'red','blue')
    pickle.dump(corr_df, open(result_name, 'wb'))
    # Plot it
    shap_abs = np.abs(shap_v)
    k=pd.DataFrame(shap_abs.mean()).reset_index()
    k.columns = ['Variable','mean|SHAP|']
    k2 = k.merge(corr_df, left_on='Variable', right_on='Variable', how='inner')
    k2 = k2.sort_values(by='mean|SHAP|',ascending = True)
    colorlist = k2['Sign']
    ax = k2.plot.barh(x='Variable', y='mean|SHAP|', color=colorlist, figsize=(5,6), legend=False, ax=ax_use)
    ax.set_xlabel("SHAP Value (Red = Positive Impact)")


def write_result(info):
    if len(info) != 7:
        print('Input info must have 7 variables!')
        return None
    conn = sqlite3.connect('result.db')
    c = conn.cursor()
    conn.execute("INSERT INTO result VALUES (?, ?, ?, ?, ?, ?, ?)", info) 
    # (id TEXT, model TEXT, exp_name TEXT, split TEXT, subset TEXT, var_name TEXT, value REAL
    conn.commit()
    conn.close()
    
def slope_r2_RSME_calc(write_result, y_true, y_pred, station, model_name,
                       exp_name, split_name, subset_name, append=False, append_list=None):
    slope, _, r, _, _ = stats.linregress(y_true, y_pred)
    RMSE = np.sqrt(metrics.mean_squared_error(y_true, y_pred))
    write_result((station, model_name, exp_name, split_name, subset_name, 'slope', slope))
    write_result((station, model_name, exp_name, split_name, subset_name, 'r2', r**2))
    write_result((station, model_name, exp_name, split_name, subset_name, 'RMSE', RMSE))
    if append:
        append_list['%s_slope' %split_name].append(slope)
        append_list['%s_r2' %split_name].append(r**2)
        append_list['%s_RMSE' %split_name].append(RMSE)            
            
def regression_model_training(model_name, model_func, model_params, station, x_train, y_train, info_train, x_test, y_test, write_result, rule_dict, cal_shap=False, shap_num=500):
    """
    Search best params for the select model
    """
    # this will train 25 models over 2*5 folds of cross validation (500 models total)
    model = model_func()
    os.mkdir('model_result', exist_ok=True)
    if not os.path.exists('model_result/{}_RSCV_{}.pkl'.format(model_name, station)):
        RSCV = RandomizedSearchCV(model, model_params, n_iter=25, cv=2, random_state=47, n_jobs=8, verbose=1,
                                 scoring=('r2', 'neg_mean_squared_error', 'neg_root_mean_squared_error'),
                                 return_train_score=True, refit='neg_mean_squared_error')
        RSCV.fit(x_train, y_train)
        pickle.dump(RSCV, open('model_result/{}_RSCV_{}.pkl'.format(model_name, station), 'wb'))
    else:
        RSCV = pickle.load(open('model_result/{}_RSCV_{}.pkl'.format(model_name, station), 'rb'))
        
    if not os.path.exists('model_result/{}_best_{}_{}.pkl'.format(model_name, 'index', station)):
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
                RSCV_best = model_func(**RSCV.best_estimator_.get_params())
                RSCV_best.fit(temp_x_train, temp_y_train)
                # (id TEXT, model TEXT, exp_name TEXT, split TEXT, subset TEXT, var_name TEXT, value REAL)
                # train data
                temp_y_train_pred = RSCV_best.predict(temp_x_train)
                slope_r2_RSME_calc(write_result, y_true=temp_y_train, y_pred=temp_y_train_pred,
                                   station=station, model_name=model_name, exp_name=rule, split_name='train',
                                   subset_name='group_{}'.format(i), append=True, append_list=record)
                # validation data
                temp_y_val_pred = RSCV_best.predict(temp_x_val)
                slope_r2_RSME_calc(write_result, y_true=temp_y_val, y_pred=temp_y_val_pred,
                                   station=station, model_name=model_name, exp_name=rule, split_name='val',
                                   subset_name='group_{}'.format(i), append=True, append_list=record)
                temp_val_RMSE = np.sqrt(metrics.mean_squared_error(temp_y_val, temp_y_val_pred))
                if i == 0:
                    least_RMSE = copy.copy(temp_val_RMSE)
                    best_model = copy.deepcopy(RSCV_best)
                else:
                    if temp_val_RMSE < least_RMSE:
                        least_RMSE = copy.copy(temp_val_RMSE)
                        best_model = copy.deepcopy(RSCV_best)
            for dataset in ['train', 'val']:
                for calculation in ['mean', 'mean_std']:
                    for item in ['slope', 'r2', 'RMSE']:
                        write_result((station, model_name, rule, dataset, calculation,
                                      item, np.mean(record['{}_{}'.format(dataset, item)])))    
            pickle.dump(best_model, open('model_result/{}_best_{}_{}.pkl'.format(model_name, rule, station), 'wb'))
        
    for rule in ['index', 'SiteID', 'hour']:  
        best_rule_model = pickle.load(open('model_result/{}_best_{}_{}.pkl'.format(model_name, rule, station), 'rb'))
        y_test_pred = best_rule_model.predict(x_test)
        slope_r2_RSME_calc(write_result, y_true=y_test, y_pred=y_test_pred,
                           station=station, model_name=model_name, exp_name=rule, split_name='test',
                           subset_name='-', append=False, append_list=None)
        result_img_presentation(y_test, y_test_pred, model_name, np.max(y_test)+5,
                                '{}_obs_pred_comparison_{}_{}.png'.format(model_name, rule, station),
                                station, rule, model_name, output=None)
        np.save('{}_{}_y_pred.npy'.format(model_name, rule), np.array(y_test_pred))
        np.save('{}_{}_y_true.npy'.format(model_name, rule), np.array(y_test))

        if cal_shap:
            shap_tree_result(model_name, best_rule_model, x_test, '{}_best_{}_{}'.format(model_name, rule, station),
                             rule, station, output=write_result, num_use=shap_num)

    
    
if __name__ == '__main__':
    None
