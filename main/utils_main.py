import pandas as pd
import numpy as np
import wandb
import torch
import matplotlib.pyplot as plt
from scipy.stats import sem
import setting
import copy
from matplotlib.ticker import FormatStrFormatter

###############   training   ###################
def dqn_loss(curr_q_value, target, reg_lambda = 5, REWARD_THRESHOLD = 20):
    REWARD_THRESHOLD = 20
    reg_lambda = 5
    reg_vector = torch.maximum(torch.abs(curr_q_value)-REWARD_THRESHOLD,torch.tensor(0.0))
    reg_term = torch.sum(reg_vector)
    loss = torch.mean((target - curr_q_value) ** 2) + reg_lambda * reg_term
    return loss

###############   evaluation   ###################
action_types = ['iv_fluids', 'vasopressors']
n_action = 5

def compute_master_action(iv_fluids_quantile, vasopressors_quantile):
    if iv_fluids_quantile==1 and vasopressors_quantile==1:#no action
        master_action=0
    elif iv_fluids_quantile==1 and vasopressors_quantile>1:#vaso only
        master_action=2
    elif iv_fluids_quantile>1 and vasopressors_quantile==1:#iv only
        master_action=1
    else:
        master_action = 3#mix
    return master_action
        
def tag_conc_rate_and_diff_mean(dt):
    for v in action_types:
        dt[v + '_conc_rate'] = dt[v + '_conc'].mean()
        dt[v + '_diff_mean'] = dt[v + '_diff'].mean()
    return dt

def plot_heatmap(data, res_dir):
    # Low SOFA
    df_test_orig_low = data[data['ori_sofa_24hours'] <= 5]

    # Mid SOFA
    df_test_orig_mid = data[data['ori_sofa_24hours'] > 5]
    df_test_orig_mid = df_test_orig_mid[df_test_orig_mid['ori_sofa_24hours'] < 15]

    # High SOFA
    df_test_orig_high = data[data['ori_sofa_24hours'] >= 15]

    # Now re-select the phys_actions, autoencode_actions, and deeprl2_actions based on the statified dataset
    deeprl2_actions_low = df_test_orig_low['cardio_only_ai_action'].values
    phys_actions_low = df_test_orig_low['phys_actions_cardio'].values

    deeprl2_actions_mid = df_test_orig_mid['cardio_only_ai_action'].values
    phys_actions_mid = df_test_orig_mid['phys_actions_cardio'].values

    deeprl2_actions_high = df_test_orig_high['cardio_only_ai_action'].values
    phys_actions_high = df_test_orig_high['phys_actions_cardio'].values

    inv_action_map = {}
    count = 0
    for i in range(n_action):
        for j in range(n_action):
            inv_action_map[count] = [i,j]
            count += 1

    phys_actions_low_tuple = [None for i in range(len(phys_actions_low))]
    deeprl2_actions_low_tuple = [None for i in range(len(phys_actions_low))]

    phys_actions_mid_tuple = [None for i in range(len(phys_actions_mid))]
    deeprl2_actions_mid_tuple = [None for i in range(len(phys_actions_mid))]

    phys_actions_high_tuple = [None for i in range(len(phys_actions_high))]
    deeprl2_actions_high_tuple = [None for i in range(len(phys_actions_high))]

    for i in range(len(phys_actions_low)):
        phys_actions_low_tuple[i] = inv_action_map[phys_actions_low[i]]
        deeprl2_actions_low_tuple[i] = inv_action_map[deeprl2_actions_low[i]]

    for i in range(len(phys_actions_mid)):
        phys_actions_mid_tuple[i] = inv_action_map[phys_actions_mid[i]]
        deeprl2_actions_mid_tuple[i] = inv_action_map[deeprl2_actions_mid[i]]

    for i in range(len(phys_actions_high)):
        phys_actions_high_tuple[i] = inv_action_map[phys_actions_high[i]]
        deeprl2_actions_high_tuple[i] = inv_action_map[deeprl2_actions_high[i]]

    phys_actions_low_tuple = np.array(phys_actions_low_tuple)
    deeprl2_actions_low_tuple = np.array(deeprl2_actions_low_tuple)

    phys_actions_mid_tuple = np.array(phys_actions_mid_tuple)
    deeprl2_actions_mid_tuple = np.array(deeprl2_actions_mid_tuple)

    phys_actions_high_tuple = np.array(phys_actions_high_tuple)
    deeprl2_actions_high_tuple = np.array(deeprl2_actions_high_tuple)

    phys_actions_low_iv = phys_actions_low_tuple[:,0]
    phys_actions_low_vaso = phys_actions_low_tuple[:,1]
    hist_ph1, x_edges, y_edges = np.histogram2d(phys_actions_low_iv, phys_actions_low_vaso, bins=n_action)

    phys_actions_mid_iv = phys_actions_mid_tuple[:,0]
    phys_actions_mid_vaso = phys_actions_mid_tuple[:,1]
    hist_ph2, _, _ = np.histogram2d(phys_actions_mid_iv, phys_actions_mid_vaso, bins=n_action)

    phys_actions_high_iv = phys_actions_high_tuple[:,0]
    phys_actions_high_vaso = phys_actions_high_tuple[:,1]
    hist_ph3, _, _ = np.histogram2d(phys_actions_high_iv, phys_actions_high_vaso, bins=n_action)

    deeprl2_actions_low_iv = deeprl2_actions_low_tuple[:,0]
    deeprl2_actions_low_vaso = deeprl2_actions_low_tuple[:,1]
    hist_drl1, _, _ = np.histogram2d(deeprl2_actions_low_iv, deeprl2_actions_low_vaso, bins=n_action)

    deeprl2_actions_mid_iv = deeprl2_actions_mid_tuple[:,0]
    deeprl2_actions_mid_vaso = deeprl2_actions_mid_tuple[:,1]
    hist_drl2, _, _ = np.histogram2d(deeprl2_actions_mid_iv, deeprl2_actions_mid_vaso, bins=n_action)

    deeprl2_actions_high_iv = deeprl2_actions_high_tuple[:,0]
    deeprl2_actions_high_vaso = deeprl2_actions_high_tuple[:,1]
    hist_drl3, _, _ = np.histogram2d(deeprl2_actions_high_iv, deeprl2_actions_high_vaso, bins=n_action)


    x_edges = np.arange(-0.5,n_action)
    y_edges = np.arange(-0.5,n_action)


    f, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16,4))
    ax1.imshow(np.flipud(hist_drl1), cmap="Blues",extent=[x_edges[0], x_edges[-1],  y_edges[0],y_edges[-1]])
    ax2.imshow(np.flipud(hist_drl2), cmap="OrRd", extent=[x_edges[0], x_edges[-1],  y_edges[0],y_edges[-1]])
    ax3.imshow(np.flipud(hist_drl3), cmap="Greens", extent=[x_edges[0], x_edges[-1],  y_edges[0],y_edges[-1]])


    # ax1.grid(color='b', linestyle='-', linewidth=1)
    # ax2.grid(color='r', linestyle='-', linewidth=1)
    # ax3.grid(color='g', linestyle='-', linewidth=1)

    # Major ticks
    ax1.set_xticks(np.arange(0, n_action, 1));
    ax1.set_yticks(np.arange(0, n_action, 1));
    ax2.set_xticks(np.arange(0, n_action, 1));
    ax2.set_yticks(np.arange(0, n_action, 1));
    ax3.set_xticks(np.arange(0, n_action, 1));
    ax3.set_yticks(np.arange(0, n_action, 1));


    # Labels for major ticks
    ax1.set_xticklabels(np.arange(0, n_action, 1));
    ax1.set_yticklabels(np.arange(0, n_action, 1));
    ax2.set_xticklabels(np.arange(0, n_action, 1));
    ax2.set_yticklabels(np.arange(0, n_action, 1));
    ax3.set_xticklabels(np.arange(0, n_action, 1));
    ax3.set_yticklabels(np.arange(0, n_action, 1));


    # Minor ticks
    ax1.set_xticks(np.arange(-.5, n_action, 1), minor=True);
    ax1.set_yticks(np.arange(-.5, n_action, 1), minor=True);
    ax2.set_xticks(np.arange(-.5, n_action, 1), minor=True);
    ax2.set_yticks(np.arange(-.5, n_action, 1), minor=True);
    ax3.set_xticks(np.arange(-.5, n_action, 1), minor=True);
    ax3.set_yticks(np.arange(-.5, n_action, 1), minor=True);


    # Gridlines based on minor ticks
    ax1.grid(which='minor', color='b', linestyle='-', linewidth=1)
    ax2.grid(which='minor', color='r', linestyle='-', linewidth=1)
    ax3.grid(which='minor', color='g', linestyle='-', linewidth=1)


    im1 = ax1.pcolormesh(x_edges, y_edges, hist_drl1, cmap='Blues')
    f.colorbar(im1, ax=ax1, label = "Action counts")

    im2 = ax2.pcolormesh(x_edges, y_edges, hist_drl2, cmap='Greens')
    f.colorbar(im2, ax=ax2, label = "Action counts")

    im3 = ax3.pcolormesh(x_edges, y_edges, hist_drl3, cmap='OrRd')
    f.colorbar(im3, ax=ax3, label = "Action counts")


    ax1.set_ylabel('IV fluid dose', fontsize = 18)
    ax2.set_ylabel('IV fluid dose', fontsize = 18)
    ax3.set_ylabel('IV fluid dose')
    ax1.set_xlabel('Vasopressor dose', fontsize = 18)
    ax2.set_xlabel('Vasopressor dose', fontsize = 18)
    ax3.set_xlabel('Vasopressor dose', fontsize = 18)


    ax1.set_title("RL Low SOFA policy", fontsize = 18)
    ax2.set_title("RL Mid SOFA policy", fontsize = 18)
    ax3.set_title("RL High SOFA policy", fontsize = 18)

    SMALL_SIZE = 18
    MEDIUM_SIZE = 18
    BIGGER_SIZE = 18


    plt.rc('axes', titlesize=BIGGER_SIZE)     # fontsize of the axes title
    plt.rc('axes', labelsize=BIGGER_SIZE)    # fontsize of the x and y labels
    plt.rc('xtick', labelsize=SMALL_SIZE)    # fontsize of the tick labels
    plt.rc('ytick', labelsize=SMALL_SIZE)    # fontsize of the tick labels
    plt.tight_layout()
    plt.savefig(res_dir +'RL_Action_Heatmap.png',dpi = 300)
    plt.close(f)

def plot_SOFA_diff_dis(data, res_dir):
    # Low SOFA
    df_test_orig_low = data[data['ori_sofa_24hours'] <= 5]

    # Mid SOFA
    df_test_orig_mid = data[data['ori_sofa_24hours'] > 5]
    df_test_orig_mid = df_test_orig_mid[df_test_orig_mid['ori_sofa_24hours'] < 15]

    # High SOFA
    df_test_orig_high = data[data['ori_sofa_24hours'] >= 15]

    inv_action_map = {}
    count = 0
    for i in range(n_action):
        for j in range(n_action):
            inv_action_map[count] = [i,j]
            count += 1

    plot_all_v_dis(df_test_orig_low, inv_action_map, 'Low SOFA', res_dir)
    plot_all_v_dis(df_test_orig_mid, inv_action_map, 'Medium SOFA', res_dir)
    plot_all_v_dis(df_test_orig_high, inv_action_map, 'High SOFA', res_dir)
    


def q_vs_outcome(data,task):
    q_vals_phys = data['q_phys_' + task]  
    pp = pd.Series(q_vals_phys)
    phys_df = pd.DataFrame(pp)
    phys_df['mort'] = copy.deepcopy(np.array(data['mortality_hospital']))

    bin_medians = []
    mort = []
    mort_std = []
    # i = -15
    # while i <= 20:
    increment = round((q_vals_phys.quantile(0.99)- q_vals_phys.quantile(0.01))/20, 5)/2
    i = q_vals_phys.quantile([0.01,0.99]).values[0]
    while (i <= q_vals_phys.quantile([0.01,0.99]).values[1]):
        count =phys_df.loc[(phys_df.iloc[:,0]>i-increment) & (phys_df.iloc[:,0]<i+increment)]
        try:
            res = sum(count['mort'])/float(len(count))
            if len(count) >=2:
                bin_medians.append(i)
                mort.append(res)
                mort_std.append(sem(count['mort']))
        except ZeroDivisionError:
            pass
        i += increment/5
    q_value = pd.DataFrame(bin_medians, columns=["q_value"])
    med = pd.DataFrame(sliding_mean(mort, window = 1), columns=["med"])
    ci = pd.DataFrame(sliding_mean(mort_std, window = 1), columns = ["std"])
    bb =pd.concat([med,ci,q_value],ignore_index=True, axis = 1)

    res_dt = pd.DataFrame(bb)
    res_dt.reset_index(drop = True)

    res_dt.columns = ['mort', 'ci', 'q_value']

    return res_dt

def quant_eval(data, res_dt, task):
    q_dr_dt = pd.DataFrame()  
    q_dr_dt.loc['ai','Q'] = data['q_ai_' + task].mean()
    q_dr_dt.loc['phys','Q'] = data['q_phys_' + task].mean()


    def find_nearest_Q(Q_mean,res_dt):
        ind = np.argmin([abs(Q_mean - i) for i in res_dt['q_value']])
        Q_res = res_dt.index[ind]
        return Q_res

    mort_temp = res_dt.loc[find_nearest_Q(q_dr_dt.loc['ai','Q'] , res_dt),'mort']
    q_dr_dt.loc['ai','mortality'] = mort_temp*100
    std_temp = res_dt.loc[find_nearest_Q(q_dr_dt.loc['ai','Q'] , res_dt),'ci']
    q_dr_dt.loc['ai','std'] = std_temp*100

    mort_temp = res_dt.loc[find_nearest_Q(q_dr_dt.loc['phys','Q'] , res_dt),'mort']
    q_dr_dt.loc['phys','mortality'] = mort_temp*100
    std_temp = res_dt.loc[find_nearest_Q(q_dr_dt.loc['phys','Q'] , res_dt),'ci']
    q_dr_dt.loc['phys','std'] = std_temp*100

    return q_dr_dt



# def quantitive_eval(data, res_dt, res_dir):
#     q_dr_dt = pd.DataFrame()  
#     q_dr_dt.loc['ai','Q'] = data['dosage_level_ai_Q_cardio'].mean()
#     q_dr_dt.loc['phys','Q'] = data['dosage_level_phys_Q_cardio'].mean()


#     def find_nearest_Q(Q_mean,res_dt):
#         ind = np.argmin([abs(Q_mean - i) for i in res_dt['q_value']])
#         Q_res = res_dt.index[ind]
#         return Q_res

#     mort_temp = res_dt.loc[find_nearest_Q(q_dr_dt.loc['ai','Q'] , res_dt),'mort']
#     q_dr_dt.loc['ai','mortality'] = mort_temp*100
#     std_temp = res_dt.loc[find_nearest_Q(q_dr_dt.loc['ai','Q'] , res_dt),'ci']
#     q_dr_dt.loc['ai','std'] = std_temp*100

#     mort_temp = res_dt.loc[find_nearest_Q(q_dr_dt.loc['phys','Q'] , res_dt),'mort']
#     q_dr_dt.loc['phys','mortality'] = mort_temp*100
#     std_temp = res_dt.loc[find_nearest_Q(q_dr_dt.loc['phys','Q'] , res_dt),'ci']
#     q_dr_dt.loc['phys','std'] = std_temp*100
    
#     #q_dr_dt.to_csv(res_dir + f'{name}_qmean_and_deathreachrate.csv', encoding = 'gb18030')

#     def cwpdis_ess_eval(df):
#         df = df.sort_values(by = ['stay_id','step_id'])
#         data = df.copy()
#         data['step_id'] = pd.to_numeric(df['step_id'], downcast='integer')
#         data['concordant'] = (data['phys_actions_cardio'] == data['cardio_only_ai_action'])
        
#         def cal_pnt(dt):
#             dt['conc_cumsum'] = dt['concordant'].cumsum()
#             dt['pnt'] = (dt['conc_cumsum'] == (dt['step_id'] + 1))+0
#             return dt
        
#         # tag pnt
#         subset_data = data[['stay_id', 'concordant', 'step_id']]
#         subset_data = subset_data.groupby('stay_id').apply(cal_pnt)
#         subset_data = subset_data.reset_index(drop=True)
#         data = pd.merge(data, subset_data, on=['stay_id', 'step_id'])
#         v_cwpdis = 0
#         for t in range(1, max(data['step_id'])+1):
#             tmp = data[data['step_id'] == t-1]
#             if sum(tmp['pnt']) > 0:
#                 v_cwpdis += setting.GAMMA**t * (sum(tmp['reward']*tmp['pnt'])/sum(tmp['pnt']))

#         ess = sum(data['pnt'])

#         return v_cwpdis, ess
        
#     # def cal_WIS(data):
#     #     df = data.copy()
#     #     df = df.reset_index(drop = True)
#     #     df['is_equal'] = df.apply(lambda x: (x['phys_context_cardio'] == x['cardio_only_ai_action']) +0 ,axis = 1)
#     #     df = df.sort_values(by = ['stay_id','step_id'])

#     #     def calculate_p1t(dt, gamma = 0.9):
#     #         gamma = setting.GAMMA
#     #         dt = dt.reset_index(drop=True)
#     #         dt['cur_index'] = dt.index
#     #         dt['p1_'] = dt.apply(lambda x: 1 if x['is_equal']==1 else 0, axis =1)
#     #         dt['p1H_'] = reduce(lambda y,z: y*z, dt['p1_'].tolist())
#     #         dt['gamma_rt'] = dt.apply(lambda x: gamma**(x['cur_index'])*x['reward'],axis =1)
#     #         dt['sum_gamma_rt'] = sum(dt['gamma_rt'])
#     #         dt = dt.loc[max(dt.index)]
#     #         return dt
#     #     tmp_df = df.groupby('stay_id').apply(calculate_p1t)
#     #     D = len(df.stay_id.unique())
#     #     wH = sum(tmp_df['p1H_'])/D
#     #     Ess_wis = sum(tmp_df['p1H_'])
#     #     tmp_df['Vwis']=tmp_df.apply(lambda x: x['p1H_']/wH*x['sum_gamma_rt'] if wH*x['sum_gamma_rt'] != 0 else 0,axis =1)
#     #     WIS = sum(tmp_df['Vwis'])/D
#     #     return WIS, Ess_wis

#     #v_WIS, ess_wis = cal_WIS(data)

#     def cal_phy_V(df):
#         df = df.copy()
#         phys_vals = []
#         unique_ids = df['stay_id'].unique()
#         for uid in unique_ids:
#             traj = df.loc[df['stay_id']==uid]
#             ret = 0
#             reversed_traj = traj.iloc[::-1]
#             for row in reversed_traj.index:
#                 ret = reversed_traj.loc[row,'reward']+setting.GAMMA*ret
#             if ret >30 or ret <-30:
#                 continue
#             phys_vals.append(ret)
#         return np.mean(phys_vals)

#     v_cwpdis, ess = cwpdis_ess_eval(data)
#     v_phys = cal_phy_V(data)
#     #q_dr_dt.loc['ai', 'v_WIS'] = v_WIS
#     q_dr_dt.loc['ai', 'v_CWPDIS'] = v_cwpdis
#     q_dr_dt.loc['ai', 'effective_sample_size'] = ess
#     #q_dr_dt.loc['phys', 'effective_sample_size'] = ess_wis
#     q_dr_dt.loc['phys', 'v'] = v_phys
#     #q_dr_dt.to_csv(res_dir + 'WIS_ESS_CWPDIS.csv', encoding = 'gb18030')
#     q_dr_dt.to_csv(res_dir + 'qmean_and_deathreachrate.csv', encoding = 'gb18030')

#     return q_dr_dt

def action_concordant_rate(data, res_dir):
    conc_dt = pd.DataFrame()
    for i,v in enumerate(action_types):
        phys_col = v + setting_old.str_quant
        ai_col = v + '_level_ai' 
        conc_dt.loc[v, 'concordant_rate'] = str(round(np.mean(data[phys_col] == data[ai_col])*100,1)) + '%'
        
    conc_dt.loc['all', 'concordant_rate'] = str(round(np.mean(data['phys_actions_cardio'] == data['cardio_only_ai_action'])*100,1)) + '%'
    
    conc_dt.to_csv(res_dir + 'action_concordant_rate.csv', encoding = 'gb18030')
    
    return conc_dt

def sliding_mean(data_array, window=1):
    new_list = []
    for i in range(len(data_array)):
        indices = range(max(i - window + 1, 0),
                        min(i + window + 1, len(data_array)))
        avg = 0
        for j in indices:
            avg += data_array[j]
        avg /= float(len(indices))
        new_list.append(avg)     
    return np.array(new_list)

def make_df_diff(op_actions, df_in, inv_action_map, vaso_vals, iv_vals):
    op_vaso_med = []
    op_iv_med = []
    for action in op_actions:
        iv,vaso = inv_action_map[action]
        op_vaso_med.append(vaso_vals[vaso])
        op_iv_med.append(iv_vals[iv])
    iv_diff = np.array(op_iv_med) - np.array(df_in['ori_iv_fluids'])
    vaso_diff = np.array(op_vaso_med) - np.array(df_in['ori_vasopressors'])
    df_diff = pd.DataFrame()
    df_diff['mort'] = np.array(df_in['mortality_hospital'])
    df_diff['iv_diff'] = iv_diff
    df_diff['vaso_diff'] = vaso_diff
    return df_diff

inv_action_map_25 = {}
count = 0
for i in range(5):
    for j in range(5):
        inv_action_map_25[count] = [i,j]
        count += 1

def compute_overall_ai_action(ai_action_master, ai_mixer_iv_quantile, ai_mixer_vaso_quantile, ai_single_iv_quantile, ai_single_vaso_quantile):
    if ai_action_master == 0:
        code = [0,0]
    elif ai_action_master == 1:
        code = [ai_single_iv_quantile,0]
    elif ai_action_master == 2:
        code = [0,ai_single_vaso_quantile]
    elif ai_action_master == 3:
        code = [ai_mixer_iv_quantile,ai_mixer_vaso_quantile]

    mapped_values = list(inv_action_map_25.keys())[list(inv_action_map_25.values()).index(code)]
    return mapped_values

def compute_dosage_level_phy_Q(master_action_cardio, Q_phys_IV_only, Q_phys_vaso_only, Q_phys_qmix):
    if master_action_cardio == 0:
        phys_Q = None
        agent = "no_action"
    elif master_action_cardio == 1:
        phys_Q = Q_phys_IV_only
        agent = "iv_only"
    elif master_action_cardio == 2:
        phys_Q = Q_phys_vaso_only
        agent = "vaso_only"
    elif master_action_cardio == 3:
        phys_Q = Q_phys_qmix
        agent = "qmix"
    elif master_action_cardio == 4:
        phys_Q = None # cardio mixed with other organs

    return phys_Q

def compute_treatment_level_phy_Q(master_action, Q_1, Q_2, Q_3):
    if master_action ==0:
        phys_Q = None
        agent = "no_action"
    elif master_action == 1:
        phys_Q = Q_1
        agent = "iv_only"
    elif master_action ==2:
        phys_Q = Q_2
        agent = "vaso_only"
    elif master_action ==3:
        phys_Q = Q_3
        agent = "iv vaso mix"
    elif master_action ==4:
        phys_Q = None
        agent = "mix with other organs"


    return phys_Q

def compute_overall_phy_Q_except_qmix(phys_action, Q_phys_IV_only, Q_phys_vaso_only):
    phys_iv = int(phys_action/n_action)
    phys_vaso = int(phys_action%n_action)
    if (phys_iv == 0) and (phys_vaso == 0):
        phys_Q = None
        agent_used = "no_action"
    elif (phys_iv != 0) and (phys_vaso == 0):
        phys_Q = Q_phys_IV_only
        agent_used = "iv_only"
    elif (phys_iv == 0) and (phys_vaso != 0):
        phys_Q = Q_phys_vaso_only
        agent_used = "vaso_only"
    else:
        phys_Q = None
        agent_used = "qmix"

    return phys_Q


def compute_overall_phy_Q_individual(phys_master_action, agent_only_q, agent):
    if (agent == "no_action"):
        if phys_master_action == 0:
            phys_Q = agent_only_q
        else: 
            phys_Q = None
    elif (agent == "iv"):
        if phys_master_action == 1:
            phys_Q = agent_only_q
        else:
            phys_Q = None
    elif (agent == "vaso"):
        if phys_master_action == 2:
            phys_Q = agent_only_q
        else: 
            phys_Q = None
    elif (agent == "mix"):
        if phys_master_action == 3:
            phys_Q = agent_only_q
        else: 
            phys_Q = None
    else:
        phys_Q = None

    return phys_Q

def compute_dosage_level_ai_Q(ai_action_master, Q_ai_IV_only, Q_ai_vaso_only, Q_ai_qmix):
    '''select q values based on phys actions'''
    if ai_action_master==0:
        ai_Q = None
    if ai_action_master ==1:
        ai_Q = Q_ai_IV_only
    if ai_action_master==2:
        ai_Q = Q_ai_vaso_only
    elif ai_action_master ==3:
        ai_Q = Q_ai_qmix
    elif ai_action_master ==4:
        ai_Q = None

    return ai_Q

def make_iv_plot_data(df_diff):
    bin_medians_iv = []
    mort_iv = []
    mort_std_iv= []
    i = -800
    while i <= 900:
        count =df_diff.loc[(df_diff['iv_diff']>i-50) & (df_diff['iv_diff']<i+50)]
        try:
            res = sum(count['mort'])/float(len(count))
            if len(count) >=2:
                bin_medians_iv.append(i)
                mort_iv.append(res)
                mort_std_iv.append(sem(count['mort']))
        except ZeroDivisionError:
            pass
        i += 100
    return bin_medians_iv, mort_iv, mort_std_iv


def make_vaso_plot_data(df_diff):
    bin_medians_vaso = []
    mort_vaso= []
    mort_std_vaso= []
    i = -0.6
    while i <= 0.6:
        count =df_diff.loc[(df_diff['vaso_diff']>i-0.05) & (df_diff['vaso_diff']<i+0.05)]
        try:
            res = sum(count['mort'])/float(len(count))
            if len(count) >=2:
                bin_medians_vaso.append(i)
                mort_vaso.append(res)
                mort_std_vaso.append(sem(count['mort']))
        except ZeroDivisionError:
            pass
        i += 0.1
    return bin_medians_vaso, mort_vaso, mort_std_vaso

def make_plot_data(df_diff, start_i, end_i, inter_i, step_i):
    bin_medians = []
    mort = []
    mort_std= []
    i = start_i
    while i <= end_i:
        count =df_diff.loc[(df_diff['diff']>i-inter_i) & (df_diff['diff']<i+inter_i)]
        try:
            res = sum(count['mort'])/float(len(count))
            if len(count) >=2:
                bin_medians.append(i)
                mort.append(res)
                mort_std.append(sem(count['mort']))
        except ZeroDivisionError:
            pass
        i += step_i
    return bin_medians, mort, mort_std
    
def plot_q_vs_mortality_old(data, res_dir, name):
    q_vals_phys = data[name + '_phys_Q_cardio' ]
    pp = pd.Series(q_vals_phys)
    # phys_df = pd.DataFrame(pp, columns=['value'])
    phys_df = pd.DataFrame(pp)
    phys_df['mort'] = copy.deepcopy(np.array(data['mortality_hospital']))
    
    bin_medians = []
    mort = []
    mort_std = []
    
    increment = round((q_vals_phys.quantile(0.99)- q_vals_phys.quantile(0.01))/20, 5)
    half_increment = increment/2
    i = q_vals_phys.quantile([0.01,0.99]).values[0]
    while (i <= q_vals_phys.quantile([0.05,0.90]).values[1]):
        count =phys_df.loc[(phys_df.iloc[:, 0]>i-half_increment) & (phys_df.iloc[:, 0]<i+half_increment)]
        try:
            res = sum(count['mort'])/float(len(count))
            if len(count) >=2:
                bin_medians.append(i)
                mort.append(res)
                mort_std.append(sem(count['mort']))
        except ZeroDivisionError:
            pass
        i += half_increment
        
    fig =plt.figure(figsize=(5, 4.5), facecolor='white')
    ax = fig.add_subplot(111)
    ax.plot(bin_medians, sliding_mean(mort))
    ax.fill_between(bin_medians, sliding_mean(mort) - 1*sliding_mean(mort_std),  
                     sliding_mean(mort) + 1*sliding_mean(mort_std), color='#ADD8E6')
    ax.grid()
    #     plt.xticks(range(-15,20,5))

    plt.xticks(fontsize=16)
    r = [float(i)/10 for i in range(0,11,1)]
    _ = plt.yticks(r, fontsize = 16)
    # _ = plt.title("Mortality vs Expected Return", fontsize=22)  
    _ = plt.ylabel("Mortality",fontsize=30) 
    _ = plt.xlabel("Expected Return",fontsize=30, labelpad=0) 
    fig.tight_layout()
    fig.savefig(res_dir+f'q_vs_mortality_{name}.png',dpi = 300, bbox_inches='tight') 
    plt.close(fig)

def plot_q_vs_mortality(mortality, q_vals_phys):
    pp = pd.Series(q_vals_phys)
    # phys_df = pd.DataFrame(pp, columns=['value'])
    phys_df = pd.DataFrame(pp)
    phys_df['mort'] = copy.deepcopy(mortality)
    
    bin_medians = []
    mort = []
    mort_std = []
    
    increment = round((pp.quantile(0.99)- pp.quantile(0.01))/20, 5)
    half_increment = increment/2
    i = pp.quantile([0.01,0.99]).values[0]
    while (i <= pp.quantile([0.05,0.90]).values[1]):
        count =phys_df.loc[(phys_df.iloc[:, 0]>i-half_increment) & (phys_df.iloc[:, 0]<i+half_increment)]
        try:
            res = sum(count['mort'])/float(len(count))
            if len(count) >=2:
                bin_medians.append(i)
                mort.append(res)
                mort_std.append(sem(count['mort']))
        except ZeroDivisionError:
            pass
        i += half_increment
        
    fig =plt.figure(figsize=(5, 4.5), facecolor='white')
    ax = fig.add_subplot(111)
    ax.plot(bin_medians, sliding_mean(mort))
    ax.fill_between(bin_medians, sliding_mean(mort) - 1*sliding_mean(mort_std),  
                     sliding_mean(mort) + 1*sliding_mean(mort_std), color='#ADD8E6')
    ax.grid()
    #plt.xticks(range(0,20,5))

    plt.xticks(fontsize=16)
    r = [float(i)/10 for i in range(0,11,1)]
    _ = plt.yticks(r, fontsize = 16)
    # _ = plt.title("Mortality vs Expected Return", fontsize=22)  
    _ = plt.ylabel("Mortality",fontsize=30) 
    _ = plt.xlabel("Expected Return",fontsize=30, labelpad=0) 
    fig.tight_layout()
    # fig.savefig(res_dir+f'q_vs_mortality_{name}.png',dpi = 300, bbox_inches='tight') 
    plt.close(fig)
    return fig
    
def sliding_mean(data_array, window=2):
    new_list = []
    for i in range(len(data_array)):
        indices = range(max(i - window + 1, 0),
                        min(i + window + 1, len(data_array)))
        avg = 0
        for j in indices:
            avg += data_array[j]
        avg /= float(len(indices))
        new_list.append(avg)     
    return np.array(new_list)
        
def tag_conc_rate_and_diff_mean(dt):
    for v in action_types:
        dt[v + '_conc_rate'] = dt[v + '_conc'].mean()
        dt[v + '_diff_mean'] = dt[v + '_diff'].mean()
    return dt 

def diff_plot(med, mort, std, col, sub_task):
    title = f"$M_{{{sub_task}}}$"
    f, ax = plt.subplots(1, 1, sharex='col', sharey='row', figsize = (4.5,4))
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax.tick_params(axis='both', which='major', pad=0)
    step = 2
    if col == 'r':
        fillcol = 'lightsalmon'
    elif col == 'g':
        fillcol = 'palegreen'
        step = 1
    elif col == 'b':
        fillcol = 'lightblue'
    elif col == 'mediumslateblue':
        fillcol = 'lavender'
    elif col == 'darkgoldenrod':
        fillcol = 'wheat'

    ax.plot(med, sliding_mean(mort), color=col)
    ax.fill_between(med, sliding_mean(mort) - 1*std,  
                        sliding_mean(mort) + 1*std, color=fillcol)
    ax.set_title(title)
    if sub_task == 'iv':
        x_iv = [i for i in range(-800,900,400)]
        ax.set_xticks(x_iv)
        ax.grid()
        f.text(0.55, 0.01, 'Difference in IV Fluids', ha='center', fontsize=20)
        f.text(0.0, 0.5, 'Mortality', va='center', rotation='vertical', fontsize = 20)
        plt.rc('xtick', labelsize=15)    # fontsize of the tick labels
        plt.rc('ytick', labelsize=15)    # fontsize of the tick labels
    elif sub_task == 'vaso':
        x_vaso = [i/10.0 for i in range(-6,8,2)]
        y_vaso = [i/20.0 for i in range(0,20,step)]
        ax.set_xticks(x_vaso)
        ax.set_yticks(y_vaso)
        ax.grid()
        f.text(0.6, 0.01, 'Difference in Vasopressor', ha='center', fontsize=20)
        f.text(0.0, 0.5, 'Mortality', va='center', rotation='vertical', fontsize = 20)

    ax.title.set_fontsize(25)
    plt.subplots_adjust(left=0.2, right=0.95, top=0.9, bottom=0.15)
    plt.close(f) 
    return f 

def plot_individual_v(mortality, acts_ai, intervention, sub_task, start_i, end_i, inter_i, step_i):
    adjusted_value = intervention[intervention>0]
    vals = [0]
    vals.extend(np.quantile(adjusted_value, [0.125, 0.375, 0.625, 0.875]))
    
    op_med = []
    for i in range(len(acts_ai)):
        act_ai = acts_ai[i]
        op_med.append(vals[act_ai])
        
    diff = np.array(op_med) - np.array(intervention)
    df_diff = pd.DataFrame()
    df_diff['mort'] = mortality
    df_diff['diff'] = diff

    bin_med_deep, mort_deep, mort_std_deep = make_plot_data(df_diff, start_i, end_i, inter_i, step_i)
    v_plot = diff_plot(bin_med_deep, mort_deep, mort_std_deep, 'darkgoldenrod', sub_task)
    return v_plot

from matplotlib.ticker import FuncFormatter

def plot_individual_v_dis(mortality, acts_ai, acts_phys, color, subtask, x_range=3 ,bootstrap_round = 200):
    diff = acts_phys.squeeze() - acts_ai
    df_diff = pd.DataFrame()
    df_diff['mort'] = mortality
    df_diff['diff'] = diff

    x_s = list(range(-x_range,x_range+1,1))

    # Initialize result dictionary
    #TODO: integrate this into make plot data dis 
    res = {k: [] for k in x_s}
    for i in range(bootstrap_round):
        if bootstrap_round == 1:
            df_index = df_diff.index.tolist()
        else:
            df_index = np.random.choice(df_diff.index,replace=True, size = len(df_diff))
        aa = df_diff.loc[df_index].groupby('diff').apply(lambda dt: dt['mort'].mean())
        for k in x_s:
            res[k].append(aa.get(k, np.nan))  # Use np.nan for missing categories
    
    res_025, res_500, res_975 = [], [], []

    for k in (x_s):
        cur = np.percentile(res[k], [2.5, 50, 97.5]) 
        res_025.append(cur[0])
        res_500.append(cur[1])
        res_975.append(cur[2])

    f, ax = plt.subplots(1, 1, sharex='col', sharey='row', figsize = (4.5,4))
    ax.plot(x_s,res_500, color=color, lw=1.5, ls='-', ms=4)
    ax.fill_between(x_s,res_025, res_975, color=color, alpha=0.6)
    ax.set_xticks(x_s)
    ax.grid(True)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f'{y:.2f}'))

    # plt.xlabel('Phys action - Model action', fontsize=17)
    # plt.ylabel('Mortality', fontsize=17)
    #plt.title(subtask, fontsize=18)
    plt.close(f)
    return f


def plot_individual_v_dis_full(mortality, acts_ai, acts_phys, color, subtask, bootstrap_round = 200):
    diff = acts_phys.squeeze() - acts_ai
    df_diff = pd.DataFrame()
    df_diff['mort'] = mortality
    df_diff['diff'] = diff
    # x_s = sorted(set(df_diff['diff']))
    # res = {}
    # for k in x_s:
    #     res[k] = []
    # Fixed x-axis values
    x_s = [-4, -3, -2, -1, 0, 1, 2, 3, 4]

    # Initialize result dictionary
    #TODO: integrate this into make plot data dis 
    res = {k: [] for k in x_s}
    for i in range(bootstrap_round):
        if bootstrap_round == 1:
            df_index = df_diff.index.tolist()
        else:
            df_index = np.random.choice(df_diff.index,replace=True, size = len(df_diff))
        aa = df_diff.loc[df_index].groupby('diff').apply(lambda dt: dt['mort'].mean())
        for k in x_s:
            res[k].append(aa.get(k, np.nan))  # Use np.nan for missing categories
    
    res_025, res_500, res_975 = [], [], []

    for k in (x_s):
        cur = np.percentile(res[k], [2.5, 50, 97.5]) 
        res_025.append(cur[0])
        res_500.append(cur[1])
        res_975.append(cur[2])

    f, ax = plt.subplots(1, 1, sharex='col', sharey='row', figsize = (4.5,4))
    ax.plot(x_s,res_500, color=color, lw=1.5, ls='-', ms=4)
    ax.fill_between(x_s,res_025, res_975, color=color, alpha=0.6)
    ax.set_xticks(x_s)
    ax.grid(True)
    #plt.xlabel('Phys action - Model action', fontsize=17)
    #plt.ylabel('Mortality', fontsize=17)
    plt.title(subtask, fontsize=18)
    plt.close(f)
    return f

def plot_individual_v_dis_dialysis(mortality, acts_ai, acts_phys, color, subtask, bootstrap_round = 200):
    diff = acts_phys - acts_ai
    df_diff = pd.DataFrame()
    df_diff['mort'] = mortality
    df_diff['diff'] = diff

    x_s = [-1, 0, 1]

    # Initialize result dictionary
    #TODO: integrate this into make plot data dis 
    res = {k: [] for k in x_s}
    for i in range(bootstrap_round):
        if bootstrap_round == 1:
            df_index = df_diff.index.tolist()
        else:
            df_index = np.random.choice(df_diff.index,replace=True, size = len(df_diff))
        aa = df_diff.loc[df_index].groupby('diff').apply(lambda dt: dt['mort'].mean())
        for k in x_s:
            res[k].append(aa.get(k, np.nan))  # Use np.nan for missing categories
    
    res_025, res_500, res_975 = [], [], []

    for k in (x_s):
        cur = np.percentile(res[k], [2.5, 50, 97.5]) 
        res_025.append(cur[0])
        res_500.append(cur[1])
        res_975.append(cur[2])

    f, ax = plt.subplots(1, 1, sharex='col', sharey='row', figsize = (4.5,4))
    ax.plot(x_s,res_500, color=color, lw=1.5, ls='-', ms=4)
    ax.fill_between(x_s,res_025, res_975, color=color, alpha=0.6)
    ax.set_xticks(x_s)
    ax.grid(True)
    # plt.xlabel('Phys action - Model action', fontsize=17)
    # plt.ylabel('Mortality', fontsize=17)
    plt.title(subtask, fontsize=18)
    #plt.show()
    plt.close(f)
    return f

def make_plot_data_dis(df_diff, name, bootstrap_round=200):
    x_s = [-4, -3, -2, -1, 0, 1, 2, 3, 4]

    # Initialize result dictionary
    res = {k: [] for k in x_s}
    for i in range(bootstrap_round):
        if bootstrap_round == 1:
            df_index = df_diff.index.tolist()
        else:
            df_index = np.random.choice(df_diff.index,replace=True, size = len(df_diff))
        aa = df_diff.loc[df_index].groupby(f'diff_{name}').apply(lambda dt: dt['mort'].mean())
        for k in x_s:
            res[k].append(aa.get(k, np.nan))  # Use np.nan for missing categories
    
    res_025, res_500, res_975 = [], [], []

    for k in (x_s):
        cur = np.percentile(res[k], [2.5, 50, 97.5]) 
        res_025.append(cur[0])
        res_500.append(cur[1])
        res_975.append(cur[2])
    return x_s, res_025, res_500, res_975

def plot_all_v_dis(df_test_orig, inv_action_map, title, res_dir):
    deeprl2_actions = df_test_orig['cardio_only_ai_action'].values
    decoded_actions = [inv_action_map[code] for code in deeprl2_actions]
    iv, vaso = zip(*decoded_actions)
    acts_phys_iv = df_test_orig['iv_fluids_quantile']
    acts_phys_vaso = df_test_orig['vasopressors_quantile']
    diff_iv = acts_phys_iv - np.array(iv)
    diff_vaso = acts_phys_vaso - np.array(vaso)

    df_diff = pd.DataFrame()
    df_diff['mort'] = df_test_orig['mortality_hospital']
    df_diff['diff_iv'] = diff_iv
    df_diff['diff_vaso'] = diff_vaso

    x_s_iv, res_025_iv, res_500_iv, res_975_iv = make_plot_data_dis(df_diff, 'iv')
    x_s_vaso, res_025_vaso, res_500_vaso, res_975_vaso = make_plot_data_dis(df_diff, 'vaso')
    
    f, ((ax1, ax2)) = plt.subplots(1, 2, sharex='col', sharey='row', figsize = (10,4))
    f.set_facecolor('white')
    ax1.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax2.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax1.tick_params(axis='both', which='major', pad=0)
    ax2.tick_params(axis='both', which='major', pad=0)
    
    ax1.plot(x_s_iv, res_500_iv, color='r')
    ax1.fill_between(x_s_iv,res_025_iv, res_975_iv, color='lightsalmon')
    t = title + ": IV fluids"
    ax1.set_title(t)
    ax1.set_xticks(x_s_iv)
    ax1.grid()

    ax2.plot(x_s_vaso, res_500_vaso, color='g')
    ax2.fill_between(x_s_vaso,res_025_vaso, res_975_vaso, color='palegreen')
    t = title + ": Vasopressor"
    ax2.set_title(t)
    ax2.set_xticks(x_s_vaso)
    ax2.grid()

    f.text(0.725, 0.01, 'Difference in IV dose', ha='center', fontsize=18)
    f.text(0.3, 0.01, 'Difference in Vasopressor dose', ha='center', fontsize=18)
    f.text(0.05, 0.5, 'Mortality', va='center', rotation='vertical', fontsize = 20)
    f.set_facecolor("white")
    SMALL_SIZE = 12
    MEDIUM_SIZE = 15
    BIGGER_SIZE = 18


#     plt.rc('axes', titlesize=SMALL_SIZE)     # fontsize of the axes title
#     plt.rc('axes', labelsize=SMALL_SIZE)    # fontsize of the x and y labels
    plt.rc('xtick', labelsize=MEDIUM_SIZE)    # fontsize of the tick labels
    plt.rc('ytick', labelsize=MEDIUM_SIZE)    # fontsize of the tick labels

    ax1.title.set_fontsize(20)
    ax2.title.set_fontsize(20)
    f.savefig(res_dir +title+'_Action_vs_mortality.png',dpi = 300)
    plt.close(f)
    
###############  logger  ###################
class WandbLogger(object):
    def __init__(self, project, name, entity, config, tags=None, notes=None):
        wandb.init(
            config=config,
            project=project,
            name=name,
            entity=entity,
            tags=tags,
            notes=notes,
        )
        self.table = None

    def update(self, metrics):
        wandb.log(metrics)

    def watch(self, model, criterion):
        wandb.watch(model,criterion, log="all", log_freq=100)
    
    def init_table(self, fig_dict):
        columns = list(fig_dict.keys())
        self.table = wandb.Table(columns=columns)

    def log_image_table(self, fig_dict):
        row_data = []
        for _, fig in fig_dict.items():
            row_data.append(wandb.Image(fig))
        self.table.add_data(*row_data)
        
    def finish(self):
        wandb.finish()

def standardize(arr):
    mean = np.mean(arr)
    std = np.std(arr)
    # Normalize the array
    normalized_arr = (arr - mean) / std
    return normalized_arr

def normalize(arr):
    min_val = np.min(arr)
    max_val = np.max(arr)
    normalized_arr = (arr - min_val) / (max_val - min_val)
    return normalized_arr
###############  argparse  ###################
def to_bool(value):
    valid = {'true': True, 't': True, '1': True,
             'false': False, 'f': False, '0': False,
             }

    if isinstance(value, bool):
        return value

    lower_value = value.lower()
    if lower_value in valid:
        return valid[lower_value]
    else:
        raise ValueError('invalid literal for boolean: "%s"' % value)

def tensor_to_one_hot(indices, num_classes):
    # Create a zero tensor of size [len(indices), num_classes]
    one_hot = torch.zeros(indices.shape[0], indices.shape[1], num_classes)

    # Use scatter_ to set the appropriate indices to 1
    one_hot.scatter_(-1, indices, 1)

    return one_hot

inv_action_map_16 = {}
count = 0
for i in range(n_action):
    for j in range(n_action):
        inv_action_map_16[count] = [i,j]
        count += 1
count_0s = [inv_action_map_16[x].count(0) for x in range(0,25)] # count how many '0' entries in each dict element (list)
indices = [i for i, x in enumerate(count_0s) if x >0] # find indices of less than 2 treatments
for k in indices:
    inv_action_map_16.pop(k, None) # remove those from dictionary

inv_action_map_16 = dict(zip(list(range(0,16)), list(inv_action_map_16.values())))  # replace keys in dictionary

# {0: [1, 1],
#  1: [1, 2],
#  2: [1, 3],
#  3: [1, 4],
#  4: [2, 1],
#  5: [2, 2],
#  6: [2, 3],
#  7: [2, 4],
#  8: [3, 1],
#  9: [3, 2],
#  10: [3, 3],
#  11: [3, 4],
#  12: [4, 1],
#  13: [4, 2],
#  14: [4, 3],
#  15: [4, 4]}


def dmix_mapping_16(input_list): #[x,y] -> z . 0 to 16
    try:
        mapped_value = (list(inv_action_map_16.keys())[list(inv_action_map_16.values()).index(input_list)]) 
    except: 
        mapped_value = None
    return(mapped_value)

def dmix_mapping_reverse_16(input_list):
    mapped_values = [inv_action_map_16[x] for x in input_list]
    return(mapped_values)

def mixed_only_mapping_25(input_list): #[x,y] -> z . 0 to 25
    try:
        mapped_value = (list(inv_action_map_25.keys())[list(inv_action_map_25.values()).index(input_list)]) 
    except: 
        mapped_value = None
    return(mapped_value)



def mixed_only_mapping_reverse_25(input_list):
    mapped_values = [inv_action_map_25[x] for x in input_list]
    return(mapped_values)

def plot_mixed_v_dis_cardio(mortality, acts_ai_iv, acts_phys_iv, acts_ai_vaso, acts_phys_vaso, bootstrap_round = 200):
    diff_iv = acts_phys_iv.squeeze() - acts_ai_iv
    diff_vaso = acts_phys_vaso.squeeze() - acts_ai_vaso
    df_diff = pd.DataFrame()
    df_diff['mort'] = mortality
    df_diff['diff_iv'] = diff_iv
    df_diff['diff_vaso'] = diff_vaso
    df_combined = pd.melt(df_diff,id_vars = 'mort',value_vars =['diff_iv','diff_vaso'])
    df_combined = df_combined.rename({'value': 'diff_combined'}, axis=1)
    # x_s = sorted(set(df_diff['diff']))
    # res = {}
    # for k in x_s:
    #     res[k] = []
    # Fixed x-axis values
    x_s = [-3, -2, -1, 0, 1, 2, 3]

    # Initialize result dictionary
    res = {k: [] for k in x_s}
    for i in range(bootstrap_round):
        if bootstrap_round == 1:
            df_index = df_combined.index.tolist()
        else:
            df_index = np.random.choice(df_diff.index,replace=True, size = len(df_diff))
        aa = df_combined.loc[df_index].groupby('diff_combined').apply(lambda dt: dt['mort'].mean())
        for k in x_s:
            res[k].append(aa.get(k, np.nan))  # Use np.nan for missing categories
    
    res_025, res_500, res_975 = [], [], []

    for k in (x_s):
        cur = np.percentile(res[k], [2.5, 50, 97.5]) 
        res_025.append(cur[0])
        res_500.append(cur[1])
        res_975.append(cur[2])

    f, ax = plt.subplots(1, 1, sharex='col', sharey='row', figsize = (4.5,4))
    ax.plot(x_s,res_500, color='blue', lw=1.5, ls='-', ms=4)
    ax.fill_between(x_s,res_025, res_975, color='blue', alpha=0.6)
    ax.set_xticks(x_s)
    ax.grid(True)
    plt.xlabel('Phys action - Model action', fontsize=17)
    plt.ylabel('Mortality', fontsize=17)
    plt.title('Difference in Mixed IV and Vaso', fontsize=18)
    plt.close(f)
    return f

def plot_SOFA_diff_dis_cardio_mixed(data, res_dir, action_col):
    # Low SOFA
    df_test_orig_low = data[data['ori_sofa_24hours'] <= 5]

    # Mid SOFA
    df_test_orig_mid = data[data['ori_sofa_24hours'] > 5]
    df_test_orig_mid = df_test_orig_mid[df_test_orig_mid['ori_sofa_24hours'] < 15]

    # High SOFA
    df_test_orig_high = data[data['ori_sofa_24hours'] >= 15]

    inv_action_map = {}
    count = 0
    for i in range(n_action):
        for j in range(n_action):
            inv_action_map[count] = [i,j]
            count += 1

    def plot_all_v_dis(df_test_orig, inv_action_map, title, res_dir):
        deeprl2_actions = df_test_orig[action_col].values
        decoded_actions = [inv_action_map[code] for code in deeprl2_actions]
        iv, vaso = zip(*decoded_actions)
        acts_phys_iv = df_test_orig['iv_fluids_quantile'] - 1
        acts_phys_vaso = df_test_orig['vasopressors_quantile'] - 1
        diff_iv = acts_phys_iv - np.array(iv)
        diff_vaso = acts_phys_vaso - np.array(vaso)

        df_diff = pd.DataFrame()
        df_diff['mort'] = df_test_orig['mortality_hospital']
        df_diff['diff_iv'] = diff_iv
        df_diff['diff_vaso'] = diff_vaso
        df_combined = pd.melt(df_diff,id_vars = 'mort',value_vars =['diff_iv','diff_vaso'])
        df_combined = df_combined.rename({'value': 'diff_combined'}, axis=1)

        def make_plot_data_dis(df_diff_combined, bootstrap_round=200):
            x_s = [-4, -3, -2, -1, 0, 1, 2, 3, 4]

            # Initialize result dictionary
            res = {k: [] for k in x_s}
            for i in range(bootstrap_round):
                if bootstrap_round == 1:
                    df_index = df_diff.index.tolist()
                else:
                    df_index = np.random.choice(df_diff_combined.index,replace=True, size = len(df_diff_combined))
                aa = df_diff_combined.loc[df_index].groupby(f'diff_combined').apply(lambda dt: dt['mort'].mean())
                for k in x_s:
                    res[k].append(aa.get(k, np.nan))  # Use np.nan for missing categories
            
            res_025, res_500, res_975 = [], [], []

            for k in (x_s):
                cur = np.percentile(res[k], [2.5, 50, 97.5]) 
                res_025.append(cur[0])
                res_500.append(cur[1])
                res_975.append(cur[2])
            return x_s, res_025, res_500, res_975

        x_s, res_025, res_500, res_975 = make_plot_data_dis(df_combined)
        
        
        f, ((ax1)) = plt.subplots(1, 1, sharex='col', sharey='row', figsize = (5,4))
        f.set_facecolor('white')
        ax1.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
        ax1.tick_params(axis='both', which='major', pad=0)

        ax1.plot(x_s, res_500, color='r')
        ax1.fill_between(x_s,res_025, res_975, color='lightsalmon')
        t = title + ": Mixed Cardio"
        ax1.set_title(t)
        ax1.set_xticks(x_s)
        ax1.grid()


        f.text(0.5, -0.02, 'Difference in Mixed IV and Vaso dose', ha='center', fontsize=16)
        f.text(-0.04, 0.5, 'Mortality', va='center', rotation='vertical', fontsize = 20)
        f.set_facecolor("white")
        SMALL_SIZE = 12
        MEDIUM_SIZE = 15
        BIGGER_SIZE = 18

        plt.rc('xtick', labelsize=MEDIUM_SIZE)    # fontsize of the tick labels
        plt.rc('ytick', labelsize=MEDIUM_SIZE)    # fontsize of the tick labels

        ax1.title.set_fontsize(20)
        #plt.show()
        f.savefig(res_dir +title+'_Action_vs_mortality_cardio.png',dpi = f.dpi, bbox_inches="tight")
        #plt.close(f)

    plot_all_v_dis(df_test_orig_low, inv_action_map, 'Low SOFA', res_dir)
    plot_all_v_dis(df_test_orig_mid, inv_action_map, 'Medium SOFA', res_dir)
    plot_all_v_dis(df_test_orig_high, inv_action_map, 'High SOFA', res_dir)



# def plot_SOFA_diff_dis(data, res_dir):
#     # Low SOFA
#     df_test_orig_low = data[data['ori_sofa_24hours'] <= 5]

#     # Mid SOFA
#     df_test_orig_mid = data[data['ori_sofa_24hours'] > 5]
#     df_test_orig_mid = df_test_orig_mid[df_test_orig_mid['ori_sofa_24hours'] < 15]

#     # High SOFA
#     df_test_orig_high = data[data['ori_sofa_24hours'] >= 15]

#     inv_action_map = {}
#     count = 0
#     for i in range(n_action):
#         for j in range(n_action):
#             inv_action_map[count] = [i,j]
#             count += 1

#     def plot_all_v_dis(df_test_orig, inv_action_map, title, res_dir):
#         deeprl2_actions = df_test_orig['cardio_only_ai_action'].values
#         decoded_actions = [inv_action_map[code] for code in deeprl2_actions]
#         iv, vaso = zip(*decoded_actions)
#         acts_phys_iv = df_test_orig['iv_fluids_quantile']
#         acts_phys_vaso = df_test_orig['vasopressors_quantile']
#         diff_iv = acts_phys_iv - np.array(iv)
#         diff_vaso = acts_phys_vaso - np.array(vaso)

#         df_diff = pd.DataFrame()
#         df_diff['mort'] = df_test_orig['mortality_hospital']
#         df_diff['diff_iv'] = diff_iv
#         df_diff['diff_vaso'] = diff_vaso

#         def make_plot_data_dis(df_diff, name, bootstrap_round=200):
#             x_s = [-4, -3, -2, -1, 0, 1, 2, 3, 4]

#             # Initialize result dictionary
#             res = {k: [] for k in x_s}
#             for i in range(bootstrap_round):
#                 if bootstrap_round == 1:
#                     df_index = df_diff.index.tolist()
#                 else:
#                     df_index = np.random.choice(df_diff.index,replace=True, size = len(df_diff))
#                 aa = df_diff.loc[df_index].groupby(f'diff_{name}').apply(lambda dt: dt['mort'].mean())
#                 for k in x_s:
#                     res[k].append(aa.get(k, np.nan))  # Use np.nan for missing categories
            
#             res_025, res_500, res_975 = [], [], []

#             for k in (x_s):
#                 cur = np.percentile(res[k], [2.5, 50, 97.5]) 
#                 res_025.append(cur[0])
#                 res_500.append(cur[1])
#                 res_975.append(cur[2])
#             return x_s, res_025, res_500, res_975

#         x_s_iv, res_025_iv, res_500_iv, res_975_iv = make_plot_data_dis(df_diff, 'iv')
#         x_s_vaso, res_025_vaso, res_500_vaso, res_975_vaso = make_plot_data_dis(df_diff, 'vaso')
        
#         f, ((ax1, ax2)) = plt.subplots(1, 2, sharex='col', sharey='row', figsize = (10,4))
#         f.set_facecolor('white')
#         ax1.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
#         ax2.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
#         ax1.tick_params(axis='both', which='major', pad=0)
#         ax2.tick_params(axis='both', which='major', pad=0)
        
#         ax1.plot(x_s_iv, res_500_iv, color='r')
#         ax1.fill_between(x_s_iv,res_025_iv, res_975_iv, color='lightsalmon')
#         t = title + ": IV fluids"
#         ax1.set_title(t)
#         ax1.set_xticks(x_s_iv)
#         ax1.grid()

#         ax2.plot(x_s_vaso, res_500_vaso, color='g')
#         ax2.fill_between(x_s_vaso,res_025_vaso, res_975_vaso, color='palegreen')
#         t = title + ": Vasopressor"
#         ax2.set_title(t)
#         ax2.set_xticks(x_s_vaso)
#         ax2.grid()

#         f.text(0.725, 0.01, 'Difference in IV dose', ha='center', fontsize=18)
#         f.text(0.3, 0.01, 'Difference in Vasopressor dose', ha='center', fontsize=18)
#         f.text(0.05, 0.5, 'Mortality', va='center', rotation='vertical', fontsize = 20)
#         f.set_facecolor("white")
#         SMALL_SIZE = 12
#         MEDIUM_SIZE = 15
#         BIGGER_SIZE = 18

#         # plt.rc('axes', titlesize=SMALL_SIZE)     # fontsize of the axes title
#         #plt.rc('axes', labelsize=SMALL_SIZE)    # fontsize of the x and y labels
#         plt.rc('xtick', labelsize=MEDIUM_SIZE)    # fontsize of the tick labels
#         plt.rc('ytick', labelsize=MEDIUM_SIZE)    # fontsize of the tick labels

#         ax1.title.set_fontsize(20)
#         ax2.title.set_fontsize(20)
#         f.savefig(res_dir +title+'_Action_vs_mortality.png',dpi = 300)
#         plt.close(f)

#     plot_all_v_dis(df_test_orig_low, inv_action_map, 'Low SOFA', res_dir)
#     plot_all_v_dis(df_test_orig_mid, inv_action_map, 'Medium SOFA', res_dir)
#     plot_all_v_dis(df_test_orig_high, inv_action_map, 'High SOFA', res_dir)



def plot_q_vs_mortality2(mortality, q_vals_phys, name, res_dir):
    pp = pd.Series(q_vals_phys)
    # phys_df = pd.DataFrame(pp, columns=['value'])
    phys_df = pd.DataFrame(pp)
    phys_df['mort'] = copy.deepcopy(mortality)
    
    bin_medians = []
    mort = []
    mort_std = []
    
    increment = round((pp.quantile(0.99)- pp.quantile(0.01))/20, 5)
    half_increment = increment/2
    i = pp.quantile([0.01,0.99]).values[0]
    while (i <= pp.quantile([0.05,0.90]).values[1]):
        count =phys_df.loc[(phys_df.iloc[:, 0]>i-half_increment) & (phys_df.iloc[:, 0]<i+half_increment)]
        try:
            res = sum(count['mort'])/float(len(count))
            if len(count) >=2:
                bin_medians.append(i)
                mort.append(res)
                mort_std.append(sem(count['mort']))
        except ZeroDivisionError:
            pass
        i += half_increment
        
    fig =plt.figure(figsize=(5, 4.5), facecolor='white')
    ax = fig.add_subplot(111)
    ax.plot(bin_medians, sliding_mean(mort))
    ax.fill_between(bin_medians, sliding_mean(mort) - 1*sliding_mean(mort_std),  
                     sliding_mean(mort) + 1*sliding_mean(mort_std), color='#ADD8E6')
    ax.grid()
    #     plt.xticks(range(-15,20,5))

    plt.xticks(fontsize=16)
    r = [float(i)/10 for i in range(0,11,1)]
    _ = plt.yticks(r, fontsize = 16)
    # _ = plt.title("Mortality vs Expected Return", fontsize=22)  
    _ = plt.ylabel("Mortality",fontsize=30) 
    _ = plt.xlabel("Expected Return",fontsize=30, labelpad=0) 
    fig.tight_layout()
    plt.close(fig)
    fig.savefig(res_dir+f'q_vs_mortality_{name}.png',dpi = 300, bbox_inches='tight') 

    return fig


def v_plot_single(data, ai_col, phys_col,res_dir, name):
    # Low SOFA
    df_test_orig_low = data[data['ori_sofa_24hours'] <= 5]

    # Mid SOFA
    df_test_orig_mid = data[data['ori_sofa_24hours'] > 5]
    df_test_orig_mid = df_test_orig_mid[df_test_orig_mid['ori_sofa_24hours'] < 15]

    # High SOFA
    df_test_orig_high = data[data['ori_sofa_24hours'] >= 15]

    def plot_individual_v_dis2(data, title, bootstrap_round = 200):
        mortality = data['mortality_hospital']
        acts_ai = data[ai_col]
        acts_phys = data[phys_col]

        diff = acts_phys - acts_ai
        df_diff = pd.DataFrame()
        df_diff['mort'] = mortality
        df_diff['diff'] = diff
        # x_s = sorted(set(df_diff['diff']))
        # res = {}
        # for k in x_s:
        #     res[k] = []
        # Fixed x-axis values
        x_s = [-3, -2, -1, 0, 1, 2, 3]

        # Initialize result dictionary
        #TODO: integrate this into make plot data dis 
        res = {k: [] for k in x_s}
        for i in range(bootstrap_round):
            if bootstrap_round == 1:
                df_index = df_diff.index.tolist()
            else:
                df_index = np.random.choice(df_diff.index,replace=True, size = len(df_diff))
            aa = df_diff.loc[df_index].groupby('diff').apply(lambda dt: dt['mort'].mean())
            for k in x_s:
                res[k].append(aa.get(k, np.nan))  # Use np.nan for missing categories
        
        res_025, res_500, res_975 = [], [], []

        for k in (x_s):
            cur = np.percentile(res[k], [2.5, 50, 97.5]) 
            res_025.append(cur[0])
            res_500.append(cur[1])
            res_975.append(cur[2])

        f, ax = plt.subplots(1, 1, sharex='col', sharey='row', figsize = (4.5,4))
        ax.plot(x_s,res_500, color='brown', lw=1.5, ls='-', ms=4)
        ax.fill_between(x_s,res_025, res_975, color='brown', alpha=0.6)
        ax.set_xticks(x_s)
        ax.grid(True)
        plt.xlabel('Phys action - Model Action', fontsize=17)
        plt.ylabel('Mortality', fontsize=17)
        plt.title('Difference in Intervention', fontsize=18)
        f.savefig(res_dir +title+'_Action_vs_mortality.png',dpi = 300)
        plt.close(f)
        #return f
        
    plot_individual_v_dis2(data, name + '_All SOFA')
    # plot_individual_v_dis2(df_test_orig_low, 'Low SOFA')
    # plot_individual_v_dis2(df_test_orig_mid, 'Medium SOFA')
    # plot_individual_v_dis2(df_test_orig_high,'High SOFA')
    

def compute_final_cardio_only(master_action, iv_only_ai_action, vaso_only_ai_action, iv_dmix_action, 
                              vaso_dmix_action, q_ai_iv, q_ai_vaso, q_ai_dmix):
    
    if master_action ==1: # iv only
        iv = iv_only_ai_action
        vaso = 0
        q_val = q_ai_iv

    elif master_action == 2: # vaso only
        iv = 0
        vaso = vaso_only_ai_action
        q_val = q_ai_vaso
    
    elif master_action == 3: # iv vaso mixed
        iv = iv_dmix_action
        vaso = vaso_dmix_action
        q_val = q_ai_dmix

    else:
        iv = None
        vaso = None
        q_val = None

    #return s1, s2, s3, q_val
    return pd.Series([int(iv), int(vaso), q_val])


def compute_organs_from_root(action):
    if action == 0:#no action
        neuro = 0
        cardio = 0 
        renal = 0
    elif action ==1: 
        neuro = 1
        cardio = 0 
        renal = 0
    elif action == 2: 
        neuro = 0
        cardio = 1 
        renal = 0
    elif action == 3: 
        neuro = 0
        cardio = 0 
        renal = 1
    elif action == 4: 
        neuro = 1
        cardio = 1 
        renal = 0
    elif action == 5: 
        neuro = 1
        cardio = 0 
        renal = 1
    elif action == 6: 
        neuro = 0
        cardio = 1 
        renal = 1
    elif action == 7: 
        neuro = 1
        cardio = 1 
        renal = 1

    return neuro,cardio,renal


def compute_treatments_from_neuro(action):
    if action ==1: 
        s1 = 1
        s2 = 0 
        s3 = 0
    elif action == 2: 
        s1 = 0
        s2 = 1 
        s3 = 0
    elif action == 3: 
        s1 = 0
        s2 = 0 
        s3 = 1
    elif action == 4: 
        s1 = 1
        s2 = 1 
        s3 = 0
    elif action == 5: 
        s1 = 1
        s2 = 0 
        s3 = 1
    elif action == 6: 
        s1 = 0
        s2 = 1 
        s3 = 1
    elif action == 7: 
        s1 = 1
        s2 = 1 
        s3 = 1
    return s1,s2,s3

def compute_treatments_from_cardio(action):
    if action ==1: 
        iv = 1
        vaso = 0 
    elif action == 2: 
        iv = 0
        vaso = 1 
    elif action == 3: 
        iv = 0
        vaso = 0 
    return iv, vaso

def compute_treatments_from_renal(action):
    if action ==1: 
        diuretics = 1 
        dialysis = 0 
    elif action == 2: 
        diuretics = 0 
        dialysis = 1 
    return diuretics, dialysis


def compute_final_action(neuro_active,cardio_active,renal_active,
s1_active,s2_active,s3_active,iv_active,vaso_active,diuretics_active,dialysis_active,
s1_dose, s2_dose, s3_dose, iv_dose, vaso_dose, diuretics_dose):
    if (neuro_active ==0) & (cardio_active ==0) & (renal_active ==0): 
        s1 = 0
        s2 = 0 
        s3 = 0
        iv = 0
        vaso = 0
        diuretics = 0
        dialysis = 0
    if (neuro_active ==1): 
        if s1_active ==1:
            s1 = s1_dose
            s1_treatment = 1
        else: 
            s1 = 0
            s1_treatment = 0
        if s2_active ==1:
            s2 = s2_dose
            s2_treatment = 1
        else:
            s2 = 0
            s2_treatment = 0
        if s3_active ==1:
            s3 = s3_dose
            s3_treatment = 1
        else:
            s3 = 0
            s3_treatment =0
    else: 
        s1_treatment = 0
        s2_treatment = 0
        s3_treatment = 0
        s1 = 0
        s2 = 0
        s3 = 0

    if (cardio_active ==1): 
        if iv_active ==1:
            iv = iv_dose
            iv_treatment = 1
        else:
            iv = 0
            iv_treatment = 0 
        if vaso_active ==1: 
            vaso = vaso_dose
            vaso_treatment = 1
        else:
            vaso =0
            vaso_treatment = 0
    else: 
        iv_treatment = 0
        vaso_treatment = 0
        iv = 0 
        vaso = 0

    if (renal_active ==1): 
        if diuretics_active ==1:
            diuretics = diuretics_dose 
            diuretics_treatment =1
        else:
            diuretics = 0
            diuretics_treatment = 0
        if dialysis_active ==1: 
            dialysis = 1
        else:
            dialysis =0
    else:
        diuretics = 0
        diuretics_treatment = 0
        dialysis = 0

    return s1,s2,s3,iv,vaso,diuretics,dialysis, s1_treatment,s2_treatment, s3_treatment, iv_treatment, vaso_treatment, diuretics_treatment


def cwpdis_ess_eval(df, phys_action, ai_action):
    df = df[:]

    df = df.sort_values(by = ['stay_id','step_id'])
    data = df.copy()
    data['step_id'] = pd.to_numeric(df['step_id'], downcast='integer')
    data['concordant'] = data.apply(lambda x: (x[phys_action] == x[ai_action]),axis = 1)

    def cal_pnt(dt):
        dt['conc_cumsum'] = dt['concordant'].cumsum()
        dt['pnt'] = (dt['conc_cumsum'] == (dt['step_id'] + 1))+0
        return dt
    
    # tag pnt
    data = data.groupby('stay_id').apply(cal_pnt)
    v_cwpdis = 0
    for t in range(1, max(data['step_id'])+1):
        tmp = data[data['step_id'] == t-1]
        if sum(tmp['concordant']) > 0:
            v_cwpdis += 0.99**t * (sum(tmp['reward']*tmp['concordant'])/sum(tmp['concordant']))

    ess = sum(data['concordant'])

    print("CWPDIS: " + str(round(v_cwpdis,3)))
    print("ESS: " + str(round(ess,3)))

    return v_cwpdis, ess



inv_action_map_125 = {}
count = 0
for i in range(5):
    for j in range(5):
        for k in range(5):
            inv_action_map_125[count] = [i,j,k]
            count += 1

def mixed_only_mapping_reverse_neuro(input_list,inv_action_map = inv_action_map_125):

    mapped_values = [inv_action_map[x] for x in input_list]
    return(mapped_values)


def plot_all_v_dis_validate_neuro(mortality, a_ai,a_phys, inv_action_map = inv_action_map_125):
    decoded_actions = [inv_action_map[code] for code in a_ai]
    s1, s2, s3 = zip(*decoded_actions)
    decoded_actions_phys = [inv_action_map[code] for code in (a_phys)] 
    acts_phys_s1, acts_phys_s2, acts_phys_s3 = zip(*decoded_actions_phys)
    diff_s1 = acts_phys_s1 - np.array(s1)
    diff_s2 = acts_phys_s2 - np.array(s2)
    diff_s3 = acts_phys_s3 - np.array(s3)

    df_diff = pd.DataFrame()
    df_diff['mort'] = mortality
    df_diff['diff_s1'] = diff_s1
    df_diff['diff_s2'] = diff_s2
    df_diff['diff_s3'] = diff_s3

    def make_plot_data_dis(df_diff, name, bootstrap_round=200):
        x_s = [-3,-2, -1, 0, 1, 2, 3]

        # Initialize result dictionary
        res = {k: [] for k in x_s}
        for i in range(bootstrap_round):
            if bootstrap_round == 1:
                df_index = df_diff.index.tolist()
            else:
                df_index = np.random.choice(df_diff.index,replace=True, size = len(df_diff))
            aa = df_diff.loc[df_index].groupby(f'diff_{name}').apply(lambda dt: dt['mort'].mean())
            for k in x_s:
                res[k].append(aa.get(k, np.nan))  # Use np.nan for missing categories
        
        res_025, res_500, res_975 = [], [], []

        for k in (x_s):
            cur = np.percentile(res[k], [2.5, 50, 97.5]) 
            res_025.append(cur[0])
            res_500.append(cur[1])
            res_975.append(cur[2])
        return x_s, res_025, res_500, res_975

    x_s_s1, res_025_s1, res_500_s1, res_975_s1 = make_plot_data_dis(df_diff, 's1')
    x_s_s2, res_025_s2, res_500_s2, res_975_s2 = make_plot_data_dis(df_diff, 's2')
    x_s_s3, res_025_s3, res_500_s3, res_975_s3 = make_plot_data_dis(df_diff, 's3')
    
    f, ((ax1, ax2, ax3)) = plt.subplots(1, 3, sharex='col', sharey='row', figsize = (15,4))
    f.set_facecolor('white')
    ax1.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax2.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax3.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax1.tick_params(axis='both', which='major', pad=0)
    ax2.tick_params(axis='both', which='major', pad=0)
    ax3.tick_params(axis='both', which='major', pad=0)
    
    ax1.plot(x_s_s1, res_500_s1, color='b')
    ax1.fill_between(x_s_s1,res_025_s1, res_975_s1, color='lightblue')
    t =  "Difference in s1"
    ax1.set_title(t)
    ax1.set_xticks(x_s_s1)
    ax1.grid()

    ax2.plot(x_s_s2, res_500_s2, color='g')
    ax2.fill_between(x_s_s2,res_025_s2, res_975_s2, color='palegreen')
    t = "Difference in s2"
    ax2.set_title(t)
    ax2.set_xticks(x_s_s2)
    ax2.grid()

    ax3.plot(x_s_s3, res_500_s3, color='r')
    ax3.fill_between(x_s_s3,res_025_s3, res_975_s3, color='lightsalmon')
    t = "Difference in s3"
    ax3.set_title(t)
    ax3.set_xticks(x_s_s3)
    ax3.grid()

    f.text(0.27, 0.01, 'Phys - AI', ha='center', fontsize=18)
    f.text(0.52, 0.01, 'Phys - AI', ha='center', fontsize=18)
    f.text(0.8, 0.01, 'Phys - AI', ha='center', fontsize=18)
    f.text(0.05, 0.5, 'Mortality', va='center', rotation='vertical', fontsize = 20)
    
    SMALL_SIZE = 12
    MEDIUM_SIZE = 15
    BIGGER_SIZE = 18


#     plt.rc('axes', titlesize=SMALL_SIZE)     # fontsize of the axes title
#     plt.rc('axes', labelsize=SMALL_SIZE)    # fontsize of the x and y labels
    plt.rc('xtick', labelsize=MEDIUM_SIZE)    # fontsize of the tick labels
    plt.rc('ytick', labelsize=MEDIUM_SIZE)    # fontsize of the tick labels

    ax1.title.set_fontsize(20)
    ax2.title.set_fontsize(20)
    ax3.title.set_fontsize(20)
    #f.savefig(res_dir +title+'_Action_vs_mortality_neuro.png',dpi = 300)
    plt.close(f)
    return f


inv_action_map_25 = {}
count = 0
for i in range(5):
    for j in range(5):
        inv_action_map_25[count] = [i,j]
        count += 1

def plot_all_v_dis_validate_cardio(mortality, a_ai,a_phys, inv_action_map = inv_action_map_25):
    deeprl2_actions = a_ai 
    decoded_actions = [inv_action_map[code] for code in deeprl2_actions]
    iv,vaso = zip(*decoded_actions)
    decoded_actions_phys = [inv_action_map[code] for code in (a_phys)] 
    acts_phys_iv, acts_phys_vaso = zip(*decoded_actions_phys)
    diff_iv = acts_phys_iv - np.array(iv)
    diff_vaso = acts_phys_vaso - np.array(vaso)

    df_diff = pd.DataFrame()
    df_diff['mort'] = mortality
    df_diff['diff_iv'] = diff_iv
    df_diff['diff_vaso'] = diff_vaso

    def make_plot_data_dis(df_diff, name, bootstrap_round=200):
        x_s = [-4, -3,-2, -1, 0, 1, 2, 3, 4]

        # Initialize result dictionary
        res = {k: [] for k in x_s}
        for i in range(bootstrap_round):
            if bootstrap_round == 1:
                df_index = df_diff.index.tolist()
            else:
                df_index = np.random.choice(df_diff.index,replace=True, size = len(df_diff))
            aa = df_diff.loc[df_index].groupby(f'diff_{name}').apply(lambda dt: dt['mort'].mean())
            for k in x_s:
                res[k].append(aa.get(k, np.nan))  # Use np.nan for missing categories
        
        res_025, res_500, res_975 = [], [], []

        for k in (x_s):
            cur = np.percentile(res[k], [2.5, 50, 97.5]) 
            res_025.append(cur[0])
            res_500.append(cur[1])
            res_975.append(cur[2])
        return x_s, res_025, res_500, res_975

    x_s_iv, res_025_iv, res_500_iv, res_975_iv = make_plot_data_dis(df_diff, 'iv')
    x_s_vaso, res_025_vaso, res_500_vaso, res_975_vaso = make_plot_data_dis(df_diff, 'vaso')    

    f, ((ax1, ax2)) = plt.subplots(1, 2, sharex='col', sharey='row', figsize = (15,4))
    f.set_facecolor('white')
    ax1.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax2.yaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    ax1.tick_params(axis='both', which='major', pad=0)
    ax2.tick_params(axis='both', which='major', pad=0)
    
    ax1.plot(x_s_iv, res_500_iv, color='b')
    ax1.fill_between(x_s_iv,res_025_iv, res_975_iv, color='lightblue')
    t =  "Difference in IV"
    ax1.set_title(t)
    ax1.set_xticks(x_s_iv)
    ax1.grid()

    ax2.plot(x_s_vaso, res_500_vaso, color='g')
    ax2.fill_between(x_s_vaso,res_025_vaso, res_975_vaso, color='palegreen')
    t = "Difference in Vaso"
    ax2.set_title(t)
    ax2.set_xticks(x_s_vaso)
    ax2.grid()


    f.text(0.27, 0.01, 'Phys - AI', ha='center', fontsize=18)
    f.text(0.52, 0.01, 'Phys - AI', ha='center', fontsize=18)
    f.text(0.05, 0.5, 'Mortality', va='center', rotation='vertical', fontsize = 20)
    
    SMALL_SIZE = 12
    MEDIUM_SIZE = 15
    BIGGER_SIZE = 18


#     plt.rc('axes', titlesize=SMALL_SIZE)     # fontsize of the axes title
#     plt.rc('axes', labelsize=SMALL_SIZE)    # fontsize of the x and y labels
    plt.rc('xtick', labelsize=MEDIUM_SIZE)    # fontsize of the tick labels
    plt.rc('ytick', labelsize=MEDIUM_SIZE)    # fontsize of the tick labels

    ax1.title.set_fontsize(20)
    ax2.title.set_fontsize(20)
    #f.savefig(res_dir +title+'_Action_vs_mortality_cardio.png',dpi = 300)
    plt.close(f)
    return f



def plot_individual_v_renal(mortality, acts_ai, acts_phys, color, quantiles=4, bootstrap_round = 200):
    np.random.seed(0)
    diff = acts_phys - acts_ai
    df_diff = pd.DataFrame()
    df_diff['mort'] = mortality
    df_diff['diff'] = diff
    # x_s = sorted(set(df_diff['diff']))
    # res = {}
    # for k in x_s:
    #     res[k] = []
    # Fixed x-axis values
    if quantiles ==4:
        x_s = [-3, -2, -1, 0, 1, 2, 3]

    elif quantiles ==2:
        x_s = [-1, 0, 1]
    elif quantiles == 5:
        x_s = [-4,-3, -2, -1, 0, 1, 2, 3, 4]

    # Initialize result dictionary
    #TODO: integrate this into make plot data dis 
    res = {k: [] for k in x_s}
    for i in range(bootstrap_round):
        if bootstrap_round == 1:
            df_index = df_diff.index.tolist()
        else:
            df_index = np.random.choice(df_diff.index,replace=True, size = len(df_diff))
        aa = df_diff.loc[df_index].groupby('diff').apply(lambda dt: dt['mort'].mean())
        for k in x_s:
            res[k].append(aa.get(k, np.nan))  # Use np.nan for missing categories
    
    res_025, res_500, res_975 = [], [], []

    for k in (x_s):
        cur = np.percentile(res[k], [2.5, 50, 97.5]) 
        res_025.append(cur[0])
        res_500.append(cur[1])
        res_975.append(cur[2])

    f, ax = plt.subplots(1, 1, sharex='col', sharey='row', figsize = (4.5,4))
    ax.plot(x_s,res_500, color=color, lw=1.5, ls='-', ms=4)
    ax.fill_between(x_s,res_025, res_975, color=color, alpha=0.6)
    ax.set_xticks(x_s)
    ax.grid(True)
    # plt.xlabel('Phys action - Model action', fontsize=17)
    # plt.ylabel('Mortality', fontsize=17)
    plt.title('Diuretics', fontsize=18)
    plt.close(f)
    return f


def compute_final_neuro_only(master_action, s1_only_action, s2_only_action, s3_only_action,
                             s1_dmix_action,s2_dmix_action,s3_dmix_action,
                            q_ai_s1, q_ai_s2, q_ai_s3, q_ai_dmix):
    
    if master_action ==1: # s1 only
        s1 = s1_only_action
        s2 = 0
        s3 = 0
        q_val = q_ai_s1

    elif master_action == 2: # s2 only
        s1 = 0
        s2 = s2_only_action
        s3 = 0
        q_val = q_ai_s2
    
    elif master_action == 3: # s3 only
        s1 = 0
        s2 = 0
        s3 = s3_only_action
        q_val = q_ai_s3
    
    elif master_action == 4: # s1,s2,s3
        s1 = s1_dmix_action
        s2 = s2_dmix_action
        s3 = s3_dmix_action
        q_val = q_ai_dmix

    else:
        s1 = None
        s2 = None
        s3 = None
        q_val = None

    #return s1, s2, s3, q_val
    return pd.Series([int(s1), int(s2), int(s3), q_val])



def get_q_dosage_phys(master_action, s1_quant, s2_quant, s3_quant, 
                              iv_quant, vaso_quant, q_no_action, q_s1_only,
                              q_s2_only, q_s3_only, q_neuro_dmix,q_iv_only, q_vaso_only,
                              q_cardio_dmix, q_renal, q_qmix,):
    
    if master_action ==0: 
        q = q_no_action
    elif master_action == 1:  # neuro only
        if s1_quant >0 & s2_quant ==0 & s3_quant ==0:
            q = q_s1_only
        elif s1_quant == 0 & s2_quant >0 & s3_quant ==0:
            q = q_s2_only
        elif s1_quant ==0 & s2_quant ==0 & s3_quant >0:
            q = q_s3_only
        else:
            q = q_neuro_dmix
    
    elif master_action == 2:  #cardio only
        if iv_quant >0 & vaso_quant ==0:
            q = q_iv_only
        elif iv_quant ==0 & vaso_quant >0:
            q = q_vaso_only
        else:
            q = q_cardio_dmix

    elif master_action == 3:  #renal only
        q = q_renal

    elif master_action == 4:
        q = q_qmix

    return q




def normalize_df(df):
    """
    Normalize current and next-state columns while leaving non-state columns
    such as action labels untouched.

    Returns
    -------
    df : pd.DataFrame
        Normalized dataframe.
    """
    df = df.copy()

    def existing(cols):
        return [c for c in cols if c in df.columns]

    def min_max_scale_columns(df, columns):
        """
        Applies min-max scaling to specified current columns and their next_ counterparts
        using the min and max of the current column only.
        """
        df_scaled = df.copy()

        for col in existing(columns):
            next_col = "next_" + col

            df_scaled[col] = pd.to_numeric(df_scaled[col], errors="coerce")
            if next_col in df_scaled.columns:
                df_scaled[next_col] = pd.to_numeric(df_scaled[next_col], errors="coerce")

            min_val = df_scaled[col].min()
            max_val = df_scaled[col].max()

            if pd.isna(min_val) or pd.isna(max_val) or max_val == min_val:
                df_scaled[col] = 0.0
                if next_col in df_scaled.columns:
                    df_scaled[next_col] = 0.0
            else:
                df_scaled[col] = (df_scaled[col] - min_val) / (max_val - min_val)
                if next_col in df_scaled.columns:
                    df_scaled[next_col] = (df_scaled[next_col] - min_val) / (max_val - min_val)

        return df_scaled

    # ------------------------------------------------------------
    # Preserve original values needed for rewards/evaluation
    # ------------------------------------------------------------
    preserve_map = {
        "lactate": "ori_lactate",
        "age": "ori_age",
        "mbp": "ori_mbp",
        "sofa_24hours": "ori_sofa_24hours",
        "shock_index": "ori_shock_index",
        "elixhauser_vanwalraven": "ori_elixhauser",
        "next_lactate": "next_ori_lactate",
        "next_mbp": "next_ori_mbp",
        "next_sofa_24hours": "next_ori_sofa_24hours",
        "creatinine": "ori_creatinine",
        "next_creatinine": "next_ori_creatinine",
        "gcs": "ori_gcs",
        "next_gcs":"next_ori_gcs",
        "rass": "ori_rass",
        "next_rass": "next_ori_rass",
        "urine_output": "ori_urine_output",
        "next_urine_output": "next_ori_urine_output",

    }

    for src, dst in preserve_map.items():
        if src in df.columns:
            df[dst] = df[src]

    # ------------------------------------------------------------
    # State columns
    # ------------------------------------------------------------
    state_cols = setting.state_col
    state_cols = existing(state_cols)

    # Rate-of-change columns
    roc_cols = [c + "_roc" for c in state_cols]

    non_roc = [
        "MechVent", "readmission", "rrt", "burns", "ckd", "diabetes",
        "sepsis3", "trauma", "age", "gender", "elixhauser_vanwalraven",
        "bloc", "vaso_vol", "iv_fluids",
    ]
    non_roc = [c + "_roc" for c in non_roc]

    roc_cols = sorted(list(set(roc_cols) - set(non_roc)))
    roc_cols = existing(roc_cols)

    norm_fields = [
        "age", "sirs", "gcs", "heartrate", "sbp", "mbp", "dbp",
        "respiratoryrate", "temperature", "potassium", "sodium",
        "chloride", "glucose", "magnesium", "calcium", "weight",
        "hemoglobin", "pH", "baseexcess", "bicarbonate", "sofa_24hours",
        "albumin", "ionized_calcium", "elixhauser_vanwalraven", "co2",
    ]
    norm_fields = existing(norm_fields) + roc_cols

    lognorm_fields = [
        "bun", "creatinine", "alt", "ast", "bilirubin_total", "wbc",
        "output_total", "urine_output", "shock_index", "pao2fio2ratio",
        "lactate", "pao2", "paco2", "ptt", "platelet", "pt", "inr",
    ]
    lognorm_fields = existing(lognorm_fields)

    minmax_fields = existing(["bloc", "spo2", "gcs", "fio2", "sofa_24hours", "rass","sas"])

    # ------------------------------------------------------------
    # Z-score normal columns using current-column statistics
    # and apply same stats to next_ columns
    # ------------------------------------------------------------
    for col in norm_fields:
        next_col = "next_" + col

        df[col] = pd.to_numeric(df[col], errors="coerce")

        if next_col in df.columns:
            df[next_col] = pd.to_numeric(df[next_col], errors="coerce")

        mean = df[col].mean()
        std = df[col].std()

        if pd.isna(std) or std == 0:
            df[col] = 0.0
            if next_col in df.columns:
                df[next_col] = 0.0
        else:
            df[col] = (df[col] - mean) / std
            if next_col in df.columns:
                df[next_col] = (df[next_col] - mean) / std

    # ------------------------------------------------------------
    # Log-transform then z-score log-normal columns
    # using current-column statistics
    # ------------------------------------------------------------
    for col in lognorm_fields:
        next_col = "next_" + col

        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col] = np.log(0.001 + df[col].clip(lower=0))

        if next_col in df.columns:
            df[next_col] = pd.to_numeric(df[next_col], errors="coerce")
            df[next_col] = np.log(0.001 + df[next_col].clip(lower=0))

        mean = df[col].mean()
        std = df[col].std()

        if pd.isna(std) or std == 0:
            df[col] = 0.0
            if next_col in df.columns:
                df[next_col] = 0.0
        else:
            df[col] = (df[col] - mean) / std
            if next_col in df.columns:
                df[next_col] = (df[next_col] - mean) / std

    # ------------------------------------------------------------
    # Min-max scale selected columns after z-score/log transforms,
    # matching your original behavior.
    # ------------------------------------------------------------
    df = min_max_scale_columns(df, minmax_fields)

    # ------------------------------------------------------------
    # Replace next-state values with 0 for terminal rows,
    # but only for state next_ columns, not every next_ column.
    # ------------------------------------------------------------
    next_state_cols = []
    for col in state_cols + roc_cols:
        next_col = "next_" + col
        if next_col in df.columns:
            next_state_cols.append(next_col)

    if "done" in df.columns and len(next_state_cols) > 0:
        df.loc[df["done"] == 1, next_state_cols] = 0.0

    # ------------------------------------------------------------
    # Mean-impute NaN / inf only in state columns and next-state columns.
    # This intentionally does not touch action-label columns.
    # ------------------------------------------------------------
    state_impute_cols = sorted(set(state_cols + roc_cols + next_state_cols))

    for col in state_impute_cols:
        if col not in df.columns:
            continue

        df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)

        vals = df[col].to_numpy()
        mask = df[col].isna() | np.isinf(vals)

        if mask.any():
            mean_val = df.loc[~mask, col].mean()

            if pd.isna(mean_val):
                mean_val = 0.0

            df.loc[mask, col] = mean_val
            print(
                f"Column '{col}': replaced {mask.sum()} NaN/±inf values "
                f"with mean = {mean_val:.4f}"
            )

    return df




root_action_map = {
    0: (0, 0, 0),
    1: (0, 0, 1),
    2: (0, 1, 0),
    3: (0, 1, 1),
    4: (1, 0, 0),
    5: (1, 0, 1),
    6: (1, 1, 0),
    7: (1, 1, 1),
}

neuro_action_map = {
    0: (1, 0),  # S1 only
    1: (0, 1),  # S2 only
    2: (1, 1),  # S1 + S2
}


cardio_action_map = {
    0: (1, 0),  # IV only
    1: (0, 1),  # Vaso only
    2: (1, 1),  # IV + Vaso
}
import pandas as pd


cardio_action_map = {
    0: (1, 0),  # IV only
    1: (0, 1),  # Vaso only
    2: (1, 1),  # IV + Vaso
}


def expand_action_to_binary(
    df,
    action_col,
    action_map,
    output_cols,
    missing_value=None,
):
    vector_length = len(next(iter(action_map.values())))

    if missing_value is None:
        missing_value = tuple([0] * vector_length)

    if len(output_cols) != vector_length:
        raise ValueError(
            f"Expected {vector_length} output columns but got {len(output_cols)}"
        )

    if len(missing_value) != vector_length:
        raise ValueError(
            f"Expected missing_value of length {vector_length} but got {len(missing_value)}"
        )

    expanded = df[action_col].map(action_map)
    expanded = expanded.apply(lambda x: missing_value if pd.isna(x) else x)

    for i, col in enumerate(output_cols):
        df[col] = expanded.apply(lambda x: x[i])

    return df