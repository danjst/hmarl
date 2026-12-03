import random
import pandas as pd
import numpy as np
import torch
import argparse
from policy_main import *
from trainer import *
import setting
from networks import *
from utils_main import *
from dataset_discrete import *
import os
from torch.utils.data import DataLoader
import shutil
import glob
from pathlib import Path
from eval_funcs import * 


def eval_policy(args):
    
    if args.dataset == 'mimic':
        normalized_df = pd.read_csv('./data/mimic_normalized_2026.csv')
        base_df = normalized_df[['row_id', 'stay_id', 'step_id', 'time','train_test', 'done', 'reward_mortality_hospital',
                            'iv_quantile','vaso_quantile','s1_quantile','s2_quantile','diuretics_quantile','dialysis',
                            'MechVent',
                        'ori_creatinine','ori_elixhauser', 'ori_age','ori_shock_index','ori_lactate',
                        'ori_gcs','ori_sofa_24hours', 'mortality_hospital']]
    elif args.dataset == 'amsterdam':
        normalized_df = pd.read_csv( "./data/amsterdam_normalized_2026.csv")
        base_df = normalized_df[['row_id', 'stay_id', 'step_id', 'time','train_test', 'done', 'reward_mortality_hospital',
                                'iv_quantile','vaso_quantile','s1_quantile','s2_quantile','diuretics_quantile','dialysis',
                                'MechVent',
                            'ori_creatinine','ori_age','ori_shock_index','ori_lactate',
                            'ori_gcs','ori_sofa_24hours', 'mortality_hospital']]
        
        # create compatible amsterdam option (amsterdam using mimic stats for normalization and discretization)
    
    if args.dataset == 'mimic':
        prefix = ''
    elif args.dataset == 'amsterdam':
        prefix = 'amsterdam'
            
    if args.model == 'hmarl':

        root_result = pd.read_csv('./data/' + prefix + '/result_root.csv')
        cardio_result = pd.read_csv('./data/' + prefix + '/result_cardio.csv')
        neuro_result = pd.read_csv('./data/' + prefix + '/result_neuro.csv')
        renal_result = pd.read_csv('./data/' + prefix + '/result_renal.csv')
        iv_result = pd.read_csv('./data/' + prefix + '/result_iv.csv')
        vaso_result = pd.read_csv('./data/' + prefix + '/result_vaso.csv')
        s1_result = pd.read_csv('./data/' + prefix + '/result_s1.csv')
        s2_result = pd.read_csv('./data/' + prefix + '/result_s2.csv')

        root_df = root_result[['root_action','root_action_ai']]
        cardio_df = cardio_result[['cardio_action','cardio_action_ai']]
        neuro_df = neuro_result[['neuro_action','neuro_action_ai']]
        renal_df = renal_result[['renal_action','renal_action_ai']]
        iv_df = iv_result[['iv_action','iv_action_ai']]
        vaso_df = vaso_result[['vaso_action','vaso_action_ai']]
        s1_df = s1_result[['s1_action','s1_action_ai']]
        s2_df = s2_result[['s2_action','s2_action_ai']]

        eval_df = pd.concat([base_df, root_df,cardio_df, neuro_df, renal_df, iv_df, vaso_df, s1_df, s2_df], axis=1)

        eval_df = build_final_hierarchy_actions(eval_df)
        
        eval_df_test = eval_df[eval_df.train_test=='test']
        eval_df_test.reset_index(inplace=True,drop=True)
        
        final_table, distance_summary, concordance_summary, models, datasets = (
        run_multi_policy_regression_table(
            eval_df_test,
            # policy_names=["hmarl", "random", "random_freq", "hmarl_perm", "hmarl_strat_perm"],
            policy_names=["hmarl"],
            outcome_col="mortality_hospital",
            distance_mode="joint",
            zscore_distances=False,
            show_distance_results_only=True,
        )
    )

        if args.save_eval_df:
            path = './result/' + prefix + '/eval_df.csv'
                
            eval_df.to_csv(path, encoding = 'gb18030', index=False)

            
    elif args.model=='flat':
        eval_df = pd.read_csv('./data/result_flat.csv')
        lookup = pd.read_csv('./data/lookup.csv')
        
        decoded = pd.merge(
        pd.DataFrame({"joint_action_compact": eval_df['flat_action_ai']}),
        lookup.rename(
            columns={"compact_action": "joint_action_compact"}
        ),
        on="joint_action_compact",
        how="left")


        # decode renal
        renal = decoded["renal"].to_numpy()

        decoded["diuretics"] = np.where(
            (renal >= 1) & (renal <= 4),
            renal,
            0,
        ).astype(np.int8)

        decoded["dialysis"] = (renal == 5).astype(np.int8)

        decoded = decoded.rename(columns={'renal': 'flat_renal', 's2': 'flat_s2','s1': 'flat_s1',
                                        'vaso':'flat_vaso','iv':'flat_iv','diuretics':'flat_diuretics',
                                        'dialysis':'flat_dialysis'})

        eval_df = pd.concat([eval_df, decoded[['flat_renal','flat_s2','flat_s1','flat_vaso','flat_iv','flat_diuretics','flat_dialysis']]], axis=1)

        eval_df_test = eval_df[eval_df.train_test=='test']
        eval_df_test.reset_index(inplace=True,drop=True)
        
        final_table, distance_summary, concordance_summary, models, datasets = (
        run_multi_policy_regression_table(
            eval_df,
            policy_names=["flat"],
            outcome_col="mortality_hospital",
            distance_mode="joint",
            zscore_distances=False,
            show_distance_results_only=True,))
    
    elif args.model == 'independent':
        

        renal_result = pd.read_csv('./data/' + prefix + '/result_renal_full.csv')
        iv_result = pd.read_csv('./data/' + prefix + '/result_iv_full.csv')
        vaso_result = pd.read_csv('./data/' + prefix + '/result_vaso_full.csv')
        s1_result = pd.read_csv('./data/' + prefix + '/result_s1_full.csv')
        s2_result = pd.read_csv('./data/' + prefix + '/result_s2_full.csv')


        renal_df = renal_result[['renal_full_action_ai']]
        iv_df = iv_result[['iv_full_action_ai']]
        vaso_df = vaso_result[['vaso_full_action_ai']]
        s1_df = s1_result[['s1_full_action_ai']]
        s2_df = s2_result[['s2_full_action_ai']]

        eval_df = pd.concat([base_df, renal_df, iv_df, vaso_df, s1_df, s2_df], axis=1)

        # decode renal
        renal = eval_df["renal_full_action_ai"].to_numpy()

        eval_df["independent_diuretics"] = np.where(
            (renal >= 1) & (renal <= 4),
            renal,
            0,
        ).astype(np.int8)

        eval_df["independent_dialysis"] = (renal == 5).astype(np.int8)

        eval_df = eval_df.rename(columns={'renal_full_action_ai': 'independent_renal', 's2_full_action_ai': 'independent_s2',
                                        's1_full_action_ai': 'independent_s1',
                                        'vaso_full_action_ai':'independent_vaso',
                                        'iv_full_action_ai':'independent_iv',})

        eval_df_test = eval_df[eval_df.train_test=='test']
        eval_df_test.reset_index(inplace=True,drop=True)
        
        final_table, distance_summary, concordance_summary, models, datasets = (
        run_multi_policy_regression_table(
            eval_df_test,
            policy_names=["independent"],
            outcome_col="mortality_hospital",
            distance_mode="joint",
            zscore_distances=False,
            show_distance_results_only=True,
        )
        )
        
        independent_uplot_data = eval_df[['row_id','independent_dialysis','independent_diuretics',
                    'independent_s1','independent_s2',
                 'independent_vaso', 'independent_iv']]
        independent_uplot_data.to_csv('./data/independent_uplot_data.csv', encoding = 'gb18030', index=False)

        
    elif args.model == 'organ':
        
        renal_result = pd.read_csv('./data/' + prefix + '/result_renal_full.csv')
        cardio_result = pd.read_csv('./data/' + prefix + '/result_cardio_organ.csv')
        neuro_result = pd.read_csv('./data/' + prefix + '/result_neuro_organ.csv')


        renal_df = renal_result[['renal_full_action_ai']]
        cardio_df = cardio_result[['cardio_organ_action_ai']]
        neuro_df = neuro_result[['neuro_organ_action_ai']]

        eval_df = pd.concat([base_df, renal_df, cardio_df, neuro_df], axis=1)


        #####################################################

        # --------------------------------------------------
        # Decode cardio_organ back to IV and vaso
        # --------------------------------------------------
        cardio = eval_df["cardio_organ_action_ai"].astype(int).to_numpy()

        eval_df["organ_iv"] = cardio // 5
        eval_df["organ_vaso"] = cardio % 5


        # --------------------------------------------------
        # Decode neuro_organ back to S1 and S2
        # --------------------------------------------------
        neuro = eval_df["neuro_organ_action_ai"].astype(int).to_numpy()

        eval_df["organ_s1"] = neuro // 5
        eval_df["organ_s2"] = neuro % 5

        # decode renal
        renal = eval_df["renal_full_action_ai"].to_numpy()

        eval_df["organ_diuretics"] = np.where(
            (renal >= 1) & (renal <= 4),
            renal,
            0,
        ).astype(np.int8)

        eval_df["organ_dialysis"] = (renal == 5).astype(np.int8)

        eval_df_test = eval_df[eval_df.train_test=='test']
        eval_df_test.reset_index(inplace=True,drop=True)
        final_table, distance_summary, concordance_summary, models, datasets = (
        run_multi_policy_regression_table(
            eval_df_test,
            policy_names=["organ"],
            outcome_col="mortality_hospital",
            distance_mode="joint",
            zscore_distances=False,
            show_distance_results_only=True,))

    if args.result_dir is None:
        if args.dataset == "mimic":
            result_dir = Path("./result")
        elif args.dataset == "amsterdam":
            result_dir = Path("./result/amsterdam")
    else:
        result_dir = Path(args.result_dir)

    result_dir.mkdir(parents=True, exist_ok=True)
    path = result_dir / f"{args.run_name}.csv"
    
    final_table.to_csv(path, encoding="gb18030", index=False)

    return final_table, distance_summary, concordance_summary



if __name__ == "__main__":
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_name", type=str, default='run_updated', help='run name')
    parser.add_argument("--model", type=str, default='hmarl', help='model type')
    parser.add_argument("--dataset", type=str, default='mimic', help='input dataset')
    parser.add_argument("--save_eval_df", type=to_bool, default=False, help='whether to save eval_df')
    parser.add_argument("--result_dir", type=str, default=None)
    
    args = parser.parse_args()  

    eval_policy(args)
    
    # print('eval complete')