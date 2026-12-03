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


def make_agent(network, input_size, output_size, hidden_size, optim, learning_rate, num_layers, embedding_size, device):
    if network == 'dueling_q':
        agent = DuelingNet(input_size, output_size, hidden_size, num_layers, embedding_size).to(device)
        agent_target = DuelingNet(input_size, output_size, hidden_size, num_layers, embedding_size).to(device)
    agent_target.load_state_dict(agent.state_dict())
    agent_target.eval()
    if optim == 'rms':
        optim = torch.optim.RMSprop(agent.parameters(), lr = learning_rate)
    elif optim == 'adam':
        optim = torch.optim.Adam(agent.parameters(), lr = learning_rate)
    return agent, agent_target, optim

def train_function(args):
    # seeds
    seed = args.seed
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    #attention = args.attention
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    

    run_name =  str(args.task) + '_cql-' + str(args.cql_alpha) + '_hs-' + str(args.hidden_size) + '_hl-' + str(args.hidden_layers) + '_bs-' + str(args.batch_size) + '_lr-' + str(args.lr) + '_seed-' +str(args.seed)

    # logger
    if args.wandb_on:
        logger = WandbLogger(args.proj_name, run_name, args.entity, args)
    else: 
        logger = None
    
    #device = "cuda:7" if torch.cuda.is_available() else "cpu"
    device = 'cpu'

    # load data
    df = pd.read_csv(args.data_path)
    # amsterdam_df = pd.read_csv('./data/processed_amsterdam.csv')
    
    if args.include_upstream_outputs == True:
        if (args.task == 'cardio') | (args.task == 'neuro'):
            substring = 'amsterdam'
            if substring.lower() in args.data_path.lower(): # if training data is amsterdam
                prefix = 'amsterdam'
            else:
                prefix = ''
                
            root_df = pd.read_csv('./data/' + prefix + '/result_root.csv')
            root_outputs = [col for col in root_df.columns if any(keyword in col for keyword in ['_k_', 'active'])]
            df = pd.merge(df, root_df[['row_id'] + root_outputs], on='row_id', how='left')
            
            # Create 'next' columns of upstream outputs
            next_cols = (
            df.groupby('stay_id')[root_outputs]
                .shift(-1)
                .fillna(0)
                .add_prefix('next_'))
            
            df = pd.concat([df, next_cols], axis=1)
            
            root_outputs_ai = [item for item in root_outputs if 'phys' not in item]
            
            # root_outputs_phys = [item for item in root_outputs if 'ai' not in item]

            state_cols = setting.state_col + root_outputs_ai
            # state_cols = setting.state_col + root_outputs_phys

            
        elif (args.task == 'iv') | (args.task =='vaso') | (args.task =='s1') | (args.task == 's2')| (args.task == 'renal'):
            substring = 'amsterdam'
            if substring.lower() in args.data_path.lower(): # if training data is amsterdam
                prefix = 'amsterdam'
            else:
                prefix = ''
            root_df = pd.read_csv('./data/' + prefix + '/result_root.csv')
            cardio_df = pd.read_csv('./data/' + prefix + '/result_cardio.csv')
            neuro_df = pd.read_csv('./data/' + prefix + '/result_neuro.csv')

            root_outputs = [col for col in root_df.columns if any(keyword in col for keyword in ['root_k_', 'active'])]
            cardio_outputs = [col for col in cardio_df.columns if any(keyword in col for keyword in ['cardio_k_', 'iv_active', 'vaso_active'])]
            neuro_outputs = [col for col in neuro_df.columns if any(keyword in col for keyword in ['neuro_k_', 's1_active','s2_active'])]
            
            df = pd.merge(df, root_df[['row_id'] + root_outputs], on='row_id', how='left')
            df = pd.merge(df, cardio_df[['row_id'] + cardio_outputs], on='row_id', how='left')
            df = pd.merge(df, neuro_df[['row_id'] + neuro_outputs], on='row_id', how='left')

            combined_outputs = root_outputs + cardio_outputs + neuro_outputs

            # Create 'next' columns of upstream outputs
            next_cols = (
            df.groupby('stay_id')[combined_outputs]
                .shift(-1)
                .fillna(0)
                .add_prefix('next_'))
            
            df = pd.concat([df, next_cols], axis=1)
            combined_outputs_ai = [item for item in combined_outputs if 'phys' not in item]
            # combined_outputs_phys = [item for item in combined_outputs if 'ai' not in item]
            
            # print(combined_outputs_phys)
            # print(combined_outputs_ai)

            state_cols = setting.state_col + combined_outputs_ai    
            # state_cols = setting.state_col + combined_outputs_phys       
    
            
        else:
            state_cols = setting.state_col
    else:
        state_cols = setting.state_col
        
    print('state space size: ' + str(len(state_cols)))
    
    test_df = df
    
    df = df[df[args.task + '_action'].notna()]

    eval_models, target_models, optimizers = {}, {}, {}

    state_size = len(state_cols)
    
    print ("TRAINING " + args.task)

    # reward_col = 'reward_mortality_hospital'
    
    # custom rewards
    if (args.task =='neuro') | (args.task =='s1') | (args.task =='s2') :
        # reward_col = 'reward_neuro_05'
        reward_col = 'reward_neuro_03'
        # reward_col = 'reward_neuro_02'
        
    elif (args.task =='renal'):
        # reward_col = 'reward_renal_05'
        reward_col = 'reward_renal_03'
        # reward_col = 'reward_renal_02'
        
    else: 
        reward_col = 'reward_mortality_hospital'

        
    if args.external_test:
        train_data = df
    else:
        train_data = df[df['train_test']=="train"] 
        
    # train_data = df
    train_data = train_data.reset_index(drop=True)
    train_buffer = BaseDataset(train_data, task=args.task, reward = reward_col, state_cols=state_cols)
    
    # if args.external_valid == True:
    #     valid_data = amsterdam_df

    # else:
    #     valid_data = df[df['train_test']=="test"] 
    #     valid_data = valid_data.reset_index(drop=True)
    
    valid_data = df[df['train_test']=="test"] 
    valid_data = valid_data.reset_index(drop=True)
    
    valid_buffer = BaseDataset(valid_data, task=args.task, reward = reward_col, state_cols=state_cols)
    
    train_dataloader = DataLoader(train_buffer, batch_size=args.batch_size, shuffle=False)
    #val_dataloader = DataLoader(train_buffer, batch_size=int(len(train_buffer)/100), shuffle=False)
    val_dataloader = DataLoader(valid_buffer, batch_size=int(len(valid_buffer)), shuffle=False)
    
    hidden_size = int(args.hidden_size)
    hidden_layers = int(args.hidden_layers)

    in_dim = state_size
    action_col = args.task + '_action'
    out_dim = len(np.unique(df[action_col]))
    
    
    eval_models["dueling_dqn"], target_models["dueling_dqn"], optimizers["dueling_dqn"] = make_agent('dueling_q', in_dim, out_dim, hidden_size, 'adam', args.lr, hidden_layers,args.embedding_k, device)

    policy = DQNPolicy(models = {'eval_models': eval_models,
                                    'target_models': target_models,}, 
                        optimizers = optimizers, cql_alpha = args.cql_alpha,
                        device=device, task = args.task, embedding_dim = args.embedding_k,
                        state_cols=state_cols)
    
    trainer = Trainer(policy = policy,
                logger = logger, 
                max_epoch = args.n_epochs,

    )
    trainer.train(train_dataloader, val_dataloader)

    result = trainer.test(test_df)


    # result_no_na = result[result[args.task + '_action'].notna()]
    # result_no_na = result_no_na.reset_index(drop=True)
    # print(len(result_no_na))
    
    # print("AI Actions")
    # print(np.unique(result_no_na[args.task + '_action_ai'],return_counts=True))

    # print("Phys Actions")
    # print(np.unique(result_no_na[args.task + '_action'],return_counts=True))

    # res_dt = q_vs_outcome(result_no_na,args.task)
    # quant_table = quant_eval(result_no_na, res_dt, args.task)
    # print(quant_table)


    path = Path('./sample_plots/' + args.task + '/')
    path.mkdir(parents=True, exist_ok=True)
        
    activation_cols = []
    
    if args.task == 'root':
        result = expand_action_to_binary(result, action_col="root_action_ai", action_map=root_action_map,
        output_cols=["cardio_active_ai","neuro_active_ai","renal_active_ai",],
        )
        
        result = expand_action_to_binary(result, action_col="root_action", action_map=root_action_map,
        output_cols=["cardio_active_phys","neuro_active_phys","renal_active_phys",],
        ) 
        
    elif args.task == 'cardio':
        
        result= expand_action_to_binary(result, action_col="cardio_action_ai", action_map=cardio_action_map,
        output_cols=["iv_active_ai", "vaso_active_ai",],)

        result= expand_action_to_binary(result, action_col="cardio_action", action_map=cardio_action_map,
        output_cols=["iv_active_phys", "vaso_active_phys",],)
        
    elif args.task == 'neuro':
        
        result= expand_action_to_binary(result, action_col="neuro_action_ai", action_map=neuro_action_map,
        output_cols=["s1_active_ai", "s2_active_ai",],)
        
        result= expand_action_to_binary(result, action_col="neuro_action", action_map=neuro_action_map,
        output_cols=["s1_active_phys", "s2_active_phys",],)
        
    if args.save_results==True:
        # plot_q_vs_mortality2(result['mortality_hospital'],result['q_phys_' + args.task],args.task ,res_dir)

        if args.save_policy_only:
            if any(x in args.task for x in ['root', 'cardio', 'neuro']):
                embedding_cols = [col for col in result.columns if '_k_' in col]
                activation_cols = [col for col in result.columns if '_active_' in col]

                result = result[['row_id', 'stay_id', 'step_id', 'time','train_test', 'done', reward_col, args.task + '_action',args.task + '_action_ai' , 'q_phys_' + args.task, 'q_ai_' + args.task] +
                                embedding_cols + activation_cols]
                
            elif (args.task =='flat'):
                result = result[['row_id', 'stay_id', 'step_id', 'time','train_test', 'done','mortality_hospital', reward_col, args.task + '_action',args.task + '_action_ai' , 'q_phys_' + args.task, 'q_ai_' + args.task,
                                 'iv_quantile','vaso_quantile','s1_quantile','s2_quantile','diuretics_quantile','dialysis']]

            else: 
                result = result[['row_id', 'stay_id', 'step_id', 'time','train_test', 'done', reward_col, args.task + '_action',args.task + '_action_ai' , 'q_phys_' + args.task, 'q_ai_' + args.task]]
            
            result = result.loc[:, ~result.columns.str.contains('next_')]

        df_name = 'result_' + args.task  + '.csv'

        substring = 'amsterdam'
        if substring.lower() in args.data_path.lower(): # if training data is amsterdam
            print('saving in amsterdam folder')
            result.to_csv(f'./data/amsterdam/' + df_name, encoding = 'gb18030', index=False)      
        else: 
            result.to_csv(f'./data/' + df_name, encoding = 'gb18030', index=False)



    if args.external_test:
        if (args.task == 'cardio') | (args.task == 'neuro') | (args.task == 'renal') | (args.task == 'iv') | (args.task == 'vaso') | (args.task == 's1') | (args.task == 's2'):
            external_df = pd.read_csv("./data/amsterdam_result.csv")
        else:
            external_df = pd.read_csv("./data/amsterdam_normalized_2026.csv") 
            
        external_result = trainer.test(external_df)

        if args.task == 'root':
            external_result = expand_action_to_binary(external_result, action_col="root_action_ai", action_map=root_action_map,
            output_cols=["cardio_active_ai","neuro_active_ai","renal_active_ai",],
            )
            external_result = expand_action_to_binary(external_result, action_col="root_action", action_map=root_action_map,
            output_cols=["cardio_active_phys","neuro_active_phys","renal_active_phys",],
            ) 
        elif args.task == 'cardio':
            external_result= expand_action_to_binary(external_result, action_col="cardio_action_ai", action_map=cardio_action_map,
            output_cols=["iv_active_ai", "vaso_active_ai",],)
            external_result= expand_action_to_binary(external_result, action_col="cardio_action", action_map=cardio_action_map,
            output_cols=["iv_active_phys", "vaso_active_phys",],) 
        elif args.task == 'neuro':
            external_result= expand_action_to_binary(external_result, action_col="neuro_action_ai", action_map=neuro_action_map,
            output_cols=["s1_active_ai", "s2_active_ai",],)
            external_result= expand_action_to_binary(external_result, action_col="neuro_action", action_map=neuro_action_map,
            output_cols=["s1_active_phys", "s2_active_phys",],)
                
        external_result.to_csv(f'./data/amsterdam_result.csv', encoding = 'gb18030', index=False)

        if (args.task =='flat'):
            external_result_policy_only = external_result[['row_id', 'stay_id', 'step_id', 'time','train_test', 'done','mortality_hospital', reward_col, args.task + '_action',args.task + '_action_ai' , 'q_phys_' + args.task, 'q_ai_' + args.task,
                                'iv_quantile','vaso_quantile','s1_quantile','s2_quantile','diuretics_quantile','dialysis']]

        else: 
            external_result_policy_only = external_result[['row_id', 'stay_id', 'step_id', 'time','train_test', 'done', reward_col, args.task + '_action',args.task + '_action_ai' , 'q_phys_' + args.task, 'q_ai_' + args.task]]
            
        external_result_policy_only = external_result_policy_only.loc[:, ~external_result_policy_only.columns.str.contains('next_')]
        
        external_result_policy_only.to_csv(f'./data/amsterdam/result_' + args.task + '.csv', encoding = 'gb18030', index=False)



if __name__ == "__main__":
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, default='eval', help='the task to execute, choose from single/dmix/master/eval')
    parser.add_argument("--data_path", type=str, default='./data/result_root.csv', help='the training and testing data path')
    parser.add_argument("--lr", type=float, default=0.0005, help='learning rate for training')
    parser.add_argument("--n_epochs", type=int, default=100, help='number of training epochs')
    parser.add_argument("--seed", type=int, default=123, help='seed')
    parser.add_argument("--batch_size", type=int, default=500, help='batch size for training')
    parser.add_argument("--wandb_on", type=to_bool, default=True, help='whether to trigger wandb logger')
    parser.add_argument("--proj_name", type=str, default='hmarl', help='name for the wandb project')
    parser.add_argument("--entity", type=str, default='mornin_lab', help='name for wandb entity')
    parser.add_argument("--hidden_layers", type=int, default=1, help='num of hidden layers')
    parser.add_argument("--hidden_size", type=int, default=16, help='hidden layer size')
    # parser.add_argument("--plot_color", type=str, default="green", help='plot color')
    parser.add_argument("--cql_alpha", type=float, default=0.1, help='choose cql alpha (0 - 1)')
    parser.add_argument("--external_valid", type=to_bool, default=False, help='whether to do validation on amsterdam data')
    parser.add_argument("--external_test", type=to_bool, default=False, help='whether to do test on amsterdam data')

    parser.add_argument("--save_policy_only", type=to_bool, default=True, help='save file only contains learnt policy information')
    parser.add_argument("--embedding_k", type=int, default=None, help='embedding dim')
    parser.add_argument("--include_upstream_outputs", type=to_bool, default=False, help='include embeddings and activations where applicable')
    parser.add_argument("--save_results", type=to_bool, default=True, help='save results')



    args = parser.parse_args()  

    train_function(args)