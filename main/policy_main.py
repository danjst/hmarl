from typing import Dict, List, Tuple, Union
import numpy as np
import torch
from networks import *
import setting
from torch.nn.utils import clip_grad_norm_
from utils_main import  *

# FM_list = ['FM_' + str(i) for i in range(setting.hidden_factor)]
# FM_context_list = ['context_FM_' + str(i) for i in range(setting.hidden_factor)]
# next_FM_list = ['next_FM_' + str(i) for i in range(setting.hidden_factor)]
# next_FM_context_list = ['context_next_FM_' + str(i) for i in range(setting.hidden_factor)]

class BasePolicy():
    def __init__(self,
                models,
                optimizers,
                device,
                loss_functions
                ):
        super().__init__()
        self.models = models
        self.optimizers = optimizers
        self.loss_functions = loss_functions
        self._model_names = ['eval_models', 'target_models']
        self._opt_names = [name for name in self.optimizers.keys()]
        self.device = device
    
    def learn(self):
        pass
    
    def test(self):
        pass
    
    def validate(self):
        pass

    def save_checkpoints(self, checkpoint_path):
        save_dict = {}
        for model_name in self._model_names:
            nested_model_names = [name for name in self.models[model_name].keys()]
            model_dict = {}
            for nested_name in nested_model_names:
                model_dict.update({nested_name: self.models[model_name][nested_name].state_dict()})
            save_dict.update({model_name: model_dict})
        
        opt_dict = {optim_name: self.optimizers[optim_name].state_dict() for optim_name in self._opt_names}
        save_dict.update({"optim": opt_dict})
        
        torch.save(save_dict, checkpoint_path)

    def load_checkpoints(self, checkpoint_path):
        checkpoint = torch.load(checkpoint_path)
        for model_name in self._model_names:
            nested_model_names = [name for name in checkpoint[model_name].keys()]
            for nested_name in nested_model_names:
                self.models[model_name][nested_name].load_state_dict(checkpoint[model_name][nested_name])
       
        for optim_name in self._opt_names:
            self.optimizers[optim_name].load_state_dict(checkpoint["optim"][optim_name])

       
class DuelingDQN(BasePolicy):
    def __init__(self,
                models: Dict[str, torch.nn.Module],
                optimizers: Union[torch.optim.Optimizer, Dict[str, torch.optim.Optimizer]],
                device,
                loss_functions = None,
                target_update: int = 10,
                gamma: float = 0.99,
                cql_alpha = 0.1,
                dqn_loss_lambda = 5,
                reward_thresh = 30
                ):
        super().__init__(models, optimizers, device, loss_functions)
        
        self.dqn_loss_lambda = dqn_loss_lambda
        self.target_update = target_update
        self.gamma = gamma
        self.cql_alpha = cql_alpha
        self.update_cnt = 0
        self.losses = []
        self.reward_threshold = reward_thresh
        
    def learn(self, batch):
        training_loss = {}
        state = batch["obs"].to(self.device) #48
        next_state = batch["next_obs"].to(self.device) #48
        action = batch["acts"].to(self.device) #4
        reward = batch["rews"].to(self.device) #1
        done = batch["done"].to(self.device) # 0/1

        curr_q_value_all = self.models["eval_models"]["dueling_dqn"](state)
        curr_q_value = curr_q_value_all.gather(1, action)
        next_q_value = self.models["target_models"]["dueling_dqn"](next_state)

        next_q_value = next_q_value.max(dim=1, keepdim=True)[0].detach()
        target = (reward + self.gamma * next_q_value * (1 - done)).to(self.device)

        # calculate loss
        dqn_loss = DuelingDQN.calc_dqn_loss(curr_q_value, target, reg_lambda= self.dqn_loss_lambda, REWARD_THRESHOLD=self.reward_threshold)
        cql_loss = DuelingDQN.calc_cql_loss(curr_q_value_all, action)
        #cql_alpha = 0.01 # [0.1,0.5,1.0]
        loss = dqn_loss + self.cql_alpha * cql_loss
        #training_loss['train/dueling_loss'] = min(loss.item(), 30)
        training_loss['train/dueling_loss'] = loss.item()

        training_loss['train/curr_q_value'] = curr_q_value.mean().item()
        training_loss['train/next_q_value'] = next_q_value.mean().item()

        self.optimizers["dueling_dqn"].zero_grad()
        loss.backward()
        clip_grad_norm_(self.models["eval_models"]["dueling_dqn"].parameters(), 5.0, error_if_nonfinite=True)
        self.optimizers["dueling_dqn"].step()

        self.update_cnt += 1
        
        # if hard update is needed
        if self.update_cnt % self.target_update == 0:
            self.models["target_models"]["dueling_dqn"].load_state_dict(self.models["eval_models"]["dueling_dqn"].state_dict())
        return training_loss

    @staticmethod
    def calc_cql_loss(q_values, actions):
        """Computes the CQL loss for a batch of Q-values and actions."""
        #actions = actions.long().unsqueeze(1)
        logsumexp = torch.logsumexp(q_values, dim=1, keepdim=True)
        q_a = q_values.gather(1, actions)
        return (logsumexp - q_a).mean()
    
    @staticmethod
    def calc_dqn_loss(curr_q_value, target, reg_lambda = 5, REWARD_THRESHOLD = 30):
        reg_vector = torch.maximum(torch.abs(curr_q_value)-REWARD_THRESHOLD,torch.tensor(0.0, device=curr_q_value.device))
        reg_term = torch.sum(reg_vector)
        #loss = torch.mean((target - curr_q_value) ** 2) + (reg_lambda * reg_term)
        loss = F.mse_loss(target , curr_q_value) + (reg_lambda * reg_term)
        return loss

    def validate(self, batch):
        val_loss = {}
        state = batch["obs"].to(self.device) #48
        next_state = batch["next_obs"].to(self.device) #48
        action = batch["acts"].to(self.device) #4
        reward = batch["rews"].to(self.device) #1
        done = batch["done"].to(self.device) # 0/1
        curr_q_value_all = self.models["eval_models"]["dueling_dqn"](state)
        curr_q_value = curr_q_value.gather(1, action)
        next_q_value = self.models["target_models"]["dueling_dqn"](next_state)

        next_q_value = next_q_value.max(
            dim=1, keepdim=True
        )[0].detach()
        target = reward + self.gamma * next_q_value * (1 - done)

        # calculate loss
        dqn_loss = DuelingDQN.calc_dqn_loss(curr_q_value, target, reg_lambda= self.dqn_loss_lambda, REWARD_THRESHOLD=self.reward_threshold)
        cql_loss = DuelingDQN.calc_cql_loss(curr_q_value_all, action)
        #alpha = 0.01 # [0.1,0.5,1.0]
        loss = dqn_loss + self.cql_alpha * cql_loss
        val_loss['val/dueling_loss'] = loss.item()
        val_loss['val/curr_q_value'] = curr_q_value.mean().item()
        val_loss['val/next_q_value'] = curr_q_value.mean().item()

        return val_loss
            
class SingleDQN(DuelingDQN):
    def __init__(self,
                models: Dict[str, torch.nn.Module],
                optimizers: Union[torch.optim.Optimizer, Dict[str, torch.optim.Optimizer]],
                device,
                loss_functions = None,
                target_update: int = 20,
                gamma: float = 0.99,
                FM = False,
                task = None,
                vplot_range = 3,
                plot_color = 'dimgray',
                cql_alpha = 0.1,

                ):
        super().__init__(models, optimizers, device, loss_functions, target_update, gamma, cql_alpha)
        self.FM = FM
        self.task = task
        self.vplot_range = vplot_range
        self.plot_color = plot_color

    def validate(self, batch):
        val_loss = {}
        val_plots = {}
        
        state = batch["obs"].to(self.device) #48
        next_state = batch["next_obs"].to(self.device) #48
        a_phys = batch["acts"].to(self.device) # 0-3
        reward = batch["rews"].to(self.device) #1
        done = batch["done"].to(self.device) # 0/1
        
        eval_q = self.models['eval_models']["dueling_dqn"](state)
        next_eval_q = self.models["target_models"]["dueling_dqn"](next_state)

        next_eval_q = next_eval_q.max(
            dim=1, keepdim=True
        )[0].detach()
        target = reward + self.gamma * next_eval_q * (1 - done)
        a_ai = np.argmax(eval_q.detach().cpu().numpy(),axis = 1) # 0-3
        ai_q = np.max(eval_q.detach().cpu().numpy(),axis = 1)
        phys_q = eval_q.gather(1, a_phys)
        a_phys = a_phys.flatten().cpu().numpy()


        #q_value_loss = dqn_loss(phys_q, target)
        
        # calc loss
        dqn_loss = SingleDQN.calc_dqn_loss(phys_q, target, reg_lambda= self.dqn_loss_lambda, REWARD_THRESHOLD=self.reward_threshold)
        a_phys_tensor = torch.tensor(a_phys).unsqueeze(1)
        cql_loss = SingleDQN.calc_cql_loss(eval_q, a_phys_tensor)
        q_value_loss = dqn_loss + self.cql_alpha * cql_loss
        
        val_loss['val/dueling_loss'] = q_value_loss.item()
        val_loss['val/ai_q'] = ai_q.mean().item()
        val_loss['val/phys_q'] = phys_q.mean().item()
        
        mortality = batch["mort"]

        v_plot = plot_individual_v_dis(mortality, a_ai, a_phys, self.plot_color, self.task, self.vplot_range)
        mort_plot = plot_q_vs_mortality(mortality, phys_q.squeeze().detach().cpu().numpy())
        val_plots = {'v_plot': v_plot,
                     'mort_plot': mort_plot,}
        return  val_plots, val_loss

    def test(self, data):
        #eval_obs = torch.FloatTensor(data[FM_list + FM_context_list].values).to(self.device)
        #eval_obs = torch.FloatTensor(data[setting.state_col].values).to(self.device)

        if (self.task == 's1') | (self.task == 'S1'):
            a_phys = torch.Tensor(data["s1_quantile"]).reshape(-1, 1).to(torch.int64).to(self.device)
        elif (self.task == 's2') | (self.task == 'S2'):
            a_phys = torch.Tensor(data["s2_quantile"]).reshape(-1, 1).to(torch.int64).to(self.device)
        elif (self.task == 's3') | (self.task == 'S3'):
            a_phys = torch.Tensor(data["s3_quantile"]).reshape(-1, 1).to(torch.int64).to(self.device)
        elif (self.task == 'iv') | (self.task == 'IV Fluids'):
            a_phys = torch.Tensor(data["iv_fluids_quantile"]).reshape(-1, 1).to(torch.int64).to(self.device)
        elif (self.task == 'vaso') | (self.task == 'Vasopressors'):
            a_phys = torch.Tensor(data["vaso_vol_quantile"]).reshape(-1, 1).to(torch.int64).to(self.device)
        elif (self.task == 'diuretics') | (self.task == 'Diuretics'):
            a_phys = torch.Tensor(data["diuretics_quantile"]).reshape(-1, 1).to(torch.int64).to(self.device)
        elif (self.task == 'renal'):
            a_phys = torch.Tensor(data["phys_actions_renal"]).reshape(-1, 1).to(torch.int64).to(self.device)

        if self.FM == True:
            eval_obs = torch.FloatTensor(data[setting.FM_list + setting.FM_context_list].values).to(self.device)
        else: 
            eval_obs = torch.FloatTensor(data[setting.state_col].values).to(self.device)


        eval_q = self.models['eval_models']["dueling_dqn"](eval_obs)
        a_ai = np.argmax(eval_q.detach().cpu().numpy(),axis = 1) +1
        ai_q = np.max(eval_q.detach().cpu().numpy(),axis = 1)
        phys_q = torch.cat((torch.full((eval_q.shape[0], 1), torch.nan), eval_q.cpu()), dim=1).gather(1, a_phys.cpu()).detach().numpy()
       
        # print("UNIQUE ACTION COUNT")
        # print(np.unique(a_ai,return_counts=True))

        # print("PHYS ACTION COUNT")
        # print(np.unique(a_phys.cpu(),return_counts=True))

        phys_q_average= round(np.nanmean(phys_q.flatten()),2)
        ai_q_average = round(ai_q.mean(),2)
        print('{} - average ai Q: {:.2f}, average phys Q: {:.2f}\n'.format(self.task, ai_q_average, phys_q_average))
    
        data['ai_action_solo_{}'.format(self.task)] = a_ai

        data['q_phys_solo_{}'.format(self.task)] = phys_q
        data['q_ai_solo_{}'.format(self.task)] = ai_q

        print(data.head(1))
        print(len(data))
        return data
    


class SingleDQN_full(DuelingDQN): # for final figs
    def __init__(self,
                models: Dict[str, torch.nn.Module],
                optimizers: Union[torch.optim.Optimizer, Dict[str, torch.optim.Optimizer]],
                device,
                loss_functions = None,
                target_update: int = 20,
                gamma: float = 0.99,
                FM = False,
                task = None,
                plot_color = 'dimgray',
                cql_alpha = 0.1
                ):
        super().__init__(models, optimizers, device, loss_functions, target_update, gamma, cql_alpha)
        self.FM = FM
        self.task = task
        self.color = plot_color

    def validate(self, batch):
        val_loss = {}
        val_plots = {}
        
        state = batch["obs"].to(self.device) #48
        next_state = batch["next_obs"].to(self.device) #48
        a_phys = batch["acts"].to(self.device) # 0-3
        reward = batch["rews"].to(self.device) #1
        done = batch["done"].to(self.device) # 0/1
        
        eval_q = self.models['eval_models']["dueling_dqn"](state)
        next_eval_q = self.models["target_models"]["dueling_dqn"](next_state)

        next_eval_q = next_eval_q.max(
            dim=1, keepdim=True
        )[0].detach()
        target = reward + self.gamma * next_eval_q * (1 - done)
        a_ai = np.argmax(eval_q.detach().cpu().numpy(),axis = 1) # 0-3
        ai_q = np.max(eval_q.detach().cpu().numpy(),axis = 1)
        phys_q = eval_q.gather(1, a_phys)
        a_phys = a_phys.flatten().cpu().numpy()

        #q_value_loss = dqn_loss(phys_q, target)
        
        # calc loss
        dqn_loss = SingleDQN_full.calc_dqn_loss(phys_q, target, reg_lambda= self.dqn_loss_lambda, REWARD_THRESHOLD=self.reward_threshold)
        a_phys_tensor = torch.tensor(a_phys).unsqueeze(1)
        cql_loss = SingleDQN_full.calc_cql_loss(eval_q, a_phys_tensor)
        q_value_loss = dqn_loss + self.cql_alpha * cql_loss
        
        val_loss['val/dueling_loss'] = q_value_loss.item()
        val_loss['val/ai_q'] = ai_q.mean().item()
        val_loss['val/phys_q'] = phys_q.mean().item()
        
        mortality = batch["mort"]
        # acts_con = samples["acts_con"]
        # if sub_task == 'iv':
        #     v_plot = plot_individual_v(mortality, a_ai + 1, acts_con, 'iv', -800, 900, 50, 100)
        # elif sub_task == 'vaso':
        #     v_plot = plot_individual_v(mortality, a_ai + 1, acts_con, 'vaso', -0.6, 0.6, 0.05, 0.1)
        
        v_plot = plot_individual_v_dis_full(mortality, a_ai, a_phys, self.color, self.task)
        mort_plot = plot_q_vs_mortality(mortality, phys_q.squeeze().detach().cpu().numpy())
        val_plots = {'v_plot': v_plot,
                     'mort_plot': mort_plot,}
        
        if self.task == 'renal':
            #a_ai = a_ai.numpy()

            dialysis_ai = np.where(a_ai==5,1,0)
            dialysis_phys = np.where(a_phys==5,1,0)
            dialysis_v_plot = plot_individual_v_dis_dialysis(mortality, dialysis_ai, dialysis_phys, self.color, 'Dialysis')

            val_plots = {'v_plot': v_plot,
                         'dialysis_v_plot': dialysis_v_plot,
                     'mort_plot': mort_plot,}
            
        return  val_plots, val_loss

    def test(self, data):
        #eval_obs = torch.FloatTensor(data[FM_list + FM_context_list].values).to(self.device)
        #eval_obs = torch.FloatTensor(data[setting.state_col].values).to(self.device)

        if self.task == 's1':
            a_phys = torch.Tensor(data["s1_quantile"]).reshape(-1, 1).to(torch.int64).to(self.device)
        elif self.task == 's2':
            a_phys = torch.Tensor(data["s2_quantile"]).reshape(-1, 1).to(torch.int64).to(self.device)
        elif self.task =='s3':
            a_phys = torch.Tensor(data["s3_quantile"]).reshape(-1, 1).to(torch.int64).to(self.device)
        elif self.task =='iv':
            a_phys = torch.Tensor(data["iv_fluids_quantile"]).reshape(-1, 1).to(torch.int64).to(self.device)
        elif self.task =='vaso':
            a_phys = torch.Tensor(data["vaso_vol_quantile"]).reshape(-1, 1).to(torch.int64).to(self.device)
        elif self.task =='diuretics':
            a_phys = torch.Tensor(data["diuretics_quantile"]).reshape(-1, 1).to(torch.int64).to(self.device)
        elif self.task =='renal':
            a_phys = torch.Tensor(data["phys_actions_renal"]).reshape(-1, 1).to(torch.int64).to(self.device)

        if self.FM == True:
            eval_obs = torch.FloatTensor(data[setting.FM_list + setting.FM_context_list].values).to(self.device)
        else: 
            eval_obs = torch.FloatTensor(data[setting.state_col].values).to(self.device)


        eval_q = self.models['eval_models']["dueling_dqn"](eval_obs)
        a_ai = np.argmax(eval_q.detach().cpu().numpy(),axis = 1)
        ai_q = np.max(eval_q.detach().cpu().numpy(),axis = 1)
        phys_q = eval_q.gather(1, a_phys.cpu()).detach().numpy()
       
        # print("UNIQUE ACTION COUNT")
        # print(np.unique(a_ai,return_counts=True))

        # print("PHYS ACTION COUNT")
        # print(np.unique(a_phys.cpu(),return_counts=True))

        phys_q_average= round(np.nanmean(phys_q.flatten()),2)
        ai_q_average = round(ai_q.mean(),2)
        print('{} - average ai Q: {:.2f}, average phys Q: {:.2f}\n'.format(self.task, ai_q_average, phys_q_average))
    
        data['ai_action_solo_{}'.format(self.task)] = a_ai

        data['q_phys_solo_{}'.format(self.task)] = phys_q
        data['q_ai_solo_{}'.format(self.task)] = ai_q

        print(data.head(1))
        print(len(data))
        return data
    
    
class DQNPolicy(DuelingDQN):
    def __init__(self,
                models: Dict[str, torch.nn.Module],
                optimizers: Union[torch.optim.Optimizer, Dict[str, torch.optim.Optimizer]],
                device,
                loss_functions = None,
                target_update: int = 20,
                gamma: float = 0.99,
                task = None,
                plot_color = "green",
                cql_alpha = 0.1,
                embedding_dim: int | None = None,
                state_cols = None

                ):
        super().__init__(models, optimizers, device, loss_functions, target_update, gamma, cql_alpha)
        self.task = task
        self.plot_color = plot_color
        self.embedding_dim = embedding_dim
        self.state_cols = state_cols
        
    def validate(self, batch):
        val_loss = {}
        val_plots = {}
        
        state = batch["obs"].to(self.device) #48
        next_state = batch["next_obs"].to(self.device) #48
        a_phys = batch["acts"].to(self.device) #4
        reward = batch["rews"].to(self.device) #1
        done = batch["done"].to(self.device) # 0/1

        eval_q = self.models['eval_models']['dueling_dqn'](state)
        next_eval_q = self.models['target_models']['dueling_dqn'](next_state)

        next_eval_q = next_eval_q.max(
            dim=1, keepdim=True
        )[0].detach()

        a_ai = np.argmax(eval_q.detach().cpu().numpy(),axis = 1) #0-4
        target = reward + self.gamma * next_eval_q * (1 - done)
        #a_ai = np.argmax(eval_q.detach().cpu().numpy(),axis = 1)
        ai_q = np.max(eval_q.detach().cpu().numpy(),axis = 1)
        phys_qs = eval_q.gather(1, a_phys)

        a_phys = a_phys.flatten().cpu().numpy()

        # calc loss
        dqn_loss = DQNPolicy.calc_dqn_loss(phys_qs, target, reg_lambda= self.dqn_loss_lambda, REWARD_THRESHOLD=self.reward_threshold)
        a_phys_tensor = torch.tensor(a_phys).unsqueeze(1)
        cql_loss = DQNPolicy.calc_cql_loss(eval_q, a_phys_tensor)
        q_value_loss = dqn_loss + self.cql_alpha * cql_loss
                
        val_loss['val/dueling_loss'] = q_value_loss.item()
        val_loss['val/ai_q'] = ai_q.mean().item()
        val_loss['val/phys_q'] = phys_qs.mean().item()
        
        mortality = batch["mort"]
        
        mort_plot = plot_q_vs_mortality(mortality, phys_qs.squeeze().detach().cpu().numpy())
        val_plots = {
                     'mort_plot': mort_plot,}
        

        
        return  val_plots, val_loss
    
    def test(self, df):
        # states
        eval_obs = torch.FloatTensor(df[self.state_cols].values).to(self.device)

        if self.embedding_dim is not None:
            embedding_cols = [self.task + '_k_' + str(i) for i in range(self.embedding_dim)]
            eval_q, embeddings_h = self.models['eval_models']["dueling_dqn"](eval_obs,return_embedding=True)
            embedding_result = pd.DataFrame(embeddings_h.detach().numpy(), columns=list(embedding_cols))
            df = pd.concat([df, embedding_result], axis=1)
            eval_q = eval_q.detach()
        else:
            eval_q = self.models['eval_models']["dueling_dqn"](eval_obs).detach()
            
        ai_q = np.max(np.array(eval_q),axis = 1)

        # actions
        df[self.task + '_action_ai'] = np.argmax(np.array(eval_q),axis = 1) 
        act_col = self.task + '_action'

        a_phys = torch.Tensor(df[act_col]).reshape(-1, 1).to(torch.int64).to(self.device)
        # phys_q = torch.cat((torch.full((eval_q.shape[0], 1), torch.nan), eval_q.cpu()), dim=1).gather(1, a_phys.cpu()).detach().numpy()
        phys_q = eval_q.gather(1, a_phys.cpu()).detach().numpy()

        #phys_q = eval_q.gather(1, a_phys.cpu()).detach().numpy()


        df['q_ai_' + self.task] = ai_q
        df['q_phys_' + self.task] = phys_q
        # print('mix - average ai Q: {:.2f}, average phys Q: {:.2f}\n'.format(round(ai_q.mean(),2), round(np.nanmean(phys_q.flatten()),2)))


        return df