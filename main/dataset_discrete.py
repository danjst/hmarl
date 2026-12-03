from typing import Dict, Any
import numpy as np
import setting
import torch
from torch.utils.data import Dataset


class BaseDataset(Dataset):
    def __init__(self, data, task, reward, state_cols):
        self.obs_buf = np.array(data[state_cols], dtype=np.float32)
        next_state_cols = ['next_' + i for i in state_cols]

        self.next_obs_buf = np.array(data[next_state_cols], dtype=np.float32)
        self.acts_buf = np.array(data[task + '_action'], dtype=int).reshape(-1, 1)
        self.rews_buf = np.array(data[reward], dtype=np.float32).reshape(-1, 1)
        self.done_buf = np.array(data['done'], dtype=int).reshape(-1, 1)
        self.mort = np.array(data['mortality_hospital'], dtype=int)


    def __len__(self) -> int:
        return len(self.obs_buf)
    
    def __getitem__(self, index) -> Any:
        return dict(obs=self.obs_buf[index],
        next_obs=self.next_obs_buf[index],
        acts=self.acts_buf[index],
        rews=self.rews_buf[index],
        mort=self.mort[index],
        done=self.done_buf[index])