import numpy as np
import pandas as pd
import torch
# no apache now

#device = "cuda:7" if torch.cuda.is_available() else "cpu"
device = "cpu"


# HR, MBP, Weight, p/f ratio, spo2, creatinine, lactate, BUN, fluid output, mechanical ventilation
# state_col= [ 'MechVent', 'readmission',  'sirs', 'gender',
#             'age', 'weight','shock_index','elixhauser_vanwalraven',
#               'heartrate', 'respiratoryrate', 'spo2', 'temperature',
#               'sbp', 'dbp', 'mbp', 'lactate', 'bicarbonate', 'pao2', 'paco2', 'pH',
#               'hemoglobin', 'baseexcess', 'chloride', 'glucose', 'calcium','ionized_calcium',
#               'potassium', 'sodium', 'co2', 'pao2fio2ratio', 'wbc', 'platelet', 'bun',
#               'creatinine', 'ptt', 'pt', 'inr', 'ast', 'alt', 'bilirubin_total','albumin','magnesium',
#               'gcs', 'fio2', 'urine_output', 'output_total', 'sofa_24hours','bloc', 'rass']


# amsterdam with no pt, co2, inr, elixhauser
state_col = ['shock_index','age', 'gender', 'weight', 'readmission', 'sirs',
             'MechVent', 
             'heartrate', 'respiratoryrate', 'spo2', 'temperature',
             'sbp', 'dbp', 'mbp', 'lactate', 'bicarbonate', 'pao2', 'paco2', 'pH',
             'hemoglobin', 'baseexcess', 'chloride', 'glucose', 'calcium','ionized_calcium','albumin',
             'potassium', 'sodium',  'pao2fio2ratio', 'wbc', 'platelet', 'bun',
             'creatinine', 'ptt', 'ast', 'alt', 'bilirubin_total',
             'gcs', 'fio2', 'urine_output', 'output_total', 'sofa_24hours','magnesium','bloc','rass']



next_state_col = ['next_' + i for i in state_col]



# amsterdam_next_state_col = ['next_' + i for i in amsterdam_state_col]






