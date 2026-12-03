# HMARL

This repository contains the implementation of HMARL, a hierarchical multi-agent reinforcement learning framework for personalized treatment optimization in critically ill patients with sepsis.

HMARL leverages offline reinforcement learning to coordinate treatment decisions across multiple organ systems, including cardiovascular, neurological, and renal support. By decomposing complex treatment decisions into a hierarchy of specialized agents, the framework aims to learn personalized treatment strategies while addressing the challenges of large, multidimensional action spaces.

The framework was developed using the MIMIC-IV database and externally validated using AmsterdamUMCdb.

Repository Structure

The repository is organized into two main directories:

main/ — Model Implementation

File	Description
dataset_discrete.py	Data loading and preparation of discrete patient trajectories and treatment actions.
train_main.py	model training
trainer.py	Training procedures and optimization logic for the hierarchical agents.
networks.py	Neural network architectures used by the reinforcement learning agents.
policy_main.py	Policy implementation and generation of treatment recommendations.
eval.py	Main evaluation script for trained policies.
eval_funcs.py	Supporting functions for policy evaluation and performance analysis.
setting.py	Model configurations and hyperparameter settings.
utils_main.py	Utility functions supporting training and evaluation.

processing/ — Data Preprocessing

File	Description
processing.ipynb	Data preprocessing and preparation of ICU patient trajectories for model training and evaluation.

Methodology

HMARL employs a hierarchical multi-agent reinforcement learning architecture to learn personalized treatment policies from retrospective ICU data.

* State space: Patient demographics, physiological measurements, laboratory results, and clinical characteristics.
* Hierarchical architecture: Specialized agents coordinate organ-system selection and treatment decisions across cardiovascular, neurological, and renal support.
* Action space: Discretized treatment decisions involving IV fluids, vasopressors, sedatives, analgesics, diuretics, and renal replacement therapy.
* Reward function: Organ-specific reward functions incorporating physiological indicators and clinical outcomes.
* Evaluation: Off-policy evaluation, regression-based outcome analyses, and external validation using AmsterdamUMCdb.

Usage

The primary scripts for model training, policy generation, and evaluation are:

python main/train_main.py
python main/policy_main.py
python main/eval.py

Data preprocessing and configuration may be required before execution. Access to MIMIC-IV and AmsterdamUMCdb is subject to their respective data-access requirements.

Citation

If you use this code in your research, please cite the corresponding HMARL publication.

Disclaimer

This repository is intended for academic research purposes only. The proposed treatment recommendations have not been prospectively validated and should not be used for clinical decision-making.
