import random
import numpy as np
import torch

import yaml
import os
from datetime import datetime
import uuid
import argparse
from pathlib import Path
from KEYS import MAIN_CONFIGS_FOLDER, MAIN_EXPERIMENTS_FOLDER, MNIST_KEY, SST_KEY, ARGS_FILENAME, CONFIG_FILENAME, APPROX_METHOD_MEAN, APPROX_METHOD_MC


def set_seed(seed):    
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)



def load_config(filepath_name):
    filepath = Path(filepath_name)
    
    with open(filepath, "r") as f:
        config = yaml.safe_load(f)
        
    config["lr"] = float(config["lr"])
    config["encoder_bandwidth"] = float(config["encoder_bandwidth"])
    config["decoder_bandwidth"] = float(config["decoder_bandwidth"])
    config["epsilon"] = float(config["epsilon"])
    config["max_norm"] = float(config["max_norm"])
    
    return config


def save_config(config, filepath_name):
    filepath = Path(filepath_name)

    with open(filepath, "w") as f:
        yaml.safe_dump(config, f, sort_keys=False)
        
        
def load_args(filepath_name):
    filepath = Path(filepath_name)
    with open(filepath, "r") as f:
        data = yaml.safe_load(f)

    args = argparse.Namespace(**data)
    args.device = get_device(args.device) # "cuda" or "cpu"
    return args
        
        
def save_args(args, filepath_name):
    args.device = args.device.type # "cuda" or "cpu"
    filepath = Path(filepath_name)
    
    with open(filepath, "w") as f:
        yaml.safe_dump(vars(args), f, sort_keys=False)


def load_main_config(dataset):
    return load_config(f"{MAIN_CONFIGS_FOLDER}/{dataset}.yaml")        
        

def save_args_and_config(args, config):
    save_args(args, f"{MAIN_EXPERIMENTS_FOLDER}/{args.experiment_folder}/{ARGS_FILENAME}.yaml")
    save_config(config, f"{MAIN_EXPERIMENTS_FOLDER}/{args.experiment_folder}/{CONFIG_FILENAME}.yaml")
    
    
def load_args_and_config(experiment_folder):
    loaded_args = load_args(f"{MAIN_EXPERIMENTS_FOLDER}/{experiment_folder}/{ARGS_FILENAME}.yaml")
    loaded_config = load_config(f"{MAIN_EXPERIMENTS_FOLDER}/{experiment_folder}/{CONFIG_FILENAME}.yaml")
    
    return loaded_args, loaded_config


def overwrite_eval_args_with_train_args(args, loaded_args): # args: training, loaded_args: evaluation
    loaded_args.train = False # loaded_args.train was True but it should be False for eval
    
    # use device provided by the user in evaluation
    if args.device is None: args.device = get_device()
    else: args.device = get_device(args.device)
    # overwrite loaded_args with user defined device
    loaded_args.device = args.device
    
    vars(args).update(vars(loaded_args)) # in place    
    
    
def make_main_experiments_folder():
    if not os.path.exists(MAIN_EXPERIMENTS_FOLDER):
        os.makedirs(MAIN_EXPERIMENTS_FOLDER)
        print(f"Created main experiments folder: {MAIN_EXPERIMENTS_FOLDER}")


def generate_experiment_folder(experiment_folder):
    if experiment_folder is None:
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        uid = uuid.uuid4().hex[:8]
        experiment_folder = f"{timestamp}_{uid}" # unique experiment folder

    path = f"{MAIN_EXPERIMENTS_FOLDER}/{experiment_folder}"
    os.makedirs(path, exist_ok=False) # raise an error if the folder already exists
    print(f"Created experiment folder: {MAIN_EXPERIMENTS_FOLDER}/{experiment_folder}")

    return experiment_folder


def generate_sensor_placement_folder(experiment_folder):
    sensor_placement_folder = "sensor_placement"
    path = f"{MAIN_EXPERIMENTS_FOLDER}/{experiment_folder}/{sensor_placement_folder}"
    os.makedirs(path, exist_ok=True) # makedir if it does not exist already, do not raise an error if exists
    print(f"Created sensor placement folder: {MAIN_EXPERIMENTS_FOLDER}/{experiment_folder}/{sensor_placement_folder}")

    return sensor_placement_folder


def generate_acq_fnc_folder(args, config):
    if args.approx_method == APPROX_METHOD_MC:
        acq_fnc_folder = f"K={args.K}_{args.acq_fnc}_MC_samples={args.MC_samples}"
    else:
        acq_fnc_folder = f"K={args.K}_{args.acq_fnc}_mean"
    path = f"{MAIN_EXPERIMENTS_FOLDER}/{args.experiment_folder}/{args.sensor_placement_folder}/{acq_fnc_folder}"
    os.makedirs(path, exist_ok=True) # makedir if it does not exist already, do not raise an error if exists
    print(f"Created acq_fnc folder: {MAIN_EXPERIMENTS_FOLDER}/{args.experiment_folder}/{args.sensor_placement_folder}/{acq_fnc_folder}")

    args.acq_fnc_folder = acq_fnc_folder
    
    
    
def get_args_and_config():
    parser = argparse.ArgumentParser(description="Train or eval args")

    parser.add_argument('--train', action='store_true', help='for eval, leave it blank.')
    parser.add_argument('--dataset', default=None, help=f'{MNIST_KEY}/{SST_KEY}')
    parser.add_argument('--experiment_folder', default=None, help='experiment folder name under experiments/') # experiments/{timestamp} not necessary for --train
    parser.add_argument('--K', default=1, type=int, help='#mixture components. default 1 (i.e. no mixture)') # set during training, loaded from file for evaluation
    parser.add_argument('--device', default=None, help='device to use (e.g. cpu, cuda). default None (automatically choose cuda if available)')
    args = parser.parse_args()
    
    make_main_experiments_folder()
    if args.train:
        args.experiment_folder = generate_experiment_folder(args.experiment_folder)
    else:
        assert args.experiment_folder is not None, "experiment_folder must be provided for eval"
        
    assert args.dataset is not None, f"dataset must be provided ({MNIST_KEY}/{SST_KEY})"
    assert args.dataset in [MNIST_KEY, SST_KEY], f"dataset must be either {MNIST_KEY} or {SST_KEY}"
    
    # use device provided by the user in training
    if args.device is None: args.device = get_device()
    else: args.device = get_device(args.device)
    
    
    if args.train: # if train, save config and args to the experiment folder
        config = load_main_config(args.dataset)
        save_args_and_config(args, config)
    else: # if eval, load config and args from the experiment folder, overwrite them and save again
        loaded_args, config = load_args_and_config(args.experiment_folder) # loaded_args and loaded_config belong to trained model
        assert loaded_args.dataset == args.dataset, f"dataset mismatch: provided experiment is trained with {loaded_args.dataset}, but you provided {args.dataset} for eval!"
        overwrite_eval_args_with_train_args(args, loaded_args)
    
    return args, config


def get_args_and_config_sensor_placement():
    parser = argparse.ArgumentParser(description="Sensor placement args")

    parser.add_argument('--dataset', default=None, help=f'{MNIST_KEY}/{SST_KEY}')
    parser.add_argument('--experiment_folder', default=None, help='experiment folder name under experiments/') # experiments/{timestamp} not necessary for --train
    parser.add_argument('--device', default=None, help='device to use (e.g. cpu, cuda). default None (automatically choose cuda if available)')
    parser.add_argument('--acq_fnc', default=None, help='delta variance or delta disagreement (DV or DD)')
    parser.add_argument('--approx_method', default=None, help='approximation method (mean or MC)')
    parser.add_argument('--MC_samples', type=int, default=1000, help='#Monte-Carlo samples (default 1000)')
    args = parser.parse_args()
    
    assert args.experiment_folder is not None, "experiment_folder of the trained model must be provided for sensor placement"
    assert args.acq_fnc is not None, "acq fnc must be provided (DV or DD)"
    assert args.dataset is not None, f"dataset must be provided ({MNIST_KEY}/{SST_KEY})"
    assert args.dataset in [MNIST_KEY, SST_KEY], f"dataset must be either {MNIST_KEY} or {SST_KEY}"
    
    args.train = False
    args.sensor_placement_folder = generate_sensor_placement_folder(args.experiment_folder)    
    
    # use device provided by the user
    if args.device is None: args.device = get_device()
    else: args.device = get_device(args.device)
    
    # load the args and config from the experiment folder
    loaded_args, config = load_args_and_config(args.experiment_folder) # loaded_args and loaded_config belong to trained model
    assert loaded_args.dataset == args.dataset, f"dataset mismatch: provided experiment is trained with {loaded_args.dataset}, but you provided {args.dataset} for eval!"
    if loaded_args.K == 1:
        assert args.acq_fnc == 'DV', f"{args.acq_fnc} is not supported for K=1!"
    
    args.K = loaded_args.K
    generate_acq_fnc_folder(args, config)
    
    return args, config


def get_device(device_name=None):
    if device_name is not None: return torch.device(device_name)
    else:
        if torch.cuda.is_available(): return torch.device('cuda')
        else: return torch.device('cpu')
    

def to_torch_from_list(x, device):
    return torch.tensor(np.stack(x), dtype=torch.float32, device=device)


def to_numpy(tensor): # convert pytorch tensor to numpy
    if tensor.device.type == 'cuda':
        return tensor.detach().cpu().numpy()
    else:
        return tensor.detach().numpy()