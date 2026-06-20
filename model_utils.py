import torch
import numpy as np
import os
from pathlib import Path

from cnp_model import ConvCNP
from KEYS import MAIN_EXPERIMENTS_FOLDER, MODEL_FILENAME

def create_model(args, config):
    model = ConvCNP(args, config)
    model.to(args.device)
    return model


def save_model(args, config, model):
    filepath = Path(f"{MAIN_EXPERIMENTS_FOLDER}/{args.experiment_folder}/{MODEL_FILENAME}.pt")
    torch.save(model.state_dict(), filepath)


def load_model(args, config):
    model = create_model(args, config)
    filepath = Path(f"{MAIN_EXPERIMENTS_FOLDER}/{args.experiment_folder}/{MODEL_FILENAME}.pt")
    model.load_state_dict(torch.load(filepath, weights_only=True))
    model.eval()
    
    print(f'model {filepath} is loaded.')
    return model