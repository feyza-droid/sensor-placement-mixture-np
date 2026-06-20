import torch
from common import loss_fnc

def compute_rmse(y_pred_mean, y_ground_truth):
    return torch.sqrt(torch.mean((y_pred_mean - y_ground_truth) ** 2)).item() # average over batch and target elements


def compute_nll(mu, sigma, log_pi, y_ground_truth):
    with torch.no_grad():
        return loss_fnc(y_ground_truth, mu, sigma, log_pi, reduction="mean").item() # reduction="mean" average over batch and target elements