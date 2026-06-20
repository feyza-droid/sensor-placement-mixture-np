import torch
import numpy as np

from KEYS import X_c, Y_c, X_t, Y_t

def loss_fnc(inputs, mu, sigma, log_pi, reduction=None):
    """
    vectorized negative log-likelihood (NLL) for a K-component Gaussian Mixture Model (GMM).

    Args:
        inputs: (B, Nt, 1) # ground truths
        mu:     (B, Nt, K)
        sigma:  (B, Nt, K)
        log_pi: (B, Nt, K)
        reduction: "sum", "mean", "batched_mean", or None
    Returns:
        torch.Tensor: negative log-likelihood
    """
    # ensure proper broadcasting (B, Nt, 1) -> (B, Nt, K)
    inputs = inputs.expand_as(mu)

    # log-prob for all components at once (vectorized Normal)
    # Formula for Normal log_prob manually:
    # logp = -0.5 * (((x - μ)/σ)^2 + 2*log(σ) + log(2π))
    logp = -0.5 * (((inputs - mu) / sigma) ** 2 + 2 * torch.log(sigma) + torch.log(torch.tensor(2 * torch.pi, device=inputs.device)))

    # combine with mixture weights
    log_mix = log_pi + logp  # (B, Nt, K)

    # log-sum-exp over mixture components (avoid underflow)
    nll = -torch.logsumexp(log_mix, dim=-1, keepdim=True)  # (B, Nt, 1)

    if reduction == "sum": return nll.sum()
    elif reduction == "mean": return nll.mean()
    elif reduction == "batched_mean": return nll.sum(dim=1).mean() # mean over batch after summing over Nt
    else: return nll


def gaussian_mixture_mean_std(mu, sigma, log_pi):
    """
    compute mixture mean and std for Gaussian mixture model outputs.
    
    Args:
        mu:     [B, Nt, K]  - component means
        sigma:  [B, Nt, K]  - component stds (not log-sigma)
        log_pi: [B, Nt, K]  - log of normalized mixture weights (after log_softmax)
    
    Returns:
        y_pred_mean: [B, Nt, 1]
        y_pred_std:  [B, Nt, 1]
    """
    # convert log_pi to probabilities
    pi = torch.exp(log_pi)  # [B, Nt, K], already normalized

    # mixture mean
    mean = torch.sum(pi * mu, dim=-1, keepdim=True)  # [B, Nt, 1]

    # expected value of X^2 = sum_k pi_k * (sigma_k^2 + mu_k^2)
    second_moment = torch.sum(pi * (sigma**2 + mu**2), dim=-1, keepdim=True)

    # variance = E[X^2] - (E[X])^2
    var = second_moment - mean**2

    # numerical stability
    var = torch.clamp(var, min=1e-9)

    std = torch.sqrt(var)

    return mean, std




def gaussian_mixture_uncertainties(mu, sigma, log_pi, reduction=None):
    """
    compute aleatoric and epistemic uncertainties for Gaussian mixture model outputs.
    
    Args:
        mu:     [B, Nt, K]  - component means
        sigma:  [B, Nt, K]  - component stds (not log-sigma)
        log_pi: [B, Nt, K]  - log of normalized mixture weights (after log_softmax)
    
    Returns:
        aleatoric_var: [B, Nt, 1]  - expected data (noise) variance
        epistemic_var: [B, Nt, 1]  - model uncertainty due to mixture disagreement
        total_var:     [B, Nt, 1]  - total predictive variance (sum of both)
    """
    # convert log_pi to probabilities
    pi = torch.exp(log_pi)  # [B, Nt, K], already normalized
    
    # predictive mean
    mean = torch.sum(pi * mu, dim=-1, keepdim=True)  # [B, Nt, 1]
    
    # aleatoric uncertainty: expected variance of components
    aleatoric_var = torch.sum(pi * (sigma ** 2), dim=-1, keepdim=True)  # [B, Nt, 1]
    
    # epistemic uncertainty: variance of component means
    epistemic_var = torch.sum(pi * (mu - mean) ** 2, dim=-1, keepdim=True)  # [B, Nt, 1]
    
    # total predictive variance
    total_var = aleatoric_var + epistemic_var
    
    # clamp for numerical stability
    aleatoric_var = torch.clamp(aleatoric_var, min=1e-9)
    epistemic_var = torch.clamp(epistemic_var, min=1e-9)
    total_var = torch.clamp(total_var, min=1e-9)
    
    
    if reduction == "sum":
        return aleatoric_var.sum(), epistemic_var.sum(), total_var.sum()
    elif reduction == "mean":
        return aleatoric_var.mean(), epistemic_var.mean(), total_var.mean()
    elif reduction == "batched_mean": # mean over batch after summing over Nt
        return aleatoric_var.sum(dim=1).mean(), epistemic_var.sum(dim=1).mean(), total_var.sum(dim=1).mean()
    else:
        return aleatoric_var, epistemic_var, total_var



def compute_MC_samples(mu, sigma, log_pi, MC_SAMPLES):
    """
    compute MC samples from gaussian mixture defined by (mu, sigma, log_pi)
    Args:
        mu:     [B, Nt, K]  - component means
        sigma:  [B, Nt, K]  - component stds (not log-sigma)
        log_pi: [B, Nt, K]  - log of normalized mixture weights (after log_softmax)
        
    Returns:
        y_samples: [B, MC_SAMPLES, Nt]  - y samples
    """

    B, Nt, K = mu.shape

    # mixture probabilities
    pi = torch.softmax(log_pi, dim=-1)  # [B, Nt, K]

    # sample component indices
    component_idx = torch.distributions.Categorical(
        probs=pi
    ).sample((MC_SAMPLES,))  # [MC_SAMPLES, B, Nt]

    component_idx = component_idx.permute(1, 0, 2)  # [B, MC_SAMPLES, Nt]

    # gather selected means/stds
    gather_idx = component_idx.unsqueeze(-1)  # [B, MC_SAMPLES, Nt, 1]

    mu_selected = torch.gather(
        mu.unsqueeze(1).expand(-1, MC_SAMPLES, -1, -1),
        dim=-1,
        index=gather_idx,
    ).squeeze(-1)  # [B, MC_SAMPLES, Nt]

    sigma_selected = torch.gather(
        sigma.unsqueeze(1).expand(-1, MC_SAMPLES, -1, -1),
        dim=-1,
        index=gather_idx,
    ).squeeze(-1)  # [B, MC_SAMPLES, Nt]

    # Gaussian samples
    y_samples = torch.normal(
        mean=mu_selected,
        std=sigma_selected,
    )  # [B, MC_SAMPLES, Nt]

    return y_samples



def predict_model(model, task):
    model.eval()
    with torch.no_grad():        
        mu, sigma, log_pi = model(task[X_c], task[Y_c], task[X_t])
        y_pred_mean, y_pred_std = gaussian_mixture_mean_std(mu, sigma, log_pi)            

    model.train()
    return y_pred_mean, y_pred_std, mu, sigma, log_pi # [B, Nt, 1], [B, Nt, 1], [B, Nt, K], [B, Nt, K], [B, Nt, K]



def compute_validation_loss(model, tasks):
    model.eval()
    losses = []
    with torch.no_grad(): # no gradient updated for validation loss computation, loss is just used for model selection
        for task in tasks:
            mu, sigma, log_pi = model(task[X_c], task[Y_c], task[X_t])
            loss = loss_fnc(task[Y_t], mu, sigma, log_pi, reduction="batched_mean")
            losses.append(loss.item())
    
    avg_loss = np.mean(losses) # average validation loss over all validation tasks
    model.train()
    return avg_loss