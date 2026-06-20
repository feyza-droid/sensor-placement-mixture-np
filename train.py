import torch
import numpy as np
from tqdm import tqdm

from common import loss_fnc, compute_validation_loss
from KEYS import X_c, Y_c, X_t, Y_t
from model_utils import create_model, save_model


def run_epoch(args, config, train_tasks, model, optimizer):
    num_train_tasks = len(train_tasks)
    task_indices = np.arange(num_train_tasks)
    np.random.shuffle(task_indices) # randomize training task indices, in place
    
    # print(f'task_indices {task_indices}')
    batch_loss = []
    for task_idx in task_indices:
        task = train_tasks[task_idx]
        
        # mu, sigma, log_pi # [B, Nt, K], [B, Nt, K], [B, Nt, K]
        mu, sigma, log_pi = model(task[X_c], task[Y_c], task[X_t])

        obj = loss_fnc(task[Y_t], mu, sigma, log_pi, reduction="batched_mean")
        
        obj.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=config["max_norm"])
        optimizer.step()
        optimizer.zero_grad()
        
        batch_loss.append(obj.item())
    
    epoch_loss = np.array(batch_loss).mean()
    return epoch_loss


def train_model(args, config, train_tasks, validation_tasks):
    print(f'\nTraining model...')
    model = create_model(args, config)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    
    validation_NLL = compute_validation_loss(model, validation_tasks)
    print(f'validation NLL of the initialized model: {validation_NLL:.6f}')
    
    model.train()
    losses, validation_losses, validation_loss_best = [], [], np.inf
    for epoch in tqdm(range(1, config["num_epochs"]+1)):
        epoch_loss = run_epoch(args, config, train_tasks, model, optimizer)
        losses.append(epoch_loss)
        
        validation_loss = compute_validation_loss(model, validation_tasks) # validation loss across validation tasks
        validation_losses.append(validation_loss)
        
        if validation_losses[-1] < validation_loss_best:
            validation_loss_best = validation_losses[-1]
            print(f'epoch {epoch} best validation NLL is updated: {validation_loss_best:.6f}')
            save_model(args, config, model)
            
    print(f'final best validation NLL: {validation_loss_best:.6f}')
    
    print('training losses:', losses)
    print('validation losses:', validation_losses)