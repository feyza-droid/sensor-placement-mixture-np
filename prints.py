from KEYS import X_c,Y_c,X_t,Y_t

def print_args(args):
    print("Arguments:")
    for arg in vars(args):
        print(f"  {arg}: {getattr(args, arg)}")


def print_config(config):
    print(f"Config: {config}\n")
    

def print_tasks(train_tasks, validation_tasks, test_tasks):
    if train_tasks is not None: print(f"train shape: {train_tasks.shape}")
    if validation_tasks is not None: print(f"validation shape: {validation_tasks.shape}")
    if test_tasks is not None: print(f"test shape: {test_tasks.shape}")

    
def print_task_shape(task):
    print(f'\tX_c {task[X_c].shape} Y_c {task[Y_c].shape} X_t {task[X_t].shape} Y_t {task[Y_t].shape}')

    
def print_predictions_shape(y_pred_mean, y_pred_std, mu, sigma, log_pi):
    print(f'\ty_pred_mean {y_pred_mean.shape} y_pred_std {y_pred_std.shape} mu {mu.shape} sigma {sigma.shape} log_pi {log_pi.shape}')
    
    
def print_metrics(Nc, count_test_task, rmse, nll):
    print(f'\tNc:{Nc}  test_task:{count_test_task}  rmse:{rmse:.4f}  nll:{nll:.4f}')
    
    
def print_avg_metrics(Nc, num_test_task, avg_rmse, avg_nll):
    print(f'\tNc:{Nc} average over {num_test_task} test tasks  rmse:{avg_rmse:.4f}  nll:{avg_nll:.4f}')