from model_utils import load_model
from prints import print_task_shape, print_predictions_shape, print_metrics, print_avg_metrics
from common import predict_model
from metrics import compute_rmse, compute_nll
from KEYS import X_c,Y_c,X_t,Y_t

# NOTE: norm/unnorm
# MNIST, we did min/max normalization on each mnist image (including train, validation and test)
# SST, we did mean/std normalization on each sst variables (including train, validation and test). we also did min/max normalization on lon/lat

def eval_model(args, config, test_tasks):
    model = load_model(args, config)
    
    print(f'\n\nEvaluation with random placement...')
    num_test_task = config["num_test_task"]
    Nc_test_range = config["Nc_test_range"]
    total_num_test_tasks = test_tasks.shape[0]
    # num_test_task is 10000 for mnist (10000 test images), there are Nc_test_range times placement. total_num_test_tasks=num_test_task x Nc_test_range
    print(f'num_test_task {num_test_task} Nc_test_range {Nc_test_range}, multiplication total_num_test_tasks {total_num_test_tasks}')
    
    count_test_task, rmse_sum, nll_sum = 0, 0.0, 0.0
    for test_task in test_tasks:
        Nc = test_task[X_c].shape[1]
        # print_task_shape(test_task)
        
        y_pred_mean, y_pred_std, mu, sigma, log_pi = predict_model(model, test_task)
        # print_predictions_shape(y_pred_mean, y_pred_std, mu, sigma, log_pi)
        
        # compute metrics
        rmse = compute_rmse(y_pred_mean, test_task[Y_t]) # test_task[Y_t] is ground truth
        nll = compute_nll(mu, sigma, log_pi, test_task[Y_t]) # test_task[Y_t] is ground truth
        # print_metrics(Nc, count_test_task, rmse, nll)
        
        rmse_sum += rmse
        nll_sum += nll
        count_test_task += 1
        
        if count_test_task == num_test_task:
            avg_rmse = rmse_sum / num_test_task
            avg_nll = nll_sum / num_test_task
            print_avg_metrics(Nc, num_test_task, avg_rmse, avg_nll)
            rmse_sum, nll_sum = 0.0, 0.0
            count_test_task = 0