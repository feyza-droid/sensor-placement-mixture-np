from KEYS import ACQ_FNC_DV, ACQ_FNC_DD, APPROX_METHOD_MEAN, APPROX_METHOD_MC, X_c, Y_c, X_t, Y_t
from common import predict_model, gaussian_mixture_uncertainties, compute_MC_samples
from model_utils import load_model
from metrics import compute_rmse, compute_nll
from prints import print_task_shape, print_predictions_shape, print_metrics, print_avg_metrics
from visualization import visualize_placement

import numpy as np

def compute_sensor_locations_approx_method_mean(args, config, model, single_test_task):
    Ns = config["Nc_test_range"][1] - config["Nc_test_range"][0] # number of sensors
    print(f'Ns {Ns} #number of sensors')
    
    Nc = single_test_task[X_c].shape[1]
    assert Nc == 0, "for computing expactation we use y_hat_i = p(x_i | C=empty). therefore test task should have empty context set!"
    
    Nt = single_test_task[X_t].shape[1]
    print(f'Nt {Nt} #number of target locations')
    
    assert Ns <= Nt, "number of sensors should be smaller or equal to number of target locations!"
    
    model_infill_y_mean, _, _, _, _ = predict_model(model, single_test_task) # y_hat_i = p(x_i | C={})

    selected_sensors = []
    for greedy_iteration in range(Ns):
        best_score, best_index, acquisition_values = None, None, np.full((Nt,), np.nan) # initialize acquisition values with NaN

        for candidate_i in range(Nt):
            current_selection = selected_sensors + [candidate_i]
            
            single_test_task[X_c] = single_test_task[X_t][:, current_selection, :]
            single_test_task[Y_c] = model_infill_y_mean[:, current_selection, :] # fill the candidate with y_hat_i
            
            _, _, mu, sigma, log_pi = predict_model(model, single_test_task)
            
            _, epistemic_var, total_var = gaussian_mixture_uncertainties(mu, sigma, log_pi, reduction="mean") # mean over batch and target values
            
            if args.acq_fnc == ACQ_FNC_DV:
                acq_value = total_var.item()
            elif args.acq_fnc == ACQ_FNC_DD:
                acq_value = epistemic_var.item()
            else:
                raise Exception(f'{args.acq_fnc} does not exist!')
            
            acquisition_values[candidate_i] = acq_value
            # print(f'\tcandidate_i {candidate_i} acq_value {acq_value:.5f}')

            if candidate_i in selected_sensors:
                continue

            # minimization
            if best_score is None or acq_value < best_score:
                best_score = acq_value
                best_index = candidate_i
        
        print(f'selected sensor {best_index} acq_value {best_score:.5f}')  
        selected_sensors = selected_sensors + [best_index]
    
    return selected_sensors


def compute_sensor_locations_approx_method_MC(args, config, model, single_test_task):
    Ns = config["Nc_test_range"][1] - config["Nc_test_range"][0] # number of sensors
    print(f'Ns {Ns} #number of sensors')
    
    Nc = single_test_task[X_c].shape[1]
    assert Nc == 0, "for computing expactation we use y_hat_i = p(x_i | C=empty). therefore test task should have empty context set!"
    
    Nt = single_test_task[X_t].shape[1]
    print(f'Nt {Nt} #number of target locations')
    
    assert Ns <= Nt, "number of sensors should be smaller or equal to number of target locations!"
    
    _, _, model_infill_mu, model_infill_sigma, model_infill_log_pi = predict_model(model, single_test_task) 
    y_samples = compute_MC_samples(model_infill_mu, model_infill_sigma, model_infill_log_pi, args.MC_samples) # y_hat_i_m = p(x_i | C={}), m=1,...,M
    print(f'y_samples.shape {y_samples.shape}')
    
    selected_sensors = []
    for greedy_iteration in range(Ns):
        best_score, best_index, acquisition_values = None, None, np.full((Nt,), np.nan) # initialize acquisition values with NaN

        for candidate_i in range(Nt):
            current_selection = selected_sensors + [candidate_i]
            
            acq_value_samples = np.zeros((args.MC_samples))
            for sample_index in range(args.MC_samples):
                y_sample = y_samples[:, sample_index, :].unsqueeze(-1)
            
                single_test_task[X_c] = single_test_task[X_t][:, current_selection, :] 
                single_test_task[Y_c] = y_sample[:, current_selection, :] # B, Nt, 1. fill the candidate with y_hat_i
                
                _, _, mu, sigma, log_pi = predict_model(model, single_test_task)
            
                _, epistemic_var, total_var = gaussian_mixture_uncertainties(mu, sigma, log_pi, reduction="mean") # mean over batch and target values
                
                if args.acq_fnc == ACQ_FNC_DV:
                    acq_value_single_sample = total_var.item()
                elif args.acq_fnc == ACQ_FNC_DD:
                    acq_value_single_sample = epistemic_var.item()
                else:
                    raise Exception(f'{args.acq_fnc} does not exist!')
                
                acq_value_samples[sample_index] = acq_value_single_sample
                
            acq_value = np.mean(acq_value_samples, axis=0)
            #print(f'\tcandidate_i {candidate_i} acq_value {acq_value:.5f}')
            
            acquisition_values[candidate_i] = acq_value

            if candidate_i in selected_sensors:
                continue

            # minimization
            if best_score is None or acq_value < best_score:
                best_score = acq_value
                best_index = candidate_i
        
        print(f'selected sensor {best_index} acq_value {best_score:.5f}')        
        selected_sensors = selected_sensors + [best_index]
    
    return selected_sensors



def eval_sensor_placement(args, config, model, test_tasks, selected_sensors):
    num_test_task = config["num_test_task"]
    Nc_test_range = config["Nc_test_range"]
    total_num_test_tasks = test_tasks.shape[0]
    # num_test_task is 10000 for mnist (10000 test images), there are Nc_test_range times placement. total_num_test_tasks=num_test_task x Nc_test_range
    print(f'num_test_task {num_test_task} Nc_test_range {Nc_test_range}, multiplication total_num_test_tasks {total_num_test_tasks}')
    
    count_test_task, rmse_sum, nll_sum = 0, 0.0, 0.0
    for test_task in test_tasks:
        Nc = test_task[X_c].shape[1]
        
        placed_sensors = selected_sensors[:Nc]
        
        # alter test task by placing the sensors in selected locations
        test_task[X_c] = test_task[X_t][:, placed_sensors, :]
        test_task[Y_c] = test_task[Y_t][:, placed_sensors, :]
        
        assert Nc == test_task[X_c].shape[1], f"Nc={Nc} should be equal to Nc={test_task[X_c].shape[1]} after altering"
        assert Nc == len(placed_sensors), f"Nc={Nc} should be equal to placed_sensors {len(placed_sensors)} after altering"
        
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


def sensor_placement(args, config, test_tasks):
    print(f'Computing acquisition values for sensor placement ...')
    
    model = load_model(args, config)
    single_test_task = test_tasks[0] # each test task will provide the same sensor location, since there is no auxiliary variable. therefore computing the sensor locations for single test task is enough
    
    if args.approx_method == APPROX_METHOD_MEAN:
        selected_sensors = compute_sensor_locations_approx_method_mean(args, config, model, single_test_task)
    elif args.approx_method == APPROX_METHOD_MC:
        selected_sensors = compute_sensor_locations_approx_method_MC(args, config, model, single_test_task)
    else:
        raise Exception(f'Approximation method {args.approx_method} is not defined!')
    
    print(f'selected_sensors {selected_sensors}')
    
    
    # eval the sensor placement for each test tasks (when the ground truth is revealed for test tasks)
    # print(f'\n\nSensor placement evaluation K={args.K} with acquisition function {args.acq_fnc} ...')
    eval_sensor_placement(args, config, model, test_tasks, selected_sensors) # this updates test_tasks in place
    
    # visualize
    last_test_task = test_tasks[-1]
    y_pred_mean, y_pred_std, mu, sigma, log_pi = predict_model(model, last_test_task)
    # print_predictions_shape(y_pred_mean, y_pred_std, mu, sigma, log_pi)
        
    # compute metrics
    rmse = compute_rmse(y_pred_mean, last_test_task[Y_t]) # test_task[Y_t] is ground truth
    nll = compute_nll(mu, sigma, log_pi, last_test_task[Y_t]) # test_task[Y_t] is ground truth
    # print_metrics(Nc, count_test_task, rmse, nll)
    visualize_placement(args, config, y_pred_mean, y_pred_std, last_test_task, rmse, nll)