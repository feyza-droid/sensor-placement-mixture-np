from KEYS import X_c, Y_c, X_t, Y_t, MNIST_KEY, SST_KEY, MAIN_EXPERIMENTS_FOLDER
from utils import to_numpy
from preprocess_sst import unnormalize_lons_lats

import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import numpy as np



def preprocess_visualization_data(args, config, test_task, y_pred_mean, y_pred_std, batch_index):
    X_target_set = to_numpy(test_task[X_t][batch_index]) # [Nt, 2]
    Y_target_set = to_numpy(test_task[Y_t][batch_index].squeeze(1))# [Nt] # ground truth
    
    X_context_set = to_numpy(test_task[X_c][batch_index]) # [Nc, 2]
    Y_context_set = to_numpy(test_task[Y_c][batch_index].squeeze(1)) # [Nc]        
    
    Y_pred_mean = to_numpy(y_pred_mean[batch_index].squeeze(1)) # [Nt]
    Y_pred_std = to_numpy(y_pred_std[batch_index].squeeze(1)) # [Nt]
    
    rows_target = X_target_set[:, 0] # [Nt]
    cols_target = X_target_set[:, 1] # [Nt]
    
    rows_context = X_context_set[:, 0] # [Nc]
    cols_context = X_context_set[:, 1] # [Nc]
    
    context_pixels = set(map(tuple, X_context_set))
    target_pixels = set(map(tuple, X_target_set))

    non_context_pixels = np.array(list(target_pixels - context_pixels))

    rows_non_context = non_context_pixels[:, 0]
    cols_non_context = non_context_pixels[:, 1]
    
    # unnorm lons(rows) and lats(cols) before visualization, only for SST
    if args.dataset == SST_KEY:
        rows_non_context, cols_non_context = unnormalize_lons_lats(config, rows_non_context, cols_non_context)
        rows_context, cols_context = unnormalize_lons_lats(config, rows_context, cols_context)
        rows_target, cols_target = unnormalize_lons_lats(config, rows_target, cols_target)
    
    return rows_non_context, cols_non_context, rows_context, cols_context, rows_target, cols_target, Y_pred_mean, Y_pred_std, Y_context_set, Y_target_set


def visualize_placement_mnist(args, config, y_pred_mean, y_pred_std, test_task, rmse, nll, batch_index):
    img_shape=(28, 28)
    vmin, vmax = 0.0, 1.0
    dpi = 150
    
    # context set | mean | std | ground truth
    fig, axes = plt.subplots(1, 4, figsize=(20, 5), dpi=dpi, constrained_layout=True)
    
    def plot_panel(ax, rows, cols, values=None, title=None, cmap="gray", marker_size=70, fontsize=10):
        if values is None:
            sc = ax.scatter(
                rows, cols,
                color='#000099', # non context set, blue
                marker='s', s=marker_size,
                vmin=vmin, vmax=vmax, edgecolors='none'
            )
        else:
            sc = ax.scatter(
                rows, cols,
                c=values, cmap=cmap, marker='s', s=marker_size,
                vmin=vmin, vmax=vmax, edgecolors='none'
            )
        ax.set_xlim(-0.5, img_shape[0] - 0.5)
        ax.set_ylim(img_shape[1] - 0.5, -0.5)
        ax.set_aspect('equal')
        ax.set_xticks([])
        ax.set_yticks([])
        if title is not None:
            ax.set_title(title, fontsize=fontsize)
        return sc
    
    
    rows_non_context, cols_non_context, rows_context, cols_context, rows_target, cols_target, Y_pred_mean, Y_pred_std, Y_context_set, Y_target_set = preprocess_visualization_data(args, config, test_task, y_pred_mean, y_pred_std, batch_index)
    
    # context points
    plot_panel(axes[0], rows_non_context, cols_non_context) # non context set, blue
    sc_context_set = plot_panel(axes[0], rows_context, cols_context, Y_context_set, title=r'Context Set $\mathcal{C}$')
    
    # NOTE: plot colormaps
    # target points
    sc_mean = plot_panel(axes[1], rows_target, cols_target, Y_pred_mean, title='mean')
    sc_std = plot_panel(axes[2], rows_target, cols_target, Y_pred_std, title='std')
    sc_ground_truth = plot_panel(axes[3], rows_target, cols_target, Y_target_set, title='ground truth')
    
    fname = f'{MAIN_EXPERIMENTS_FOLDER}/{args.experiment_folder}/{args.sensor_placement_folder}/{args.acq_fnc_folder}/plot.png'
    plt.savefig(fname, dpi=dpi, bbox_inches='tight')
    plt.close(fig)
    print(f'\n{fname} saved.\n')


def visualize_placement_sst(args, config, y_pred_mean, y_pred_std, test_task, rmse, nll, batch_index):
    MIN_LON, MAX_LON = config["longitude_range"][0], config["longitude_range"][1]
    MIN_LAT, MAX_LAT = config["latitude_range"][0], config["latitude_range"][1]
    dpi = 150
    
    # context set | mean | std | ground truth
    fig, axes = plt.subplots(1, 4, figsize=(20, 5), dpi=dpi, subplot_kw={'projection': ccrs.PlateCarree()})
    
    
    def plot_panel(ax, longitudes, latitudes, values, title=None, cmap="inferno", marker_size=4, fontsize=10):
        sc = ax.scatter(
            longitudes, latitudes,
            c=values, cmap=cmap, marker='s', s=marker_size,
            transform=ccrs.PlateCarree() #vmin=vmin, vmax=vmax, edgecolors='none'
        )
        ax.set_xlim(MIN_LON, MAX_LON)
        ax.set_ylim(MIN_LAT, MAX_LAT)
        ax.add_feature(cfeature.COASTLINE)
        ax.add_feature(cfeature.BORDERS, linestyle=':')
        ax.add_feature(cfeature.LAND, edgecolor='black', facecolor='lightgray')
        ax.add_feature(cfeature.OCEAN, facecolor='lightblue')
        gl = ax.gridlines(draw_labels=True, linestyle='--', color='gray', alpha=0.5)
        gl.right_labels = False
        gl.left_labels = False
        gl.top_labels = False
        gl.down_labels = False
        if title is not None:
            ax.set_title(title, fontsize=fontsize)
        return sc


    lons_non_context, lats_non_context, lons_context, lats_context, lons_target, lats_target, Y_pred_mean, Y_pred_std, Y_context_set, Y_target_set = preprocess_visualization_data(args, config, test_task, y_pred_mean, y_pred_std, batch_index)
    
    # only draw context points, dont draw non context set
    sc_context_set = plot_panel(axes[0], lons_context, lats_context, Y_context_set, title=r'Context Set $\mathcal{C}$')
    
    # NOTE: plot colormaps
    # target points
    sc_mean = plot_panel(axes[1], lons_target, lats_target, Y_pred_mean, title='mean')
    sc_std = plot_panel(axes[2], lons_target, lats_target, Y_pred_std, title='std')
    sc_ground_truth = plot_panel(axes[3], lons_target, lats_target, Y_target_set, title='ground truth')
    
    fname = f'{MAIN_EXPERIMENTS_FOLDER}/{args.experiment_folder}/{args.sensor_placement_folder}/{args.acq_fnc_folder}/plot.png'
    plt.savefig(fname, dpi=dpi, bbox_inches='tight')
    plt.close(fig)
    print(f'\n{fname} saved.\n')



def visualize_placement(args, config, y_pred_mean, y_pred_std, test_task, rmse, nll, batch_index=0): # pick single batch item for visualization
    if args.dataset == MNIST_KEY:
        visualize_placement_mnist(args, config, y_pred_mean, y_pred_std, test_task, rmse, nll, batch_index=batch_index)
    elif args.dataset == SST_KEY:
        visualize_placement_sst(args, config, y_pred_mean, y_pred_std, test_task, rmse, nll, batch_index=batch_index)
    else:
        raise Exception(f"Dataset {args.dataset} does not have any visualization!")