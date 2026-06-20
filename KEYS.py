MAIN_CONFIGS_FOLDER = "configs"
MAIN_EXPERIMENTS_FOLDER = "experiments"
MAIN_DATASETS_FOLDER = "datasets"

ARGS_FILENAME = "args"
CONFIG_FILENAME = "config"
MODEL_FILENAME = "model"

ACQ_FNC_DV = "DV" # delta variance, uses total variance reduction as acq fnc
ACQ_FNC_DD = "DD" # delta disagreement, uses total disagreement reduction as acq fnc

APPROX_METHOD_MEAN = "mean"
APPROX_METHOD_MC = "MC"

MNIST_KEY = "mnist"
SST_KEY = "sst"

X_c = "X_c" # context point locations, shape [B, Nc, 2] # 2D locations
Y_c = "Y_c" # context point values, shape [B, Nc, 1] # single variable
X_t = "X_t" # target point locations, shape [B, Nt, 2] # 2D locations
Y_t = "Y_t" # target point values, shape [B, Nt, 1] # single variable