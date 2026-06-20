from KEYS import MNIST_KEY, SST_KEY
from preprocess_mnist import preprocess_data_mnist
from preprocess_sst import preprocess_data_sst

def preprocess_data(args, config):
    print(f"Loading and preprocessing data for dataset: {args.dataset}... This may take a while.")

    if args.dataset == MNIST_KEY:
        return preprocess_data_mnist(args, config)
    elif args.dataset == SST_KEY:
        return preprocess_data_sst(args, config)
    # NOTE: if you want to add a new dataset, make sure you add the KEY to KEYS.py and write your own preprocess for the dataset
    else:
        raise ValueError(f"Unknown dataset: {args.dataset}")