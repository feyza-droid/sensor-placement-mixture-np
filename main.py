from utils import set_seed, get_args_and_config
from prints import print_args, print_config, print_tasks
from preprocess import preprocess_data
from train import train_model
from eval import eval_model
from timer import Timer


def main():
    timer = Timer()
    timer.start()
    
    args, config = get_args_and_config()
    
    print_args(args)
    print_config(config)
    
    set_seed(config["seed"])
    
    train_tasks, validation_tasks, test_tasks = preprocess_data(args, config)
    print_tasks(train_tasks, validation_tasks, test_tasks)
 
    if args.train: train_model(args, config, train_tasks, validation_tasks)
    else: eval_model(args, config, test_tasks)
    
    timer.stop()
    timer.summary()


if __name__ == '__main__':
    main()