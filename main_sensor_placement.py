from utils import set_seed, get_args_and_config_sensor_placement
from prints import print_args, print_config
from timer import Timer
from sensor_placement import sensor_placement
from preprocess import preprocess_data

def main_sensor_placement():
    timer = Timer()
    timer.start()
    
    args, config = get_args_and_config_sensor_placement()
    
    print_args(args)
    print_config(config)
    
    set_seed(config["seed"])
    
    _, _, test_tasks = preprocess_data(args, config)
    sensor_placement(args, config, test_tasks)
    
    timer.stop()
    timer.summary()

if __name__ == '__main__':
    main_sensor_placement()