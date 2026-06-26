import os
import argparse
import yaml
from LScene import Scene

def load_config(path):
    with open(path, 'r') as f:
        cfg = yaml.safe_load(f)

    config = dict()
    for key, value in cfg.items():
        for k, v in value.items():
            config[k] = v

    return config

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('config', type=str, help='Path to the config file.')
    args = parser.parse_args()
    if not os.path.exists(args.config):
        print('Error: path not exist')
        exit(0)
    config = load_config(args.config)
    scene = Scene(config)
    scene.action()
