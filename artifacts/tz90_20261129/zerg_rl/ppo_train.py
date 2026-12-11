"""Recurrent KL-PPO, terminal HP shaping and optional opening-group baseline."""
import sys
from rl_v3.ppo_train import main as train


def main(args=None):
    return train([*(sys.argv[1:] if args is None else args), '--race', 'zerg'])


if __name__ == '__main__':
    main()
