"""BC/DAgger on whole Zerg episodes, with opening-grouped holdout."""
import sys
from rl_v3.bc_train import main as train


def main(args=None):
    return train([*(sys.argv[1:] if args is None else args), '--race', 'zerg'])


if __name__ == '__main__':
    main()
