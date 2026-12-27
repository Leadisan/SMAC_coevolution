source paper_coev/craft_coop/env.sh
export XLA_PYTHON_CLIENT_MEM_FRACTION=.45
V=$PWD/paper_coev/craft_p7
W=$PWD/paper_coev/runs/craft_coop_p7
export PYTHONPATH=$V:$PWD/paper_coev/craft_p2:$PYTHONPATH MPLCONFIGDIR=$M/cache/matplotlib
