cd /home/ubuntu/yunpan/RSI-STAR
export PYTHONPATH=$PWD PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TMPDIR=$PWD/paper_coev/.tmp XDG_CACHE_HOME=$PWD/paper_coev/.cache
export PATH="/home/ubuntu/.local/bin:$PATH"
O=paper_coev/runs/bicoskill_v11_1m_s4100
P=baselines/.venv-marl/bin/python
