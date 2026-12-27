set -eu
M=$PWD/paper_coev/craft_coop
R=$PWD/paper_coev/runs/craft_coop_p1
P=$M/.venv/bin/python
export PYTHONPATH=$PWD:$M:$M/MA-Craftax/craftax
export PYTHONDONTWRITEBYTECODE=1 TMPDIR=$M/tmp XDG_CACHE_HOME=$M/cache CUDA_CACHE_PATH=$M/cache/cu
export JAX_COMPILATION_CACHE_DIR=$M/cache/jax JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0.5
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 JAX_PLATFORMS=cuda,cpu
export XLA_PYTHON_CLIENT_MEM_FRACTION=.73
nv=/home/ubuntu/yunpan/miniconda3/envs/competition/lib/python3.11/site-packages/nvidia
export LD_LIBRARY_PATH=$(printf '%s:' "$nv"/*/lib)
nvcc=$M/.venv/lib/python3.11/site-packages/nvidia/cuda_nvcc
export PATH=$nvcc/bin:$PATH XLA_FLAGS="--xla_gpu_cuda_data_dir=$nvcc"
