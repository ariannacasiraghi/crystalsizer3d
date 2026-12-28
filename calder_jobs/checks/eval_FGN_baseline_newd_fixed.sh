#!/bin/bash
#SBATCH --job-name=eval_FGN_baseline_newd_fixed
#SBATCH --partition=calder-gpu-hopper
#SBATCH --gres=gpu:nvidia_h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch-calder/users/%u/job_logs/%x_%j.out

module load calder/cpu miniforge3/26.1.1-3
conda activate crystalsizer3d

cd ~/crystalsizer3d
export USE_CUDA=1
export USE_MLAB=0
export DATA_PATH=/scratch-calder/users/$USER/crystalsizer3d_data

# Do not write core files if the program crashes at shutdown
ulimit -c 0

# Run 3 (L3d only, deterministic): full test set, K = 1
python my_scripts/evaluate_fgn.py \
  --model-path ~/crystalsizer3d/logs/scripts/train_synthetic/ds=support_materials/32691d7d8075c7a0c2c9f529b2f59bbe_202612041953.json \
  --batch-size 32 --n-workers 8 --seed 0 \
  --n-samples 1 \
  --out-dir /scratch-calder/users/$USER/fgn_eval_newd_fixed