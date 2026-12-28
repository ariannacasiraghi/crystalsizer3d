#!/bin/bash
#SBATCH --job-name=test_fgn_1k
#SBATCH --partition=calder-gpu-hopper
#SBATCH --gres=gpu:nvidia_h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=/scratch-calder/users/%u/job_logs/%x_%j.out

module load calder/cpu miniforge3/26.1.1-3
conda activate crystalsizer3d

cd ~/crystalsizer3d
export USE_CUDA=1
export USE_MLAB=0
export DATA_PATH=/scratch-calder/users/$USER/crystalsizer3d_data

# Do not write core files if the program crashes at shutdown
ulimit -c 0

nvidia-smi

# Options shared by the two runs, so that they differ only in --fgn-noise-dim
GENERAL_ARGS="--dataset-path $HOME/data_calder/subset_1k \
  --use-gpu true --seed 0 \
  --batch-size 32 --n-epochs 5 \
  --n-dataloader-workers 8 --prefetch-factor 3 \
  --log-every-n-batches 5 --checkpoint-every-n-epochs 5 \
  --plot-n-examples 0 --plot-every-n-batches=-1 \
  --augment true \
  --lr-init 1e-4 --lr-pretrained-init 1e-4 --lr-min 1e-5 --lr-decay-epochs 10 \
  --weight-decay 1e-3 --clip-grad-norm 1 \
  --train-material false --train-light false \
  --train-distances true --train-transformation true --train-scale true --train-3d true \
  --w-distances 0 --w-transformation 0 \
  --w-3d 1.0 --w-3d-v-mindists 1.0 --w-3d-v-sinkhorn 0 --w-3d-overshoot 0 \
  --use-support-distance true \
  --train-zingg false --train-generator false \
  --use-canonical-rotations true"
NET_ARGS="timm --model-name regnetz_d8.ra3_in1k --resize-input false"

RUNS_DIR=logs/scripts/train_synthetic/ds=subset_1k

echo "=== 1. Train the deterministic baseline, using the new distance ==="
python scripts/train_synthetic.py $GENERAL_ARGS $NET_ARGS
RUN_BASELINE=$(ls -t $RUNS_DIR/*.json | head -1)   # the most recent run file

echo "=== 2. Train FGN ==="
python scripts/train_synthetic.py $GENERAL_ARGS $NET_ARGS --fgn-noise-dim 32
RUN_FGN=$(ls -t $RUNS_DIR/*.json | head -1)

echo "=== 3. Evaluate the deterministic baseline (K = 1) ==="
python my_scripts/evaluate_fgn.py --model-path $RUN_BASELINE \
  --batch-size 32 --n-workers 8 --seed 0 --n-samples 1

echo "=== 4. Evaluate FGN (K = 8) ==="
python my_scripts/evaluate_fgn.py --model-path $RUN_FGN \
  --batch-size 32 --n-workers 8 --seed 0 --n-samples 8