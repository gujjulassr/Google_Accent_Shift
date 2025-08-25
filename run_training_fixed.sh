#!/bin/bash

# Set environment variables for better performance
export CUDA_VISIBLE_DEVICES=0,1  # Adjust based on your GPU setup
export OMP_NUM_THREADS=1
export CUDA_LAUNCH_BLOCKING=1

# Navigate to the project directory
cd /raid/ai23mtech02001/vits_multi_dts

# Activate the conda environment (adjust path as needed)
source /raid/ai23mtech02001/micromamba/etc/profile.d/micromamba.sh
micromamba activate vits

# Clear GPU memory before starting
python -c "import torch; torch.cuda.empty_cache()"

# Run the fixed training script
echo "Starting VITS training with fixed configuration..."
python train_ms_fixed.py -c ./datasets/vctk_base/config_fixed.yaml -m vctk_base

echo "Training completed or interrupted." 