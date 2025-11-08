#!/bin/bash
# Launch script for GPT-1B training with FSDP on 6x H200 GPUs

echo "========================================="
echo "GPT-1B Training Launch Script"
echo "========================================="
echo ""

# Disable HF transfer (it requires extra package)
export HF_HUB_ENABLE_HF_TRANSFER=0

# Load environment variables
if [ -f .env ]; then
    echo "Loading environment variables from .env..."
    export $(cat .env | grep -v '^#' | xargs)
fi

# Check GPUs
echo "Checking GPUs..."
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo ""

# Get number of GPUs
NUM_GPUS=$(nvidia-smi --list-gpus | wc -l)
echo "Number of GPUs detected: $NUM_GPUS"
echo ""

# Check if CUDA is available
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
python -c "import torch; print(f'GPU count: {torch.cuda.device_count()}')"
echo ""

# Choose training mode
if [ "$1" == "single" ]; then
    echo "Starting single-GPU training..."
    python train.py --config config.yaml
elif [ "$1" == "debug" ]; then
    echo "Starting debug mode (single GPU, verbose)..."
    python -u train.py --config config.yaml 2>&1 | tee logs/training_debug.log
else
    echo "Starting multi-GPU training with FSDP on $NUM_GPUS GPUs..."
    mkdir -p logs
    torchrun \
        --nproc_per_node=$NUM_GPUS \
        --master_port=29500 \
        train.py \
        --config config.yaml \
        2>&1 | tee logs/training.log
fi

echo ""
echo "Training script finished!"
echo "Check logs/training.log for full output"
