#!/bin/sh
#BSUB -q gpuv100
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -J sweep_pinn
#BSUB -n 4
#BSUB -W 12:00
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=64GB]"
#BSUB -o logs/%J.out
#BSUB -e logs/%J.err


echo "Running script..."

nvidia-smi
#module swap python3/3.10.2
#module swap cuda/12.1

source ../miniconda3/bin/activate

#export PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:128,garbage_collection_threshold:0.9,expandable_segments:true"

#python create_dataset_d.py
python test_sweep.py


