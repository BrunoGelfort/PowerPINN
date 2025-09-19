#!/bin/sh
#BSUB -q gpuv100
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -J sweep_pinn
#BSUB -n 4
#BSUB -W 12:00
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=12GB]"
#BSUB -o logs/%J.out
#BSUB -e logs/%J.err


echo "Running script..."

nvidia-smi
#module swap python3/3.10.2
#module swap cuda/12.1
# need 90GB rusage 

source ../miniconda3/bin/activate

python create_dataset_d.py
#python test_sweep.py


