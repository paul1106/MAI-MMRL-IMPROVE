#!/bin/bash

# Quick experiment runner - Train and test a single dataset or all
# Usage: 
#   ./run_experiment.sh <dataset>        # Run single dataset
#   ./run_experiment.sh all              # Run all pending datasets

CUDA_DEVICE=5

# All available datasets
ALL_DATASETS=("caltech101" "oxford_flowers" "food101" "dtd" "fgvc_aircraft")

# Parse arguments
if [ $# -eq 0 ]; then
    echo "Usage: $0 <dataset_name|all>"
    echo "Available datasets: ${ALL_DATASETS[@]}"
    exit 1
fi

if [ "$1" == "all" ]; then
    DATASETS=("${ALL_DATASETS[@]}")
else
    DATASETS=("$1")
fi

echo "========================================================================"
echo "Running Entropy-based Router Experiments"
echo "CUDA Device: $CUDA_DEVICE"
echo "Datasets: ${DATASETS[@]}"
echo "========================================================================"

for dataset in "${DATASETS[@]}"; do
    echo -e "\n[$(date '+%H:%M:%S')] Processing: $dataset"
    
    # Train
    echo "  → Training..."
    CUDA_VISIBLE_DEVICES=$CUDA_DEVICE bash scripts/mmrl/base2new_train.sh $dataset 2>&1 | tee logs/train_${dataset}.log
    
    # Test
    echo "  → Testing..."
    CUDA_VISIBLE_DEVICES=$CUDA_DEVICE bash scripts/mmrl/base2new_test.sh $dataset 2>&1 | tee logs/test_${dataset}.log
    
    echo "  ✅ Done: $dataset"
done

echo -e "\n========================================================================"
echo "All experiments completed!"
echo "Check logs/ directory for detailed outputs"
echo "========================================================================"
