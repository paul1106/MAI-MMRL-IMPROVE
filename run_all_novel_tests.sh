#!/bin/bash

# Run Novel class testing for all datasets to collect real entropy statistics

CUDA_DEVICE=0
export CUDA_VISIBLE_DEVICES=$CUDA_DEVICE

DATA=/project/aimm/cboru1106/datasets
TRAINER=MMRL

DATASETS=(
    "oxford_pets"
    "eurosat"
    "caltech101"
    "oxford_flowers"
    "food101"
    "dtd"
    "fgvc_aircraft"
)

SEEDS=(1 2 3)

echo "========================================================================"
echo "Running Novel Class Testing for All Datasets"
echo "GPU: $CUDA_DEVICE"
echo "========================================================================"

for DATASET in "${DATASETS[@]}"; do
    echo -e "\n[$(date '+%H:%M:%S')] Testing Novel classes: $DATASET"
    
    for SEED in "${SEEDS[@]}"; do
        echo "  Seed $SEED..."
        
        python train.py \
        --root ${DATA} \
        --seed ${SEED} \
        --trainer ${TRAINER} \
        --dataset-config-file configs/datasets/${DATASET}.yaml \
        --config-file configs/trainers/MMRL/vit_b16.yaml \
        --output-dir output/base2new/test_new/${DATASET}/shots_16/MMRL/vit_b16/seed${SEED} \
        --model-dir output/base2new/train_base/${DATASET}/shots_16/MMRL/vit_b16/seed${SEED} \
        --load-epoch 50 \
        --eval-only \
        DATASET.NUM_SHOTS 16 \
        DATASET.SUBSAMPLE_CLASSES new \
        TASK B2N
        
        if [ $? -eq 0 ]; then
            echo "    ✅ Seed $SEED completed"
        else
            echo "    ❌ Seed $SEED failed"
        fi
    done
    
    echo "  ✅ $DATASET Novel testing completed"
done

echo -e "\n========================================================================"
echo "All Novel Testing Completed!"
echo "========================================================================"
echo -e "\nYou can now run: python visualize_all_entropy_combined.py"
echo "to generate real Base vs Novel entropy distributions"
