#!/bin/bash

# Experiment B: Strategic Overfitting (REG_WEIGHT = 0.0)
DATA=/project/aimm/cboru1106/datasets
TRAINER=MMRL

DATASET=$1

if [ $DATASET == "imagenet" ]; then
    CFG=vit_b16_imagenet
else
    CFG=vit_b16_expB  # Use Experiment B config
fi

SHOTS=16
SEED=1  # Only run seed 1 for energy routing experiment

DIR=output/base2new_energy_routing_expB/train_base/${DATASET}/shots_${SHOTS}/${TRAINER}/${CFG}/seed${SEED}
if [ -d "$DIR" ]; then
    echo "Oops! The results exist at ${DIR} (so skip this job)"
else
    python train.py \
    --root ${DATA} \
    --seed ${SEED} \
    --trainer ${TRAINER} \
    --dataset-config-file configs/datasets/${DATASET}.yaml \
    --config-file configs/trainers/${TRAINER}/${CFG}.yaml \
    --output-dir ${DIR} \
    DATASET.NUM_SHOTS ${SHOTS} \
    DATASET.SUBSAMPLE_CLASSES base \
    TASK B2N \
    TRAINER.MMRL.REG_WEIGHT 0.0
fi
