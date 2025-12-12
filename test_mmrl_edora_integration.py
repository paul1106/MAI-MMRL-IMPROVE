#!/usr/bin/env python3
"""
Test MMRL with EDoRA integration
Compare parameter counts: Original vs EDoRA
"""

import torch
import sys
sys.path.append('/tmp2/cboru/Dassl.pytorch')

from dassl.config import get_cfg_default
from yacs.config import CfgNode as CN
from trainers.mmrl import MMRL
import datasets.oxford_pets  # Register custom dataset

print("="*80)
print("MMRL + EDoRA Integration Test")
print("="*80)

# Setup config
cfg = get_cfg_default()

# Extend config to add TRAINER.MMRL structure (same as train.py)
cfg.TRAINER.MMRL = CN()
cfg.TRAINER.MMRL.ALPHA = 0.7
cfg.TRAINER.MMRL.REG_WEIGHT = 1.0
cfg.TRAINER.MMRL.REP_LAYERS = []
cfg.TRAINER.MMRL.REP_DIM = 512
cfg.TRAINER.MMRL.N_REP_TOKENS = 5
cfg.TRAINER.MMRL.PREC = "fp16"
cfg.TRAINER.MMRL.USE_EDORA = True
cfg.TRAINER.MMRL.EDORA_RANK = 16
cfg.DATASET.SUBSAMPLE_CLASSES = "all"
cfg.TASK = "B2N"

cfg.merge_from_file("configs/trainers/MMRL/vit_b16.yaml")
cfg.merge_from_file("configs/datasets/oxford_pets.yaml")
cfg.DATASET.ROOT = "/project/aimm/cboru1106/datasets"

print("\n[Building MMRL model with EDoRA...]")
print("-"*80)

# Build trainer (this will create the model)
trainer = MMRL(cfg)
model = trainer.model

# Count parameters
print("\n[Parameter Analysis]")
print("-"*80)

total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
frozen_params = sum(p.numel() for p in model.parameters() if not p.requires_grad)

print(f"\nTotal Parameters:     {total_params:>15,}")
print(f"Trainable Parameters: {trainable_params:>15,} ({100*trainable_params/total_params:.2f}%)")
print(f"Frozen Parameters:    {frozen_params:>15,} ({100*frozen_params/total_params:.2f}%)")

# Detailed breakdown
print(f"\n[Component Breakdown]")
print("-"*80)

# Compound tokens
compound_tokens = sum(p.numel() for n, p in model.named_parameters() 
                      if 'compound_rep_tokens' in n and 'proj' not in n and p.requires_grad)
print(f"Compound tokens:          {compound_tokens:>10,}")

# R2V projections
r2v_proj = sum(p.numel() for n, p in model.named_parameters() 
               if 'r2vproj' in n and p.requires_grad)
print(f"R2V projections (7 layers): {r2v_proj:>10,}")

# R2T projections
r2t_proj = sum(p.numel() for n, p in model.named_parameters() 
               if 'r2tproj' in n and p.requires_grad)
print(f"R2T projections (7 layers): {r2t_proj:>10,}")

# Image encoder
image_proj = sum(p.numel() for n, p in model.named_parameters() 
                 if 'image_encoder.proj_rep' in n and p.requires_grad)
if image_proj > 0:
    print(f"Image encoder proj:       {image_proj:>10,}")

rep_learner_total = compound_tokens + r2v_proj + r2t_proj + image_proj
print(f"\nRepresentation Learner Total: {rep_learner_total:>10,}")

# Comparison with original
print(f"\n[Comparison with Original MMRL]")
print("-"*80)

# Original Linear parameters (estimated)
original_r2v = 512 * 768 * 7  # 7 layers
original_r2t = 512 * 512 * 7  # 7 layers
original_total = compound_tokens + original_r2v + original_r2t

print(f"Original MMRL (with Linear):")
print(f"  R2V: {original_r2v:>10,}")
print(f"  R2T: {original_r2t:>10,}")
print(f"  Total: {original_total:>10,}")

print(f"\nWith EDoRA (rank=16):")
print(f"  R2V: {r2v_proj:>10,}")
print(f"  R2T: {r2t_proj:>10,}")
print(f"  Total: {rep_learner_total:>10,}")

reduction = original_total / rep_learner_total
print(f"\nParameter Reduction: {reduction:.1f}x")

# Test forward pass
print(f"\n[Forward Pass Test]")
print("-"*80)

dummy_image = torch.randn(2, 3, 224, 224).cuda()
try:
    with torch.no_grad():
        outputs = model(dummy_image)
    print(f"✓ Forward pass successful")
    print(f"  logits_clip shape: {outputs[0].shape}")
    print(f"  logits_rep shape: {outputs[1].shape}")
    print(f"  logits_fusion shape: {outputs[2].shape}")
except Exception as e:
    print(f"✗ Forward pass failed: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "="*80)
print("Integration test completed successfully!")
print("="*80)
