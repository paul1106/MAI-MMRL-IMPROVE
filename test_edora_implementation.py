#!/usr/bin/env python3
"""
Test EDoRA implementation
Verify parameter counts and forward pass
"""

import torch
import torch.nn as nn
from trainers.edora import EDoRALinear

print("="*80)
print("Testing EDoRA Implementation")
print("="*80)

# Test 1: EDoRALinear module
print("\n[Test 1] EDoRALinear Module")
print("-"*80)

edora = EDoRALinear(512, 768, rank=16)
print(f"Input dim: 512, Output dim: 768, Rank: 16")

trainable = sum(p.numel() for p in edora.parameters() if p.requires_grad)
frozen = sum(p.numel() for p in edora.parameters() if not p.requires_grad)
print(f"Trainable params: {trainable:,} (R: 256, m: 768)")
print(f"Frozen params: {frozen:,} (A: 8,192, B: 12,288)")

x = torch.randn(4, 5, 512)  # (batch, tokens, features)
out = edora(x)
print(f"Forward pass: {x.shape} -> {out.shape}")
assert out.shape == (4, 5, 768), "Output shape mismatch!"
print("✓ Forward pass successful")

# Test 2: Parameter efficiency comparison
print("\n[Test 2] Parameter Efficiency Comparison")
print("-"*80)

# Original Linear
linear = nn.Linear(512, 768)
linear_params = sum(p.numel() for p in linear.parameters())

# EDoRA
edora_params = trainable  # Only count trainable

print(f"Original Linear (512→768): {linear_params:,} params")
print(f"EDoRA (rank=16):           {edora_params:,} params")
print(f"Reduction factor:          {linear_params/edora_params:.1f}x")

# Test 3: Different Ranks
print("\n[Test 3] Different Ranks")
print("-"*80)

for rank in [8, 16, 32]:
    edora_r = EDoRALinear(512, 768, rank=rank)
    trainable_r = sum(p.numel() for p in edora_r.parameters() if p.requires_grad)
    print(f"Rank {rank:2d}: {trainable_r:>6,} trainable params ({linear_params/trainable_r:>6.1f}x reduction)")

# Test 4: For MMRL projections
print("\n[Test 4] MMRL Projection Heads")
print("-"*80)

# R2V: 512 → 768
r2v_linear = nn.Linear(512, 768)
r2v_edora = EDoRALinear(512, 768, rank=16)

# R2T: 512 → 512  
r2t_linear = nn.Linear(512, 512)
r2t_edora = EDoRALinear(512, 512, rank=16)

r2v_linear_params = sum(p.numel() for p in r2v_linear.parameters())
r2v_edora_params = sum(p.numel() for p in r2v_edora.parameters() if p.requires_grad)
r2t_linear_params = sum(p.numel() for p in r2t_linear.parameters())
r2t_edora_params = sum(p.numel() for p in r2t_edora.parameters() if p.requires_grad)

print(f"R2V (512→768):")
print(f"  Linear: {r2v_linear_params:>8,} params")
print(f"  EDoRA:  {r2v_edora_params:>8,} params ({r2v_linear_params/r2v_edora_params:.1f}x reduction)")

print(f"\nR2T (512→512):")
print(f"  Linear: {r2t_linear_params:>8,} params")
print(f"  EDoRA:  {r2t_edora_params:>8,} params ({r2t_linear_params/r2t_edora_params:.1f}x reduction)")

print(f"\n7 layers R2V + 7 layers R2T:")
total_linear = (r2v_linear_params + r2t_linear_params) * 7
total_edora = (r2v_edora_params + r2t_edora_params) * 7
print(f"  Linear: {total_linear:>10,} params")
print(f"  EDoRA:  {total_edora:>10,} params")
print(f"  Reduction: {total_linear/total_edora:.1f}x")

print("\n" + "="*80)
print("All tests completed!")
print("="*80)
