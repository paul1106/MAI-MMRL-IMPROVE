"""
Calculate parameter savings with EDoRA
"""

print("="*80)
print("EDoRA Parameter Savings Analysis")
print("="*80)

# Configuration
rep_dim = 512
visual_dim = 768
text_dim = 512
num_layers = 7
edora_rank = 16

print("\n[Original MMRL with Linear Layers]")
print("-" * 80)

# R2V: rep_dim -> visual_dim
r2v_params_per_layer = rep_dim * visual_dim
r2v_total = r2v_params_per_layer * num_layers
print(f"R2V projection ({rep_dim}→{visual_dim}):")
print(f"  Per layer: {rep_dim} × {visual_dim} = {r2v_params_per_layer:,} params")
print(f"  {num_layers} layers: {r2v_params_per_layer:,} × {num_layers} = {r2v_total:,} params")

# R2T: rep_dim -> text_dim
r2t_params_per_layer = rep_dim * text_dim
r2t_total = r2t_params_per_layer * num_layers
print(f"\nR2T projection ({rep_dim}→{text_dim}):")
print(f"  Per layer: {rep_dim} × {text_dim} = {r2t_params_per_layer:,} params")
print(f"  {num_layers} layers: {r2t_params_per_layer:,} × {num_layers} = {r2t_total:,} params")

original_total = r2v_total + r2t_total
print(f"\nTotal projection parameters: {original_total:,}")

print("\n[MMRL with EDoRA (rank={})".format(edora_rank))
print("-" * 80)

# EDoRA R2V
# Trainable: R (rank × rank) + m (visual_dim)
edora_r2v_per_layer = edora_rank * edora_rank + visual_dim
edora_r2v_total = edora_r2v_per_layer * num_layers
# Frozen: A (visual_dim × rank) + B (rank × rep_dim)
frozen_r2v_per_layer = (visual_dim * edora_rank) + (edora_rank * rep_dim)
frozen_r2v_total = frozen_r2v_per_layer * num_layers

print(f"R2V projection ({rep_dim}→{visual_dim}):")
print(f"  Trainable per layer: {edora_rank}² + {visual_dim} = {edora_r2v_per_layer:,} params")
print(f"  Frozen per layer: ({visual_dim}×{edora_rank}) + ({edora_rank}×{rep_dim}) = {frozen_r2v_per_layer:,} params")
print(f"  {num_layers} layers trainable: {edora_r2v_per_layer:,} × {num_layers} = {edora_r2v_total:,} params")
print(f"  {num_layers} layers frozen: {frozen_r2v_per_layer:,} × {num_layers} = {frozen_r2v_total:,} params")

# EDoRA R2T
edora_r2t_per_layer = edora_rank * edora_rank + text_dim
edora_r2t_total = edora_r2t_per_layer * num_layers
frozen_r2t_per_layer = (text_dim * edora_rank) + (edora_rank * rep_dim)
frozen_r2t_total = frozen_r2t_per_layer * num_layers

print(f"\nR2T projection ({rep_dim}→{text_dim}):")
print(f"  Trainable per layer: {edora_rank}² + {text_dim} = {edora_r2t_per_layer:,} params")
print(f"  Frozen per layer: ({text_dim}×{edora_rank}) + ({edora_rank}×{rep_dim}) = {frozen_r2t_per_layer:,} params")
print(f"  {num_layers} layers trainable: {edora_r2t_per_layer:,} × {num_layers} = {edora_r2t_total:,} params")
print(f"  {num_layers} layers frozen: {frozen_r2t_per_layer:,} × {num_layers} = {frozen_r2t_total:,} params")

edora_trainable_total = edora_r2v_total + edora_r2t_total
edora_frozen_total = frozen_r2v_total + frozen_r2t_total
edora_total = edora_trainable_total + edora_frozen_total

print(f"\nTotal trainable parameters: {edora_trainable_total:,}")
print(f"Total frozen parameters: {edora_frozen_total:,}")
print(f"Total parameters: {edora_total:,}")

print("\n[Parameter Savings Summary]")
print("=" * 80)

# Total reduction
print(f"Original total parameters:     {original_total:,}")
print(f"EDoRA trainable parameters:    {edora_trainable_total:,}")
print(f"EDoRA frozen parameters:       {edora_frozen_total:,}")
print(f"EDoRA total parameters:        {edora_total:,}")

savings = original_total - edora_trainable_total
savings_ratio = original_total / edora_trainable_total
print(f"\nTrainable parameters saved:    {savings:,}")
print(f"Reduction factor:              {savings_ratio:.1f}x")
print(f"Trainable ratio:               {edora_trainable_total/original_total*100:.2f}%")

# Storage comparison
print(f"\n[Storage Comparison]")
print("-" * 80)
print(f"Original model (fp32):         {original_total * 4 / 1024 / 1024:.2f} MB")
print(f"EDoRA trainable (fp32):        {edora_trainable_total * 4 / 1024 / 1024:.2f} MB")
print(f"EDoRA frozen (fp32):           {edora_frozen_total * 4 / 1024 / 1024:.2f} MB")
print(f"EDoRA total (fp32):            {edora_total * 4 / 1024 / 1024:.2f} MB")

print("\n[Per-Component Breakdown]")
print("=" * 80)
print(f"{'Component':<30} {'Original':>15} {'EDoRA Train':>15} {'Reduction':>12}")
print("-" * 80)
print(f"{'R2V (7 layers)':<30} {r2v_total:>15,} {edora_r2v_total:>15,} {r2v_total/edora_r2v_total:>11.1f}x")
print(f"{'R2T (7 layers)':<30} {r2t_total:>15,} {edora_r2t_total:>15,} {r2t_total/edora_r2t_total:>11.1f}x")
print("-" * 80)
print(f"{'Total':<30} {original_total:>15,} {edora_trainable_total:>15,} {savings_ratio:>11.1f}x")

print("\n" + "=" * 80)
