# Entropy-based Router Implementation for MMRL

## Overview
This implementation replaces the manual rule-based feature decoupling in MMRL with an automatic **Entropy-based Router** that dynamically determines the fusion weight based on prediction confidence.

## Key Concept
- **Base Classes (Seen)**: CLIP is confident → Low Entropy → Gate ≈ 1 → Enable MMRL features
- **Novel Classes (Unseen)**: CLIP is uncertain → High Entropy → Gate ≈ 0 → Fallback to original CLIP

## Implementation Details

### 1. Configuration Parameters (`trainers/config.py`)
Added two new hyperparameters with default values:
- **ENTROPY_THRESHOLD**: 2.5 (adjustable based on class count)
- **ENTROPY_SCALE**: 5.0 (controls the sharpness of the gate switch)

These parameters are automatically added to the MMRL config and can be overridden in YAML files.

### 2. CustomCLIP Model Updates (`trainers/mmrl.py`)

#### Initialization
```python
self.entropy_threshold = cfg.TRAINER.MMRL.ENTROPY_THRESHOLD
self.entropy_scale = cfg.TRAINER.MMRL.ENTROPY_SCALE
```

#### Forward Method Logic
1. **Calculate Entropy from CLIP Predictions**:
   ```python
   probs = F.softmax(logits_clip, dim=-1)
   entropy = -(probs * torch.log(probs + 1e-10)).sum(dim=-1)
   ```
   - Formula: H(x) = -∑p(x)log(p(x))
   - Uses zero-shot CLIP predictions as confidence measure

2. **Calculate Dynamic Gate**:
   ```python
   gate = torch.sigmoid(self.entropy_scale * (self.entropy_threshold - entropy))
   ```
   - Sigmoid ensures smooth transition between 0 and 1
   - entropy_threshold: center point of the sigmoid
   - entropy_scale: controls steepness of the transition

3. **Dynamic Fusion**:
   ```python
   logits_fusion = logits_clip + gate * (logits_fusion_base - logits_clip)
   ```
   - Equivalent to: logits_final = (1 - gate) * logits_clip + gate * logits_fusion_base
   - When gate ≈ 1: Use MMRL-enhanced features (Base classes)
   - When gate ≈ 0: Use original CLIP features (Novel classes)

4. **Return Values**:
   - Added `entropy.mean()` and `gate.mean()` to monitor router behavior
   - Allows verification of Base vs Novel class distinction

### 3. Training Loop Updates
- `forward_backward()`: Updated to unpack and log entropy and gate values
- `loss_summary`: Now includes 'entropy' and 'gate' metrics for monitoring
- `test()`: Updated to handle the new return values

### 4. Configuration File (`configs/trainers/MMRL/vit_b16.yaml`)
Added default parameters that can be tuned per-dataset:
```yaml
ENTROPY_THRESHOLD: 2.5  # Entropy threshold for router
ENTROPY_SCALE: 5.0      # Controls sharpness of gate switch
```

## Usage

### Training
The entropy-based router is now automatically used during training. Monitor the logs for:
- **entropy**: Average prediction entropy (lower = more confident)
- **gate**: Average gate value (higher = more MMRL features used)

### Hyperparameter Tuning
Adjust these parameters based on your dataset:
- **ENTROPY_THRESHOLD**: 
  - Larger for datasets with many classes (higher baseline entropy)
  - Smaller for datasets with few classes (lower baseline entropy)
  - Typical range: 1.5 - 3.5

- **ENTROPY_SCALE**:
  - Larger for sharper switching (more binary behavior)
  - Smaller for smoother transitions
  - Typical range: 3.0 - 10.0

### Monitoring
During training/testing, check:
1. **Base classes**: Should show low entropy (~1-2) and high gate (~0.8-1.0)
2. **Novel classes**: Should show high entropy (~3-5) and low gate (~0.0-0.2)
3. If the distinction is unclear, adjust ENTROPY_THRESHOLD and ENTROPY_SCALE

## Benefits
1. ✅ **Automatic**: No manual rules needed for Base vs Novel
2. ✅ **Adaptive**: Responds to model's actual confidence
3. ✅ **Smooth**: Graceful transitions rather than hard switches
4. ✅ **Interpretable**: Entropy and gate values provide insights
5. ✅ **Backward Compatible**: Original alpha-based fusion still computed

## Files Modified
- `trainers/config.py`: Added default entropy router parameters
- `trainers/mmrl.py`: Implemented entropy calculation, gate mechanism, and dynamic fusion
- `configs/trainers/MMRL/vit_b16.yaml`: Added configurable parameters with defaults
