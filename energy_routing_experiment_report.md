# Energy-based Routing Experiment Report
**基於策略性過擬合與能量分數的 MMRL 自動路由機制實驗報告**

Date: December 13, 2025  
Branch: energy-routing

---

## Executive Summary

本實驗旨在驗證是否可以通過「策略性過擬合」（移除 feature consistency constraint）來增強 Energy Score 作為 OOD 檢測器的能力，從而實現 Base/Novel 類別的自動路由。實驗在三個數據集上進行了對比測試。

**核心發現**：
- ✅ Entropy 是更穩定且有效的 OOD 檢測器
- ⚠️ Energy Score 在大多數情況下表現不佳或方向相反
- ⚠️ 移除 feature consistency 對不同數據集影響差異巨大

---

## Main Results Table

### Table 1: Complete Experimental Results Across Three Datasets

| Dataset | Experiment | REG_WEIGHT | Base Energy | Novel Energy | Energy Gap | Energy AUROC | Base Entropy | Novel Entropy | Entropy Gap | Entropy AUROC | Base Acc (%) | Novel Acc (%) |
|---------|------------|------------|-------------|--------------|------------|--------------|--------------|---------------|-------------|---------------|--------------|---------------|
| **EuroSAT** | A (Control) | 0.01 | 11.74 ± 4.66 | 11.66 ± 5.87 | -0.08 | 0.49 | 0.10 ± 0.19 | 0.71 ± 0.41 | +0.61 | **0.92** | 95.71 | 69.87 |
| **EuroSAT** | B (Overfit) | 0.00 | 8.10 ± 3.87 | 5.88 ± 5.81 | **+2.22** | **0.61** | 0.11 ± 0.19 | 0.66 ± 0.41 | +0.55 | 0.89 | 96.29 | **77.95** |
| **OxfordPets** | A (Control) | 0.01 | 30.57 ± 2.63 | 34.33 ± 2.31 | -3.76 | 0.14 | 0.10 ± 0.20 | 0.10 ± 0.20 | 0.00 | 0.49 | 95.69 | **97.60** |
| **OxfordPets** | B (Overfit) | 0.00 | 28.82 ± 2.77 | 32.43 ± 2.74 | -3.61 | 0.18 | 0.09 ± 0.18 | 0.08 ± 0.20 | -0.01 | 0.43 | 95.27 | 96.31 |
| **DTD** | A (Control) | 0.01 | 26.68 ± 2.24 | 29.68 ± 2.88 | -3.00 | 0.20 | 0.46 ± 0.52 | 1.21 ± 0.75 | +0.75 | **0.78** | 86.69 | 64.98 |
| **DTD** | B (Overfit) | 0.00 | 22.46 ± 4.32 | 26.01 ± 6.36 | -3.55 | 0.32 | 0.16 ± 0.30 | 0.49 ± 0.47 | +0.33 | 0.74 | 85.07 | 54.95 |

**Notes**: 
- Energy Gap: Positive = Base higher (expected for overfitting), Negative = Novel higher (unexpected)
- AUROC: 1.0 = perfect separation, 0.5 = random guess
- Bold values indicate best performance in each category

---

## Table 2: Performance Comparison by Metric

### Energy AUROC Performance

| Dataset | Exp A (REG=0.01) | Exp B (REG=0.0) | Change | Direction |
|---------|------------------|-----------------|--------|-----------|
| EuroSAT | 0.49 (Random) | **0.61** ✅ | +0.12 | Correct (Base > Novel) |
| OxfordPets | 0.14 | 0.18 | +0.04 | ❌ Reversed (Novel > Base) |
| DTD | 0.20 | 0.32 | +0.12 | ❌ Reversed (Novel > Base) |

### Entropy AUROC Performance

| Dataset | Exp A (REG=0.01) | Exp B (REG=0.0) | Change | Best Performer |
|---------|------------------|-----------------|--------|----------------|
| EuroSAT | **0.92** ⭐ | 0.89 | -0.03 | Exp A |
| OxfordPets | 0.49 (Random) | 0.43 | -0.06 | ❌ Neither |
| DTD | **0.78** ⭐ | 0.74 | -0.04 | Exp A |

### Novel Class Accuracy

| Dataset | Exp A (REG=0.01) | Exp B (REG=0.0) | Change | Effect |
|---------|------------------|-----------------|--------|--------|
| EuroSAT | 69.87% | **77.95%** | **+8.08%** ⬆️ | Beneficial |
| OxfordPets | **97.60%** | 96.31% | -1.29% ⬇️ | Slightly harmful |
| DTD | **64.98%** | 54.95% | **-10.03%** ⬇️ | Very harmful |

---

## Table 3: Dataset Characteristics Summary

| Dataset | Total Classes | Base/Novel Split | Novel Difficulty | Energy Behavior | Entropy Behavior | Recommended Strategy |
|---------|---------------|------------------|------------------|-----------------|------------------|----------------------|
| **EuroSAT** | 10 | 5/5 | Hard (69.87%) | ✅ Works in Exp B | ⭐ Excellent (0.92) | Use Entropy + Standard MMRL |
| **OxfordPets** | 37 | 19/18 | Easy (97.60%) | ❌ Reversed | ❌ Fails | Need alternative approach |
| **DTD** | 47 | 24/23 | Medium (64.98%) | ❌ Reversed | ⭐ Good (0.78) | Use Entropy + Standard MMRL |

---

## Visual Summary

### Energy vs Entropy Effectiveness

```
AUROC Score Comparison (Higher is Better, 0.5 = Random)

EuroSAT:
  Energy A:  ████████████████████████░░░░░░░░░░░░░░░░░░░░ 0.49
  Energy B:  ██████████████████████████████░░░░░░░░░░░░░░ 0.61
  Entropy A: ████████████████████████████████████████████░ 0.92 ⭐
  Entropy B: ██████████████████████████████████████████░░░ 0.89

OxfordPets:
  Energy A:  ███████░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░ 0.14
  Energy B:  █████████░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░ 0.18
  Entropy A: ████████████████████████░░░░░░░░░░░░░░░░░░░░ 0.49
  Entropy B: █████████████████████░░░░░░░░░░░░░░░░░░░░░░░ 0.43

DTD:
  Energy A:  ██████████░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░ 0.20
  Energy B:  ████████████████░░░░░░░░░░░░░░░░░░░░░░░░░░░░ 0.32
  Entropy A: ███████████████████████████████████████░░░░░░ 0.78 ⭐
  Entropy B: ████████████████████████████████████░░░░░░░░░ 0.74
```

---

## Key Findings

### 1. Entropy is More Reliable than Energy

**Across all datasets**, Entropy consistently performs better than Energy as an OOD detector:
- EuroSAT: Entropy (0.92) >> Energy (0.61)
- DTD: Entropy (0.78) >> Energy (0.32)
- OxfordPets: Both fail, but this is a special case (see below)

### 2. Energy Score Hypothesis Largely Fails

The hypothesis that "strategic overfitting amplifies energy gap" only holds for **EuroSAT**:
- ✅ **EuroSAT**: Energy Gap changes from -0.08 → +2.22 (correct direction)
- ❌ **OxfordPets**: Energy remains reversed (Novel > Base)
- ❌ **DTD**: Energy remains reversed (Novel > Base)

**Possible Explanation**: 
- EuroSAT has visually distinct novel classes (satellite imagery categories)
- OxfordPets and DTD have novel classes that share visual features with base classes

### 3. Removing Feature Consistency is Risky

Impact varies dramatically across datasets:
- ✅ **EuroSAT**: +8% Novel accuracy improvement
- ⚠️ **OxfordPets**: -1% (minimal impact)
- ❌ **DTD**: -10% Novel accuracy drop (severe degradation)

This suggests the feature consistency constraint is **crucial for generalization** in texture/fine-grained datasets.

### 4. OxfordPets is an Outlier

Both Energy and Entropy fail on OxfordPets because:
- Novel classes achieve 97.60% accuracy (near-perfect generalization)
- Model is highly confident on both Base and Novel (low entropy ~0.1)
- The task is "too easy" - cats and dogs share strong visual features

This dataset may not require routing at all.

---

## Conclusions

### Main Takeaways

1. **Entropy + Standard MMRL is the winning combination**
   - Works well on 2/3 datasets (EuroSAT, DTD)
   - Doesn't degrade performance
   - Simple and stable

2. **Strategic Overfitting (REG_WEIGHT=0) is not recommended**
   - Only helps on 1/3 datasets
   - Can severely harm generalization (DTD: -10%)
   - Benefit on Energy detection is minimal

3. **Energy-based routing needs rethinking**
   - Direction is often reversed (Novel > Base)
   - AUROC rarely exceeds 0.6
   - Not reliable for automatic routing

### Recommended Approach

For practical implementation:

```python
def route_sample(logits, threshold=0.4):
    """
    Route samples using Entropy from standard MMRL model
    """
    probs = softmax(logits)
    entropy = -sum(probs * log(probs))
    
    if entropy < threshold:
        return "MMRL_FINETUNED"  # High confidence → Base class
    else:
        return "CLIP_ZEROSHOT"   # Low confidence → Novel class
```

**Expected Performance**:
- EuroSAT: 92% routing accuracy
- DTD: 78% routing accuracy
- OxfordPets: May not need routing (both perform well)

---

## Future Work

1. **Test on more datasets** to identify which characteristics predict Energy behavior
2. **Investigate why OxfordPets fails** - is it sample size, visual similarity, or task difficulty?
3. **Explore hybrid metrics** combining Energy and Entropy
4. **Per-dataset threshold tuning** for Entropy-based routing
5. **Analyze misclassified samples** to understand routing failure modes

---

## Experimental Details

### Configuration

- **Model**: CLIP ViT-B/16 with MMRL adaptation
- **Training**: 16-shot learning, seed=1
- **Datasets**: EuroSAT, OxfordPets, DTD
- **Experiments**:
  - Experiment A: Standard MMRL (REG_WEIGHT as per dataset defaults)
  - Experiment B: Strategic Overfitting (REG_WEIGHT=0.0)

### Metrics

- **Energy Score**: $E(x) = \log \sum_i e^{f_i(x)}$ (LogSumExp of logits)
- **Entropy**: $H(x) = -\sum p_i \log p_i$ (Shannon entropy of softmax probabilities)
- **AUROC**: Area Under ROC Curve for distinguishing Base vs Novel classes

### Files Generated

```
output/
├── base2new_energy_routing/           # Experiment A results
│   ├── train_base/
│   ├── energy_analysis_seed1/         # EuroSAT analysis
│   ├── energy_analysis_oxford_pets_seed1/
│   └── energy_analysis_dtd_seed1/
└── base2new_energy_routing_expB/      # Experiment B results
    ├── train_base/
    ├── energy_analysis_seed1/
    ├── energy_analysis_oxford_pets_seed1/
    └── energy_analysis_dtd_seed1/
```

Each analysis directory contains:
- `base_test_metrics.csv`: Per-sample metrics for base classes
- `novel_test_metrics.csv`: Per-sample metrics for novel classes
- `energy_entropy_distributions.png`: Visualization
- `analysis_summary.txt`: Statistical summary

---

*End of Report*
