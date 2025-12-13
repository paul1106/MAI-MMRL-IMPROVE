"""
Energy and Entropy Analysis for MMRL Base-to-Novel Generalization
Analyzes energy scores and entropy distributions for base vs novel classes
"""
import argparse
import os
import os.path as osp
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve

from dassl.utils import setup_logger, set_random_seed
from dassl.config import get_cfg_default
from dassl.engine import build_trainer
from trainers.config import get_dataset_specified_config
from yacs.config import CfgNode as CN

# Import datasets
import datasets.eurosat
import datasets.oxford_pets
import datasets.oxford_flowers
import datasets.fgvc_aircraft
import datasets.dtd
import datasets.stanford_cars
import datasets.food101
import datasets.sun397
import datasets.caltech101
import datasets.ucf101
import datasets.imagenet

# Import trainers
import trainers.mmrl
import trainers.mmrlpp


def extend_cfg(cfg):
    """Extend config with MMRL and MMRLpp settings"""
    cfg.TRAINER.MMRL = CN()
    cfg.TRAINER.MMRL.ALPHA = 0.7
    cfg.TRAINER.MMRL.REG_WEIGHT = 1.0
    cfg.TRAINER.MMRL.REP_LAYERS = []
    cfg.TRAINER.MMRL.REP_DIM = 512
    cfg.TRAINER.MMRL.N_REP_TOKENS = 5
    cfg.TRAINER.MMRL.PREC = "fp16"
    cfg.DATASET.SUBSAMPLE_CLASSES = "all"
    cfg.TASK = "B2N"

    cfg.TRAINER.MMRLpp = CN()
    cfg.TRAINER.MMRLpp.ALPHA = 0.7
    cfg.TRAINER.MMRLpp.BETA = 0.9
    cfg.TRAINER.MMRLpp.REG_WEIGHT = 1.0
    cfg.TRAINER.MMRLpp.REP_LAYERS = []
    cfg.TRAINER.MMRLpp.REP_DIM = 512
    cfg.TRAINER.MMRLpp.N_REP_TOKENS = 5
    cfg.TRAINER.MMRLpp.PROJ_LORA_DIM = 64
    cfg.TRAINER.MMRLpp.RES_LORA_DIM = 4
    cfg.TRAINER.MMRLpp.PREC = "fp16"
    cfg.DATASET.SUBSAMPLE_CLASSES = "all"
    cfg.TASK = "B2N"


def setup_cfg(args):
    """Setup configuration"""
    cfg = get_cfg_default()
    extend_cfg(cfg)

    # Load configs
    if args.dataset_config_file:
        cfg.merge_from_file(args.dataset_config_file)
    
    if args.config_file:
        cfg.merge_from_file(args.config_file)

    # Set trainer name
    cfg.TRAINER.NAME = args.trainer
    
    # Set paths
    cfg.DATASET.ROOT = args.root
    cfg.OUTPUT_DIR = args.output_dir
    
    # Set subsample classes
    cfg.DATASET.SUBSAMPLE_CLASSES = args.subsample_classes
    cfg.TASK = "B2N"
    
    # Override with dataset specific config
    cfg.merge_from_list(get_dataset_specified_config(
        dataset=cfg.DATASET.NAME, 
        trainer=args.trainer, 
        task="B2N"
    ))
    
    # Set other options
    cfg.SEED = args.seed
    cfg.DATASET.NUM_SHOTS = args.num_shots
    
    cfg.freeze()
    return cfg


def compute_energy(logits):
    """
    Compute energy score: E(x) = log(sum(exp(logits)))
    
    Args:
        logits: torch.Tensor of shape (batch_size, num_classes)
    
    Returns:
        energy: torch.Tensor of shape (batch_size,)
    """
    return torch.logsumexp(logits, dim=1)


def compute_entropy(logits):
    """
    Compute entropy: H(x) = -sum(p * log(p))
    
    Args:
        logits: torch.Tensor of shape (batch_size, num_classes)
    
    Returns:
        entropy: torch.Tensor of shape (batch_size,)
    """
    probs = F.softmax(logits, dim=1)
    log_probs = F.log_softmax(logits, dim=1)
    entropy = -torch.sum(probs * log_probs, dim=1)
    return entropy


@torch.no_grad()
def analyze_split(trainer, data_loader, split_name):
    """
    Analyze a data split (base or novel) and collect energy/entropy metrics
    
    Args:
        trainer: MMRL trainer object
        data_loader: DataLoader for the split
        split_name: "base" or "novel"
    
    Returns:
        results: pandas DataFrame with columns [sample_id, energy, entropy, prediction, label, correct]
    """
    trainer.set_model_mode("eval")
    
    results = []
    sample_id = 0
    
    print(f"\nAnalyzing {split_name} split...")
    for batch_idx, batch in enumerate(tqdm(data_loader)):
        input = batch["img"].to(trainer.device)
        label = batch["label"].to(trainer.device)
        
        # Forward pass - get logits
        logits, logits_rep, logits_fusion, _, _ = trainer.model(input)
        
        # Use appropriate logits based on split
        # For base: use fusion, for novel: use original
        if split_name == "base":
            output_logits = logits_fusion
        else:
            output_logits = logits
        
        # Compute energy and entropy
        energy = compute_energy(output_logits)
        entropy = compute_entropy(output_logits)
        
        # Get predictions
        predictions = output_logits.argmax(dim=1)
        correct = (predictions == label).cpu().numpy()
        
        # Store results for each sample in batch
        for i in range(len(label)):
            results.append({
                'sample_id': sample_id,
                'energy': energy[i].item(),
                'entropy': entropy[i].item(),
                'prediction': predictions[i].item(),
                'label': label[i].item(),
                'correct': correct[i]
            })
            sample_id += 1
    
    df = pd.DataFrame(results)
    
    # Print statistics
    print(f"\n{split_name.upper()} Split Statistics:")
    print(f"  Total samples: {len(df)}")
    print(f"  Accuracy: {df['correct'].mean():.4f}")
    print(f"  Energy - Mean: {df['energy'].mean():.4f}, Std: {df['energy'].std():.4f}")
    print(f"  Entropy - Mean: {df['entropy'].mean():.4f}, Std: {df['entropy'].std():.4f}")
    
    return df


def plot_distributions(base_df, novel_df, output_dir):
    """
    Plot energy and entropy distributions for base vs novel classes
    
    Args:
        base_df: DataFrame with base class results
        novel_df: DataFrame with novel class results
        output_dir: Directory to save plots
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Energy distribution
    axes[0].hist(base_df['energy'], bins=50, alpha=0.6, label='Base', color='blue', density=True)
    axes[0].hist(novel_df['energy'], bins=50, alpha=0.6, label='Novel', color='red', density=True)
    axes[0].set_xlabel('Energy Score', fontsize=12)
    axes[0].set_ylabel('Density', fontsize=12)
    axes[0].set_title('Energy Score Distribution: Base vs Novel', fontsize=14)
    axes[0].legend(fontsize=11)
    axes[0].grid(alpha=0.3)
    
    # Entropy distribution
    axes[1].hist(base_df['entropy'], bins=50, alpha=0.6, label='Base', color='blue', density=True)
    axes[1].hist(novel_df['entropy'], bins=50, alpha=0.6, label='Novel', color='red', density=True)
    axes[1].set_xlabel('Entropy', fontsize=12)
    axes[1].set_ylabel('Density', fontsize=12)
    axes[1].set_title('Entropy Distribution: Base vs Novel', fontsize=14)
    axes[1].legend(fontsize=11)
    axes[1].grid(alpha=0.3)
    
    plt.tight_layout()
    plot_path = osp.join(output_dir, 'energy_entropy_distributions.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"\nSaved distribution plot to: {plot_path}")
    plt.close()


def compute_auroc(base_df, novel_df, output_dir):
    """
    Compute AUROC for energy and entropy as OOD detectors
    Novel classes are treated as OOD (positive class)
    
    Args:
        base_df: DataFrame with base class results
        novel_df: DataFrame with novel class results
        output_dir: Directory to save results
    
    Returns:
        results_dict: Dictionary with AUROC scores
    """
    # Prepare labels: 0 for base (in-distribution), 1 for novel (OOD)
    labels = np.concatenate([
        np.zeros(len(base_df)),  # Base = 0
        np.ones(len(novel_df))   # Novel = 1
    ])
    
    # Energy scores (higher energy for base -> use negative for OOD detection)
    energy_scores = np.concatenate([
        -base_df['energy'].values,  # Negate so higher = more likely OOD
        -novel_df['energy'].values
    ])
    
    # Entropy scores (higher entropy might indicate OOD)
    entropy_scores = np.concatenate([
        base_df['entropy'].values,
        novel_df['entropy'].values
    ])
    
    # Compute AUROC
    energy_auroc = roc_auc_score(labels, energy_scores)
    entropy_auroc = roc_auc_score(labels, entropy_scores)
    
    results_dict = {
        'energy_auroc': energy_auroc,
        'entropy_auroc': entropy_auroc
    }
    
    # Print results
    print("\n" + "="*60)
    print("OOD Detection Performance (Novel as OOD)")
    print("="*60)
    print(f"Energy AUROC:  {energy_auroc:.4f}")
    print(f"Entropy AUROC: {entropy_auroc:.4f}")
    print("="*60)
    
    # Save to file
    summary_path = osp.join(output_dir, 'analysis_summary.txt')
    with open(summary_path, 'w') as f:
        f.write("="*60 + "\n")
        f.write("Energy and Entropy Analysis Summary\n")
        f.write("="*60 + "\n\n")
        
        f.write("Base Split Statistics:\n")
        f.write(f"  Samples: {len(base_df)}\n")
        f.write(f"  Accuracy: {base_df['correct'].mean():.4f}\n")
        f.write(f"  Energy - Mean: {base_df['energy'].mean():.4f}, Std: {base_df['energy'].std():.4f}\n")
        f.write(f"  Entropy - Mean: {base_df['entropy'].mean():.4f}, Std: {base_df['entropy'].std():.4f}\n\n")
        
        f.write("Novel Split Statistics:\n")
        f.write(f"  Samples: {len(novel_df)}\n")
        f.write(f"  Accuracy: {novel_df['correct'].mean():.4f}\n")
        f.write(f"  Energy - Mean: {novel_df['energy'].mean():.4f}, Std: {novel_df['energy'].std():.4f}\n")
        f.write(f"  Entropy - Mean: {novel_df['entropy'].mean():.4f}, Std: {novel_df['entropy'].std():.4f}\n\n")
        
        f.write("="*60 + "\n")
        f.write("OOD Detection Performance (Novel as OOD)\n")
        f.write("="*60 + "\n")
        f.write(f"Energy AUROC:  {energy_auroc:.4f}\n")
        f.write(f"Entropy AUROC: {entropy_auroc:.4f}\n")
        f.write("="*60 + "\n")
    
    print(f"\nSaved summary to: {summary_path}")
    
    return results_dict


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, required=True, help="Path to dataset root")
    parser.add_argument("--model-dir", type=str, required=True, help="Path to trained model directory")
    parser.add_argument("--output-dir", type=str, required=True, help="Path to output directory")
    parser.add_argument("--dataset", type=str, required=True, help="Dataset name (e.g., eurosat)")
    parser.add_argument("--config-file", type=str, default=None, help="Path to trainer config file")
    parser.add_argument("--dataset-config-file", type=str, default=None, help="Path to dataset config file")
    parser.add_argument("--seed", type=int, default=1, help="Random seed")
    parser.add_argument("--num-shots", type=int, default=16, help="Number of shots")
    parser.add_argument("--trainer", type=str, default="MMRL", help="Trainer name")
    
    args = parser.parse_args()
    
    # Set default config files if not provided
    if args.dataset_config_file is None:
        args.dataset_config_file = f"configs/datasets/{args.dataset}.yaml"
    if args.config_file is None:
        args.config_file = f"configs/trainers/{args.trainer}/vit_b16.yaml"
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    print("="*60)
    print("Energy and Entropy Analysis for MMRL")
    print("="*60)
    print(f"Dataset: {args.dataset}")
    print(f"Model: {args.model_dir}")
    print(f"Output: {args.output_dir}")
    print("="*60)
    
    # Set random seed
    set_random_seed(args.seed)
    
    # Analyze BASE split
    print("\n" + "="*60)
    print("ANALYZING BASE CLASSES")
    print("="*60)
    args.subsample_classes = "base"
    cfg_base = setup_cfg(args)
    trainer_base = build_trainer(cfg_base)
    trainer_base.load_model(args.model_dir)
    base_df = analyze_split(trainer_base, trainer_base.test_loader, "base")
    base_csv_path = osp.join(args.output_dir, 'base_test_metrics.csv')
    base_df.to_csv(base_csv_path, index=False)
    print(f"Saved base metrics to: {base_csv_path}")
    
    # Analyze NOVEL split
    print("\n" + "="*60)
    print("ANALYZING NOVEL CLASSES")
    print("="*60)
    args.subsample_classes = "new"
    cfg_novel = setup_cfg(args)
    trainer_novel = build_trainer(cfg_novel)
    trainer_novel.load_model(args.model_dir)
    novel_df = analyze_split(trainer_novel, trainer_novel.test_loader, "novel")
    novel_csv_path = osp.join(args.output_dir, 'novel_test_metrics.csv')
    novel_df.to_csv(novel_csv_path, index=False)
    print(f"Saved novel metrics to: {novel_csv_path}")
    
    # Plot distributions
    plot_distributions(base_df, novel_df, args.output_dir)
    
    # Compute AUROC
    auroc_results = compute_auroc(base_df, novel_df, args.output_dir)
    
    print("\n" + "="*60)
    print("ANALYSIS COMPLETE!")
    print("="*60)
    print(f"All results saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
