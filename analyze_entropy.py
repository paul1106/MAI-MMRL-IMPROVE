#!/usr/bin/env python3
"""
Analyze entropy and gate values from training logs.
"""

import re
import sys
from pathlib import Path

def parse_log(log_file):
    """Parse training log and extract entropy/gate statistics."""
    
    epoch_data = {}
    
    with open(log_file, 'r') as f:
        for line in f:
            # Match lines with entropy and gate
            match = re.search(r'epoch \[(\d+)/\d+\].*entropy ([\d.]+) \(([\d.]+)\) gate ([\d.]+) \(([\d.]+)\)', line)
            if match:
                epoch = int(match.group(1))
                entropy_curr = float(match.group(2))
                entropy_avg = float(match.group(3))
                gate_curr = float(match.group(4))
                gate_avg = float(match.group(5))
                
                if epoch not in epoch_data:
                    epoch_data[epoch] = {
                        'entropy_values': [],
                        'gate_values': [],
                        'entropy_avg': [],
                        'gate_avg': []
                    }
                
                epoch_data[epoch]['entropy_values'].append(entropy_curr)
                epoch_data[epoch]['gate_values'].append(gate_curr)
                epoch_data[epoch]['entropy_avg'].append(entropy_avg)
                epoch_data[epoch]['gate_avg'].append(gate_avg)
    
    return epoch_data

def print_summary(epoch_data):
    """Print summary statistics."""
    
    print("=" * 80)
    print("ENTROPY & GATE ANALYSIS - Training on Base Classes")
    print("=" * 80)
    print(f"{'Epoch':<8} {'Entropy (avg)':<15} {'Gate (avg)':<15} {'Interpretation'}")
    print("-" * 80)
    
    for epoch in sorted(epoch_data.keys()):
        data = epoch_data[epoch]
        avg_entropy = sum(data['entropy_avg']) / len(data['entropy_avg'])
        avg_gate = sum(data['gate_avg']) / len(data['gate_avg'])
        
        # Interpretation
        if avg_entropy < 0.5:
            interp = "Very Confident (Base)"
        elif avg_entropy < 1.0:
            interp = "Confident (Base)"
        elif avg_entropy < 2.0:
            interp = "Moderate Confidence"
        elif avg_entropy < 3.0:
            interp = "Uncertain"
        else:
            interp = "Very Uncertain (Novel)"
        
        print(f"{epoch:<8} {avg_entropy:<15.4f} {avg_gate:<15.4f} {interp}")
    
    print("=" * 80)
    print("\nKey Observations:")
    print("- Low Entropy (~0-1) + High Gate (~1.0) → Model uses MMRL features (Base classes)")
    print("- High Entropy (~3-5) + Low Gate (~0.0) → Model uses original CLIP (Novel classes)")
    print("=" * 80)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python analyze_entropy.py <log_file>")
        print("Example: python analyze_entropy.py output/base2new/train_base/oxford_pets/shots_16/MMRL/vit_b16/seed1/log.txt")
        sys.exit(1)
    
    log_file = sys.argv[1]
    
    if not Path(log_file).exists():
        print(f"Error: Log file not found: {log_file}")
        sys.exit(1)
    
    epoch_data = parse_log(log_file)
    
    if not epoch_data:
        print("No entropy/gate data found in log file.")
        sys.exit(1)
    
    print_summary(epoch_data)
