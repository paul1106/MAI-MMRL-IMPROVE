#!/bin/bash

# Generate entropy distribution plots for all completed datasets

echo "========================================================================"
echo "Generating Entropy Distribution Plots"
echo "========================================================================"

# List of datasets to process
DATASETS=(
    "oxford_pets"
    "eurosat"
    "caltech101"
    "oxford_flowers"
    "food101"
    "dtd"
    "fgvc_aircraft"
)

# Create output directory for plots
mkdir -p entropy_plots

for dataset in "${DATASETS[@]}"; do
    echo -e "\n[$(date '+%H:%M:%S')] Generating plot for: $dataset"
    
    # Check if training data exists
    if [ -d "output/base2new/train_base/${dataset}/shots_16/MMRL/vit_b16/seed1" ]; then
        python visualize_entropy_simple.py $dataset
        
        # Move generated files to entropy_plots directory
        if [ -f "entropy_distribution_${dataset}.png" ]; then
            mv entropy_distribution_${dataset}.png entropy_plots/
            mv entropy_distribution_${dataset}.pdf entropy_plots/
            echo "  ✅ Plot saved: entropy_plots/entropy_distribution_${dataset}.png"
        else
            echo "  ⚠️  No plot generated for $dataset"
        fi
    else
        echo "  ❌ No training data found for $dataset"
    fi
done

echo -e "\n========================================================================"
echo "All plots generated!"
echo "Check the entropy_plots/ directory"
echo "========================================================================"

# List generated files
echo -e "\nGenerated files:"
ls -lh entropy_plots/
