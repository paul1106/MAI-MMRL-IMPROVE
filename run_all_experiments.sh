#!/bin/bash

# Automated Base-to-Novel Training and Testing Script
# Runs all available datasets with Entropy-based Router

# Configuration
CUDA_DEVICE=4
TRAINER=MMRL

# Datasets to run (excluding already completed ones)
DATASETS=(
    "caltech101"
    "oxford_flowers"
    "food101"
    "dtd"
    "fgvc_aircraft"
)

# Colors for output
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m' # No Color

echo "========================================================================"
echo "Automated Entropy-based Router Experiment Runner"
echo "========================================================================"
echo "CUDA Device: $CUDA_DEVICE"
echo "Trainer: $TRAINER"
echo "Datasets: ${DATASETS[@]}"
echo "========================================================================"

# Function to run training
run_training() {
    local dataset=$1
    echo -e "\n${GREEN}[$(date '+%Y-%m-%d %H:%M:%S')]${NC} Starting training for: ${YELLOW}${dataset}${NC}"
    echo "------------------------------------------------------------------------"
    
    CUDA_VISIBLE_DEVICES=$CUDA_DEVICE bash scripts/mmrl/base2new_train.sh $dataset
    
    if [ $? -eq 0 ]; then
        echo -e "${GREEN}✅ Training completed for ${dataset}${NC}"
    else
        echo -e "${RED}❌ Training failed for ${dataset}${NC}"
        return 1
    fi
}

# Function to run testing
run_testing() {
    local dataset=$1
    echo -e "\n${GREEN}[$(date '+%Y-%m-%d %H:%M:%S')]${NC} Starting testing for: ${YELLOW}${dataset}${NC}"
    echo "------------------------------------------------------------------------"
    
    CUDA_VISIBLE_DEVICES=$CUDA_DEVICE bash scripts/mmrl/base2new_test.sh $dataset
    
    if [ $? -eq 0 ]; then
        echo -e "${GREEN}✅ Testing completed for ${dataset}${NC}"
    else
        echo -e "${RED}❌ Testing failed for ${dataset}${NC}"
        return 1
    fi
}

# Function to extract and display results
display_results() {
    local dataset=$1
    echo -e "\n${YELLOW}📊 Results Summary for ${dataset}:${NC}"
    echo "------------------------------------------------------------------------"
    
    # Find all seed results
    for seed in 1 2 3; do
        train_log="output/base2new/train_base/${dataset}/shots_16/MMRL/vit_b16/seed${seed}/log.txt"
        test_log="output/base2new/test_new/${dataset}/shots_16/MMRL/vit_b16/seed${seed}/log.txt"
        
        if [ -f "$train_log" ]; then
            base_acc=$(grep "accuracy:" $train_log | tail -1 | awk '{print $3}')
            echo "  Seed $seed - Base accuracy: $base_acc"
        fi
        
        if [ -f "$test_log" ]; then
            novel_acc=$(grep "accuracy:" $test_log | tail -1 | awk '{print $3}')
            echo "  Seed $seed - Novel accuracy: $novel_acc"
        fi
    done
    echo "------------------------------------------------------------------------"
}

# Main execution loop
START_TIME=$(date +%s)

for dataset in "${DATASETS[@]}"; do
    echo -e "\n\n"
    echo "========================================================================"
    echo "Processing Dataset: ${dataset^^}"
    echo "========================================================================"
    
    # Run training
    run_training $dataset
    if [ $? -ne 0 ]; then
        echo -e "${RED}Skipping testing for ${dataset} due to training failure${NC}"
        continue
    fi
    
    # Wait a bit between train and test
    sleep 5
    
    # Run testing
    run_testing $dataset
    
    # Display results
    display_results $dataset
    
    echo -e "\n${GREEN}✅ Completed processing for ${dataset}${NC}"
done

END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))
HOURS=$((ELAPSED / 3600))
MINUTES=$(((ELAPSED % 3600) / 60))
SECONDS=$((ELAPSED % 60))

echo -e "\n\n"
echo "========================================================================"
echo "🎉 ALL EXPERIMENTS COMPLETED!"
echo "========================================================================"
echo "Total time: ${HOURS}h ${MINUTES}m ${SECONDS}s"
echo "========================================================================"

# Generate summary report
echo -e "\n${YELLOW}Generating final summary...${NC}"
python3 << 'PYTHON_SCRIPT'
import glob
import re

print("\n" + "="*80)
print("FINAL RESULTS SUMMARY - Entropy-based Router")
print("="*80)
print(f"{'Dataset':<20} {'Base (Avg)':<15} {'Novel (Avg)':<15} {'Harmonic Mean':<15}")
print("-"*80)

datasets = ["caltech101", "oxford_flowers", "food101", "dtd", "fgvc_aircraft", "oxford_pets", "eurosat"]

for dataset in datasets:
    base_accs = []
    novel_accs = []
    
    for seed in [1, 2, 3]:
        # Base accuracy
        train_log = f"output/base2new/train_base/{dataset}/shots_16/MMRL/vit_b16/seed{seed}/log.txt"
        try:
            with open(train_log, 'r') as f:
                content = f.read()
                match = re.search(r'\* accuracy: ([\d.]+)%', content)
                if match:
                    base_accs.append(float(match.group(1)))
        except:
            pass
        
        # Novel accuracy
        test_log = f"output/base2new/test_new/{dataset}/shots_16/MMRL/vit_b16/seed{seed}/log.txt"
        try:
            with open(test_log, 'r') as f:
                content = f.read()
                match = re.search(r'\* accuracy: ([\d.]+)%', content)
                if match:
                    novel_accs.append(float(match.group(1)))
        except:
            pass
    
    if base_accs and novel_accs:
        avg_base = sum(base_accs) / len(base_accs)
        avg_novel = sum(novel_accs) / len(novel_accs)
        harmonic = 2 * (avg_base * avg_novel) / (avg_base + avg_novel)
        print(f"{dataset:<20} {avg_base:<15.2f} {avg_novel:<15.2f} {harmonic:<15.2f}")

print("="*80)
PYTHON_SCRIPT

echo -e "\n${GREEN}✅ All done! Check the results above.${NC}"
