#!/usr/bin/env python3
"""
Dataset balancing and threshold adjustment script.
"""

import shutil
from pathlib import Path
import json

def analyze_dataset():
    """Analyze current dataset balance."""
    data_dir = Path(__file__).parent.parent / "data"
    
    aipoc_files = list((data_dir / "aipoc").glob("*.wav"))
    other_files = list((data_dir / "other").glob("*.wav"))
    
    print("=== DATASET ANALYSIS ===")
    print(f"'aipoc' samples: {len(aipoc_files)}")
    print(f"'other' samples: {len(other_files)}")
    
    if len(aipoc_files) == 0 or len(other_files) == 0:
        print("❌ Missing training data!")
        return False
    
    ratio = len(other_files) / len(aipoc_files)
    print(f"Imbalance ratio: {ratio:.1f}:1 (other:aipoc)")
    
    if ratio > 2.0:
        print("⚠️  Dataset heavily imbalanced - this causes false positives!")
        print(f"Recommendation: Collect {len(other_files) - len(aipoc_files)} more 'aipoc' samples")
        print(f"Or remove {len(other_files) - len(aipoc_files)} 'other' samples")
        return False
    elif ratio > 1.5:
        print("⚠️  Dataset somewhat imbalanced")
        return False
    else:
        print("✅ Dataset reasonably balanced")
        return True

def balance_dataset():
    """Balance dataset by removing excess samples."""
    data_dir = Path(__file__).parent.parent / "data"
    
    aipoc_files = list((data_dir / "aipoc").glob("*.wav"))
    other_files = list((data_dir / "other").glob("*.wav"))
    
    if len(aipoc_files) == 0 or len(other_files) == 0:
        print("Cannot balance - missing data!")
        return
    
    # Keep equal numbers
    min_samples = min(len(aipoc_files), len(other_files))
    
    print(f"\n=== BALANCING DATASET ===")
    print(f"Keeping {min_samples} samples of each class")
    
    # Create backup
    backup_dir = data_dir / "backup"
    backup_dir.mkdir(exist_ok=True)
    
    # Remove excess 'other' samples
    if len(other_files) > min_samples:
        excess = other_files[min_samples:]
        print(f"Moving {len(excess)} excess 'other' samples to backup...")
        
        (backup_dir / "other").mkdir(exist_ok=True)
        for file in excess:
            shutil.move(file, backup_dir / "other" / file.name)
    
    # Remove excess 'aipoc' samples  
    if len(aipoc_files) > min_samples:
        excess = aipoc_files[min_samples:]
        print(f"Moving {len(excess)} excess 'aipoc' samples to backup...")
        
        (backup_dir / "aipoc").mkdir(exist_ok=True)
        for file in excess:
            shutil.move(file, backup_dir / "aipoc" / file.name)
    
    print(f"✅ Dataset balanced with {min_samples} samples each")

def adjust_threshold():
    """Adjust detection threshold for better performance."""
    models_dir = Path(__file__).parent.parent / "models"
    config_file = models_dir / "inference_config.json"
    
    if config_file.exists():
        with open(config_file, 'r') as f:
            config = json.load(f)
        
        old_threshold = config['model_info'].get('threshold', 0.5)
        new_threshold = 0.85  # More conservative threshold
        
        config['model_info']['threshold'] = new_threshold
        
        with open(config_file, 'w') as f:
            json.dump(config, f, indent=2)
        
        print(f"\n=== THRESHOLD ADJUSTMENT ===")
        print(f"Updated threshold: {old_threshold} → {new_threshold}")
        print("Higher threshold = fewer false positives")
    else:
        print("No inference config found - will use default threshold")

def main():
    print("=== DATASET FIXING TOOL ===")
    
    # Analyze current state
    is_balanced = analyze_dataset()
    
    if not is_balanced:
        choice = input("\nBalance dataset by removing excess samples? (y/n): ").lower()
        if choice == 'y':
            balance_dataset()
            print("\n✅ Dataset rebalanced!")
            print("Now retrain your model: python scripts/train_model.py")
        else:
            print("Consider collecting more 'aipoc' samples instead")
    
    # Adjust threshold regardless
    adjust_threshold()
    
    print(f"\n=== RECOMMENDATIONS ===")
    print("1. Retrain model with balanced data")
    print("2. Use higher threshold (0.8-0.9) to reduce false positives") 
    print("3. Collect more varied background samples")
    print("4. Record 'aipoc' in different environments/volumes")

if __name__ == "__main__":
    main()