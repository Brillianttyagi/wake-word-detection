#!/usr/bin/env python3
"""
Quick fix for false positive issues.
Adjusts threshold and provides immediate solutions.
"""

import json
from pathlib import Path

def fix_threshold():
    """Immediately increase detection threshold to reduce false positives."""
    models_dir = Path(__file__).parent.parent / "models"
    config_file = models_dir / "inference_config.json"
    
    print("=== QUICK FALSE POSITIVE FIX ===")
    
    if config_file.exists():
        with open(config_file, 'r') as f:
            config = json.load(f)
        
        old_threshold = config['model_info']['threshold']
        
        # Set very conservative threshold for immediate fix
        new_threshold = 0.95  # Very high threshold
        config['model_info']['threshold'] = new_threshold
        
        with open(config_file, 'w') as f:
            json.dump(config, f, indent=2)
        
        print(f"✅ Threshold updated: {old_threshold} → {new_threshold}")
        print(f"This should immediately reduce false positives to near zero")
        
    else:
        print("No config file found. Creating one with high threshold...")
        config = {
            'model_info': {
                'input_shape': [13, 32],
                'output_classes': ['other', 'aipoc'],
                'sample_rate': 16000,
                'audio_duration': 2.0,
                'threshold': 0.95  # Very conservative
            },
            'preprocessing': {
                'n_mfcc': 13,
                'n_fft': 512,
                'hop_length': 256,
                'normalize_length': True
            }
        }
        
        models_dir.mkdir(exist_ok=True)
        with open(config_file, 'w') as f:
            json.dump(config, f, indent=2)
        
        print("✅ Created config with threshold = 0.95")

def check_dataset_balance():
    """Check current dataset balance."""
    data_dir = Path(__file__).parent.parent / "data"
    
    aipoc_files = list((data_dir / "aipoc").glob("*.wav"))
    other_files = list((data_dir / "other").glob("*.wav"))
    
    print(f"\n=== DATASET STATUS ===")
    print(f"'aipoc' samples: {len(aipoc_files)}")
    print(f"'other' samples: {len(other_files)}")
    
    if len(aipoc_files) == 0 or len(other_files) == 0:
        print("❌ Missing training data!")
        return False
    
    ratio = len(other_files) / len(aipoc_files)
    print(f"Imbalance ratio: {ratio:.1f}:1 (other:aipoc)")
    
    if ratio > 2.0:
        print("❌ DATASET HEAVILY IMBALANCED - This is causing your false positives!")
        print(f"\n🔧 SOLUTIONS:")
        print(f"1. IMMEDIATE: Use threshold 0.95+ (already set)")
        print(f"2. RECOMMENDED: Collect {len(other_files) - len(aipoc_files)} more 'aipoc' samples")
        print(f"3. ALTERNATIVE: Remove {len(other_files) - len(aipoc_files)} 'other' samples")
        return False
    else:
        print("✅ Dataset balance is reasonable")
        return True

def main():
    print("60% false positives = severely imbalanced dataset")
    print("Applying immediate fixes...\n")
    
    # Step 1: Fix threshold immediately
    fix_threshold()
    
    # Step 2: Show dataset issue
    is_balanced = check_dataset_balance()
    
    print(f"\n=== IMMEDIATE ACTION REQUIRED ===")
    print("1. ✅ DONE: Set threshold to 0.95 (should stop most false positives)")
    print("2. 🏃 TEST NOW: Run detection again to verify improvement")
    print("3. 📊 RETRAIN: Balance dataset and retrain for proper solution")
    
    print(f"\n=== COMMANDS TO RUN ===")
    print("# Test the fix immediately:")
    print("python scripts/detect_keyword.py")
    print("")
    print("# Balance dataset and retrain:")
    print("python scripts/fix_dataset.py")
    print("python scripts/train_model.py")

if __name__ == "__main__":
    main()