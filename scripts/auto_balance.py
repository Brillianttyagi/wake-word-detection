#!/usr/bin/env python3
"""
Automatically balance the dataset by keeping equal samples.
"""

import shutil
from pathlib import Path

def auto_balance():
    """Balance dataset automatically."""
    data_dir = Path(__file__).parent.parent / "data"
    
    aipoc_files = list((data_dir / "aipoc").glob("*.wav"))
    other_files = list((data_dir / "other").glob("*.wav"))
    
    print("=== AUTO DATASET BALANCING ===")
    print(f"Current: {len(aipoc_files)} aipoc, {len(other_files)} other")
    
    # Keep equal numbers (use the smaller count)
    min_samples = min(len(aipoc_files), len(other_files))
    
    print(f"Balancing to {min_samples} samples each...")
    
    # Create backup directory
    backup_dir = data_dir / "backup_imbalanced"
    backup_dir.mkdir(exist_ok=True)
    
    # Remove excess 'other' samples
    if len(other_files) > min_samples:
        excess = other_files[min_samples:]
        print(f"Moving {len(excess)} excess 'other' samples to backup...")
        
        (backup_dir / "other").mkdir(exist_ok=True)
        for file in excess:
            shutil.move(file, backup_dir / "other" / file.name)
    
    # Remove excess 'aipoc' samples if any
    if len(aipoc_files) > min_samples:
        excess = aipoc_files[min_samples:]
        print(f"Moving {len(excess)} excess 'aipoc' samples to backup...")
        
        (backup_dir / "aipoc").mkdir(exist_ok=True)
        for file in excess:
            shutil.move(file, backup_dir / "aipoc" / file.name)
    
    # Verify balance
    final_aipoc = list((data_dir / "aipoc").glob("*.wav"))
    final_other = list((data_dir / "other").glob("*.wav"))
    
    print(f"✅ Dataset balanced: {len(final_aipoc)} aipoc, {len(final_other)} other")
    print(f"📁 Excess samples backed up to: {backup_dir}")
    
    return len(final_aipoc) == len(final_other)

if __name__ == "__main__":
    success = auto_balance()
    if success:
        print("\n🎯 NEXT STEPS:")
        print("1. ✅ DONE: Dataset balanced")  
        print("2. 🔄 RUN: python3 scripts/train_model.py  # Retrain with balanced data")
        print("3. 🧪 TEST: python3 scripts/detect_keyword.py  # Test improved model")
    else:
        print("❌ Failed to balance dataset")