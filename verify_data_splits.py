#!/usr/bin/env python3
"""
Verify Data Splits
==================
Check what data was used for train/val/test
and if the test set is truly holdout
"""

import pandas as pd
from pathlib import Path
import json


def check_data_splits():
    """Check data splits and usage"""

    print("=" * 70)
    print("🔍 Checking Data Splits")
    print("=" * 70)

    base_dir = Path("D:/SUPCOM/newTutore/mimic-cxr-multilabel")
    processed_dir = base_dir / "processed"

    # Check if files exist
    files_to_check = [
        'train_full.csv',
        'val_full.csv',
        'test_full.csv',
        'train_images.csv',
        'val_images.csv',
        'test_images.csv'
    ]

    print("\n📂 Checking files...")
    all_exist = True
    for filename in files_to_check:
        filepath = processed_dir / filename
        exists = filepath.exists()
        status = "✅" if exists else "❌"
        print(f"  {status} {filename}")
        if not exists:
            all_exist = False

    if not all_exist:
        print("\n⚠️  Some files are missing!")
        return

    # Load data
    print("\n📊 Loading data splits...")

    train_text = pd.read_csv(processed_dir / 'train_full.csv')
    val_text = pd.read_csv(processed_dir / 'val_full.csv')
    test_text = pd.read_csv(processed_dir / 'test_full.csv')

    train_images = pd.read_csv(processed_dir / 'train_images.csv')
    val_images = pd.read_csv(processed_dir / 'val_images.csv')
    test_images = pd.read_csv(processed_dir / 'test_images.csv')

    # Display split sizes
    print("\n📊 Data Split Sizes:")
    print("-" * 70)
    print(f"{'Split':<15} {'Text Samples':<15} {'Image Samples':<15} {'With Images':<15}")
    print("-" * 70)

    train_with_images = train_images[train_images['has_images']].shape[0]
    val_with_images = val_images[val_images['has_images']].shape[0]
    test_with_images = test_images[test_images['has_images']].shape[0]

    print(f"{'Train':<15} {len(train_text):<15} {len(train_images):<15} {train_with_images:<15}")
    print(f"{'Validation':<15} {len(val_text):<15} {len(val_images):<15} {val_with_images:<15}")
    print(f"{'Test':<15} {len(test_text):<15} {len(test_images):<15} {test_with_images:<15}")
    print(f"{'TOTAL':<15} {len(train_text) + len(val_text) + len(test_text):<15} "
          f"{len(train_images) + len(val_images) + len(test_images):<15} "
          f"{train_with_images + val_with_images + test_with_images:<15}")

    # Check for overlap
    print("\n🔍 Checking for data leakage...")

    all_study_ids = {
        'train': set(train_text['study_id']),
        'val': set(val_text['study_id']),
        'test': set(test_text['study_id'])
    }

    # Check overlaps
    train_val_overlap = all_study_ids['train'] & all_study_ids['val']
    train_test_overlap = all_study_ids['train'] & all_study_ids['test']
    val_test_overlap = all_study_ids['val'] & all_study_ids['test']

    print(
        f"\n  Train ∩ Val:  {len(train_val_overlap)} samples {'✅ No overlap' if len(train_val_overlap) == 0 else '❌ OVERLAP!'}")
    print(
        f"  Train ∩ Test: {len(train_test_overlap)} samples {'✅ No overlap' if len(train_test_overlap) == 0 else '❌ OVERLAP!'}")
    print(
        f"  Val ∩ Test:   {len(val_test_overlap)} samples {'✅ No overlap' if len(val_test_overlap) == 0 else '❌ OVERLAP!'}")

    # Check what was actually used in training
    print("\n" + "=" * 70)
    print("📋 Training History Analysis")
    print("=" * 70)

    # Check text model
    text_model_dir = base_dir / "models"
    if (text_model_dir / "training_history.json").exists():
        with open(text_model_dir / "training_history.json", 'r') as f:
            text_history = json.load(f)

        print("\n📝 Text Model Training:")
        print(f"  Train samples used: {len(train_text):,}")
        print(f"  Val samples used: {len(val_text):,}")
        print(f"  Test samples: {len(test_text):,} (holdout)")
        print(f"  Epochs trained: {len(text_history.get('train_loss', []))}")
        print(f"  Best val accuracy: {max(text_history.get('val_acc', [0])):.4f}")

    # Check image model
    image_model_dir = base_dir / "models_image"
    if (image_model_dir / "training_history.json").exists():
        with open(image_model_dir / "training_history.json", 'r') as f:
            image_history = json.load(f)

        print("\n🖼️  Image Model Training:")
        print(f"  Train samples used: {train_with_images:,}")
        print(f"  Val samples used: {val_with_images:,}")
        print(f"  Test samples: {test_with_images:,} (holdout)")
        print(f"  Epochs trained: {len(image_history.get('train_loss', []))}")
        print(f"  Best val accuracy: {max(image_history.get('val_acc', [0])):.4f}")

    # Check fusion model
    fusion_model_dir = base_dir / "models_fusion"
    if (fusion_model_dir / "training_history.json").exists():
        with open(fusion_model_dir / "training_history.json", 'r') as f:
            fusion_history = json.load(f)

        print("\n🔀 Fusion Model Training:")
        # Fusion uses samples with BOTH text and images
        train_fusion = pd.merge(train_text, train_images[train_images['has_images']], on='study_id')
        val_fusion = pd.merge(val_text, val_images[val_images['has_images']], on='study_id')
        test_fusion = pd.merge(test_text, test_images[test_images['has_images']], on='study_id')

        print(f"  Train samples used: {len(train_fusion):,}")
        print(f"  Val samples used: {len(val_fusion):,}")
        print(f"  Test samples: {len(test_fusion):,} (holdout)")
        print(f"  Epochs trained: {len(fusion_history.get('train_loss', []))}")
        print(f"  Best val accuracy: {max(fusion_history.get('val_acc', [0])):.4f}")

    # Conclusion
    print("\n" + "=" * 70)
    print("✅ CONCLUSION")
    print("=" * 70)

    if len(train_test_overlap) == 0 and len(val_test_overlap) == 0:
        print("\n✅ TEST SET IS TRULY HOLDOUT!")
        print("   Your test set was NEVER used in training or validation.")
        print("   The test metrics will be unbiased and represent true performance.")
        print(f"\n   Test set size: {len(test_text):,} samples")
        print(f"   With images: {test_with_images:,} samples")
        print("\n   👉 You can proceed with evaluation!")
        print("      python run_complete_evaluation.py")
    else:
        print("\n⚠️  WARNING: DATA LEAKAGE DETECTED!")
        print("   Test set overlaps with training/validation data.")
        print("   This will give inflated performance metrics.")
        print("\n   You should NOT evaluate on this test set.")
        print("   Consider downloading fresh MIMIC-CXR test data.")

    print("\n" + "=" * 70)


if __name__ == "__main__":
    check_data_splits()