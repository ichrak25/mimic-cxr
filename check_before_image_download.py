#!/usr/bin/env python3
"""
Pre-Download Check
==================
Verify everything is ready before downloading images
"""

import pandas as pd
from pathlib import Path

BASE_DIR = Path("D:/SUPCOM/newTutore/mimic-cxr-multilabel")
SAMPLE_CSV = BASE_DIR / "stratified_sample_15000.csv"
TEXT_DIR = BASE_DIR / "processed"


def check_prerequisites():
    """Check if all prerequisites are met"""
    print("=" * 70)
    print("✅ Pre-Download Checklist")
    print("=" * 70)

    checks_passed = 0
    total_checks = 5

    # Check 1: Stratified sample exists
    print("\n1️⃣  Checking stratified sample CSV...")
    if SAMPLE_CSV.exists():
        df = pd.read_csv(SAMPLE_CSV)
        print(f"   ✅ Found: {len(df):,} samples")
        print(
            f"   📊 Splits: Train={len(df[df['split'] == 'train']):,}, Val={len(df[df['split'] == 'val']):,}, Test={len(df[df['split'] == 'test']):,}")
        checks_passed += 1
    else:
        print(f"   ❌ NOT FOUND: {SAMPLE_CSV}")
        print(f"   💡 Run: python stratified_sampler.py")

    # Check 2: Text model CSVs exist
    print("\n2️⃣  Checking text model processed CSVs...")
    text_files = ['train_full.csv', 'val_full.csv', 'test_full.csv']
    all_exist = all((TEXT_DIR / f).exists() for f in text_files)

    if all_exist:
        print(f"   ✅ All text CSVs found")
        for f in text_files:
            df = pd.read_csv(TEXT_DIR / f)
            print(f"      - {f}: {len(df):,} samples")
        checks_passed += 1
    else:
        print(f"   ❌ Missing text CSVs")
        print(f"   💡 Run: python organize_dataset.py")

    # Check 3: Disk space
    print("\n3️⃣  Checking disk space...")
    try:
        import shutil
        total, used, free = shutil.disk_usage("D:/")
        free_gb = free / (1024 ** 3)

        required_gb = 20  # Estimate

        if free_gb > required_gb:
            print(f"   ✅ Free space: {free_gb:.1f} GB (need ~{required_gb} GB)")
            checks_passed += 1
        else:
            print(f"   ⚠️  Low disk space: {free_gb:.1f} GB (need ~{required_gb} GB)")
    except:
        print(f"   ⚠️  Could not check disk space")

    # Check 4: Study ID consistency
    print("\n4️⃣  Checking study ID alignment...")
    if SAMPLE_CSV.exists() and all_exist:
        source_df = pd.read_csv(SAMPLE_CSV)
        train_df = pd.read_csv(TEXT_DIR / 'train_full.csv')

        source_ids = set(source_df[source_df['split'] == 'train']['study_id'].values)
        train_ids = set(train_df['study_id'].values)

        if source_ids == train_ids:
            print(f"   ✅ Study IDs perfectly aligned")
            print(f"      Train samples match: {len(source_ids):,} studies")
            checks_passed += 1
        else:
            print(f"   ⚠️  Study ID mismatch detected")
            print(f"      Source: {len(source_ids):,} | Text: {len(train_ids):,}")
    else:
        print(f"   ⏭️  Skipped (missing files)")

    # Check 5: Estimate download time
    print("\n5️⃣  Download estimates...")
    if SAMPLE_CSV.exists():
        df = pd.read_csv(SAMPLE_CSV)
        n_samples = len(df)

        # Estimates
        avg_images_per_study = 2  # Usually 1-3 images per study
        avg_image_size_mb = 1.2  # Average MIMIC-CXR JPG size
        total_size_gb = (n_samples * avg_images_per_study * avg_image_size_mb) / 1024

        # Assume 5 MB/s download speed (adjust based on your network)
        download_speed_mbs = 5
        estimated_hours = (total_size_gb * 1024) / (download_speed_mbs * 3600)

        print(f"   📊 Estimated download:")
        print(f"      Total images: ~{n_samples * avg_images_per_study:,}")
        print(f"      Total size: ~{total_size_gb:.1f} GB")
        print(f"      Time (5 MB/s): ~{estimated_hours:.1f} hours")
        print(f"      Time (10 MB/s): ~{estimated_hours / 2:.1f} hours")
        checks_passed += 1

    # Summary
    print("\n" + "=" * 70)
    print(f"📋 Checks Passed: {checks_passed}/{total_checks}")
    print("=" * 70)

    if checks_passed == total_checks:
        print("\n✅ All checks passed! You're ready to download images!")
        print("\n🚀 Next step:")
        print("   bash download_images_for_text_samples.sh")
    elif checks_passed >= 3:
        print("\n⚠️  Most checks passed. You can proceed but fix warnings if possible.")
    else:
        print("\n❌ Please fix the issues above before downloading images.")

    return checks_passed >= 3


if __name__ == "__main__":
    check_prerequisites()