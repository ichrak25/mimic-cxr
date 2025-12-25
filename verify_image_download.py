#!/usr/bin/env python3
"""
Verify Image Download - Check Alignment with Text Model
=======================================================
Ensures downloaded images match EXACTLY with text model samples
"""

import pandas as pd
from pathlib import Path
from collections import defaultdict
import json

# ====================================================================
# CONFIGURATION
# ====================================================================

BASE_DIR = Path("D:/SUPCOM/newTutore/mimic-cxr-multilabel")
SAMPLE_CSV = BASE_DIR / "stratified_sample_15000.csv"
IMAGES_DIR = BASE_DIR / "images"
TEXT_PROCESSED_DIR = BASE_DIR / "processed"

LABELS = [
    'Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema',
    'Enlarged Cardiomediastinum', 'Fracture', 'Lung Lesion',
    'Lung Opacity', 'No Finding', 'Pleural Effusion',
    'Pleural Other', 'Pneumonia', 'Pneumothorax', 'Support Devices'
]


# ====================================================================
# VERIFICATION FUNCTIONS
# ====================================================================

def verify_study_id_match():
    """Verify image study_ids match text model study_ids"""
    print("=" * 70)
    print("🔍 VERIFICATION 1: Study ID Alignment")
    print("=" * 70)

    # Load text model samples
    text_train = pd.read_csv(TEXT_PROCESSED_DIR / "train_full.csv")
    text_val = pd.read_csv(TEXT_PROCESSED_DIR / "val_full.csv")
    text_test = pd.read_csv(TEXT_PROCESSED_DIR / "test_full.csv")

    text_samples = {
        'train': set(text_train['study_id'].values),
        'val': set(text_val['study_id'].values),
        'test': set(text_test['study_id'].values)
    }

    print("\n📊 Text Model Samples:")
    for split, study_ids in text_samples.items():
        print(f"   {split.upper():5}: {len(study_ids):,} unique study_ids")

    # Load stratified sample (source of truth)
    df = pd.read_csv(SAMPLE_CSV)

    print("\n📊 Stratified Sample (Source):")
    for split in ['train', 'val', 'test']:
        count = (df['split'] == split).sum()
        print(f"   {split.upper():5}: {count:,} studies")

    # Check for mismatches
    print("\n🔍 Checking alignment...")
    all_match = True

    for split in ['train', 'val', 'test']:
        source_ids = set(df[df['split'] == split]['study_id'].values)
        text_ids = text_samples[split]

        missing_in_text = source_ids - text_ids
        extra_in_text = text_ids - source_ids

        if missing_in_text or extra_in_text:
            all_match = False
            print(f"\n   ⚠️  {split.upper()} split mismatch:")
            if missing_in_text:
                print(f"      Missing in text: {len(missing_in_text)} studies")
            if extra_in_text:
                print(f"      Extra in text: {len(extra_in_text)} studies")
        else:
            print(f"   ✅ {split.upper()}: Perfect match!")

    if all_match:
        print("\n✅ All splits perfectly aligned!")

    return df


def verify_image_files(df):
    """Verify image files exist for all studies"""
    print("\n" + "=" * 70)
    print("🔍 VERIFICATION 2: Image File Existence")
    print("=" * 70)

    stats = {
        'train': {'total': 0, 'found': 0, 'missing': [], 'images_per_study': []},
        'val': {'total': 0, 'found': 0, 'missing': [], 'images_per_study': []},
        'test': {'total': 0, 'found': 0, 'missing': [], 'images_per_study': []}
    }

    for _, row in df.iterrows():
        split = row['split']
        subject_id = str(row['subject_id'])
        study_id = str(row['study_id'])

        stats[split]['total'] += 1

        # Build path
        pxx = f"p{subject_id[:2]}"
        study_path = IMAGES_DIR / split / pxx / f"p{subject_id}" / f"s{study_id}"

        # Check if directory exists and has images
        if study_path.exists():
            jpg_files = list(study_path.glob("*.jpg"))
            if jpg_files:
                stats[split]['found'] += 1
                stats[split]['images_per_study'].append(len(jpg_files))
            else:
                stats[split]['missing'].append(study_id)
        else:
            stats[split]['missing'].append(study_id)

    # Print results
    print("\n📊 Image Download Statistics:")
    print("-" * 70)

    total_found = 0
    total_missing = 0

    for split in ['train', 'val', 'test']:
        s = stats[split]
        found = s['found']
        total = s['total']
        missing = len(s['missing'])
        percentage = (found / total * 100) if total > 0 else 0

        total_found += found
        total_missing += missing

        print(f"\n{split.upper()}:")
        print(f"   Total studies:        {total:,}")
        print(f"   ✅ Images found:      {found:,} ({percentage:.1f}%)")
        print(f"   ❌ Missing:           {missing:,}")

        if s['images_per_study']:
            avg_images = sum(s['images_per_study']) / len(s['images_per_study'])
            min_images = min(s['images_per_study'])
            max_images = max(s['images_per_study'])
            print(f"   📸 Images per study:  {avg_images:.1f} avg (min: {min_images}, max: {max_images})")

        # Show first few missing if any
        if s['missing'] and len(s['missing']) <= 10:
            print(f"   Missing study_ids: {s['missing']}")
        elif s['missing']:
            print(f"   First 10 missing: {s['missing'][:10]}")

    print("\n" + "-" * 70)
    print(f"TOTAL ACROSS ALL SPLITS:")
    print(f"   ✅ Found:     {total_found:,} / {total_found + total_missing:,}")
    print(f"   ❌ Missing:   {total_missing:,}")
    print(f"   📊 Success:   {total_found / (total_found + total_missing) * 100:.1f}%")

    return stats


def verify_label_consistency(df):
    """Verify labels are consistent across text and image datasets"""
    print("\n" + "=" * 70)
    print("🔍 VERIFICATION 3: Label Consistency")
    print("=" * 70)

    # Check if labels match between stratified sample and text CSVs
    print("\n📊 Checking label consistency...")

    for split in ['train', 'val', 'test']:
        text_csv = pd.read_csv(TEXT_PROCESSED_DIR / f"{split}_full.csv")
        source_split = df[df['split'] == split]

        # Get common study_ids
        common_ids = set(text_csv['study_id'].values) & set(source_split['study_id'].values)

        if not common_ids:
            print(f"   ⚠️  {split.upper()}: No common study_ids found!")
            continue

        # Check a few samples
        sample_ids = list(common_ids)[:5]

        mismatches = 0
        for study_id in sample_ids:
            text_row = text_csv[text_csv['study_id'] == study_id].iloc[0]
            source_row = source_split[source_split['study_id'] == study_id].iloc[0]

            for label in LABELS:
                if text_row[label] != source_row[label]:
                    mismatches += 1

        if mismatches == 0:
            print(f"   ✅ {split.upper()}: Labels consistent (checked {len(sample_ids)} samples)")
        else:
            print(f"   ⚠️  {split.upper()}: Found {mismatches} label mismatches!")


def create_image_dataset_csv(df, stats):
    """Create CSV files for image training (aligned with text model)"""
    print("\n" + "=" * 70)
    print("🔍 VERIFICATION 4: Creating Image Dataset CSVs")
    print("=" * 70)

    output_dir = BASE_DIR / "processed"

    for split in ['train', 'val', 'test']:
        print(f"\n📝 Creating {split}_images.csv...")

        split_df = df[df['split'] == split].copy()

        # Add image paths
        image_paths = []
        has_images = []

        for _, row in split_df.iterrows():
            subject_id = str(row['subject_id'])
            study_id = str(row['study_id'])

            pxx = f"p{subject_id[:2]}"
            study_path = IMAGES_DIR / split / pxx / f"p{subject_id}" / f"s{study_id}"

            if study_path.exists():
                jpg_files = list(study_path.glob("*.jpg"))
                if jpg_files:
                    # Store relative path to first image (or all images)
                    # FIXED: Changed .relative() to .relative_to()
                    rel_path = str(study_path.relative_to(BASE_DIR))
                    image_paths.append(rel_path)
                    has_images.append(True)
                else:
                    image_paths.append("")
                    has_images.append(False)
            else:
                image_paths.append("")
                has_images.append(False)

        split_df['image_path'] = image_paths
        split_df['has_images'] = has_images

        # Filter to only samples with images
        split_df_with_images = split_df[split_df['has_images']].copy()

        # Save
        output_csv = output_dir / f"{split}_images.csv"
        split_df_with_images.to_csv(output_csv, index=False)

        print(f"   ✅ Saved: {output_csv}")
        print(f"   📊 Samples with images: {len(split_df_with_images):,} / {len(split_df):,}")

    print("\n✅ Image dataset CSVs created!")


def generate_summary_report(df, stats):
    """Generate comprehensive summary report"""
    print("\n" + "=" * 70)
    print("📋 FINAL SUMMARY REPORT")
    print("=" * 70)

    total_samples = len(df)
    total_with_images = sum(s['found'] for s in stats.values())

    report = {
        'total_samples': total_samples,
        'total_with_images': total_with_images,
        'success_rate': total_with_images / total_samples * 100,
        'splits': {}
    }

    for split in ['train', 'val', 'test']:
        s = stats[split]
        report['splits'][split] = {
            'total': s['total'],
            'found': s['found'],
            'missing': len(s['missing']),
            'success_rate': s['found'] / s['total'] * 100 if s['total'] > 0 else 0,
            'avg_images_per_study': sum(s['images_per_study']) / len(s['images_per_study']) if s[
                'images_per_study'] else 0
        }

    # Save report
    report_path = BASE_DIR / "image_download_report.json"
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)

    print("\n✅ Image-Text Alignment Status:")
    print(f"   Total samples:        {total_samples:,}")
    print(f"   ✅ With images:       {total_with_images:,}")
    print(f"   ❌ Missing images:    {total_samples - total_with_images:,}")
    print(f"   📊 Success rate:      {report['success_rate']:.1f}%")

    print("\n📊 Split Details:")
    for split, data in report['splits'].items():
        print(f"   {split.upper():5}: {data['found']:5,} / {data['total']:5,} ({data['success_rate']:.1f}%)")

    print(f"\n💾 Full report saved to: {report_path}")

    if report['success_rate'] >= 95:
        print("\n✅ EXCELLENT! Ready to train image model!")
    elif report['success_rate'] >= 90:
        print("\n⚠️  GOOD! Some images missing but acceptable for training")
    else:
        print("\n❌ WARNING! Too many missing images - consider re-downloading")


# ====================================================================
# MAIN EXECUTION
# ====================================================================

def main():
    print("=" * 70)
    print("🔍 Image Download Verification")
    print("=" * 70)
    print("\nThis will verify that downloaded images match your text model samples")
    print()

    # Run verifications
    df = verify_study_id_match()
    stats = verify_image_files(df)
    verify_label_consistency(df)
    create_image_dataset_csv(df, stats)
    generate_summary_report(df, stats)

    print("\n" + "=" * 70)
    print("✅ Verification Complete!")
    print("=" * 70)
    print("\n🚀 Next steps:")
    print("   1. If success rate > 95%: Start training image model!")
    print("   2. If missing images: Re-run download_images_for_text_samples.sh")
    print("   3. Check processed/*_images.csv for image training data")
    print("=" * 70)


if __name__ == "__main__":
    main()