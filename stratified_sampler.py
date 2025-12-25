#!/usr/bin/env python3
"""
MIMIC-CXR Stratified Sampler for Multi-label Classification
============================================================
Creates a balanced 15,000 sample dataset that:
- Ensures rare classes get adequate representation
- Maintains multi-label co-occurrence patterns
- Balances between common and rare conditions
- Splits into train/val/test (80/10/10)
"""

import pandas as pd
import numpy as np
from collections import defaultdict
from pathlib import Path
import warnings

warnings.filterwarnings('ignore')

# ====================================================================
# CONFIGURATION
# ====================================================================

CONFIG = {
    "total_samples": 15000,
    "split_ratios": {
        "train": 0.80,  # 12,000
        "val": 0.10,  # 1,500
        "test": 0.10  # 1,500
    },
    "sampling_rates": {
        "rare": 0.15,  # <3,000 total samples
        "medium": 0.10,  # 3,000-10,000 samples
        "common": 0.06  # >10,000 samples
    },
    "minimum_samples_per_class": {
        "Fracture": 200,
        "Lung Lesion": 250,
        "Pneumothorax": 400,
        "Enlarged Cardiomediastinum": 350,
        "Consolidation": 400,
        "Pneumonia": 450
    },
    "no_finding_ratio": 0.15,  # 15% negative cases
    "prioritize_multilabel": True,
    "uncertainty_as_negative": True  # Treat -1.0 as 0.0
}

# File paths
BASE_DIR = Path("D:/SUPCOM/newTutore/mimic-cxr-multilabel/metadata")
CHEXPERT_FILE = BASE_DIR / "mimic-cxr-2.0.0-chexpert.csv"
SPLIT_FILE = BASE_DIR / "mimic-cxr-2.0.0-split.csv"
METADATA_FILE = BASE_DIR / "mimic-cxr-2.0.0-metadata.csv"

OUTPUT_DIR = Path("D:/SUPCOM/newTutore/mimic-cxr-multilabel")
OUTPUT_CSV = OUTPUT_DIR / "stratified_sample_15000.csv"

# Disease labels (14 classes)
LABELS = [
    'Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema',
    'Enlarged Cardiomediastinum', 'Fracture', 'Lung Lesion',
    'Lung Opacity', 'No Finding', 'Pleural Effusion',
    'Pleural Other', 'Pneumonia', 'Pneumothorax', 'Support Devices'
]


# ====================================================================
# HELPER FUNCTIONS
# ====================================================================

def load_data():
    """Load and merge MIMIC-CXR metadata files"""
    print("📂 Loading metadata files...")

    # Load CheXpert labels
    chexpert = pd.read_csv(CHEXPERT_FILE)
    print(f"   ✓ CheXpert labels: {len(chexpert):,} studies")

    # Load split information
    split = pd.read_csv(SPLIT_FILE)
    print(f"   ✓ Split info: {len(split):,} studies")

    # Load metadata
    metadata = pd.read_csv(METADATA_FILE)
    print(f"   ✓ Metadata: {len(metadata):,} studies")

    # Merge all
    df = chexpert.merge(split, on=['subject_id', 'study_id'], how='left')
    df = df.merge(metadata[['subject_id', 'study_id', 'StudyDate', 'ViewPosition']],
                  on=['subject_id', 'study_id'], how='left')

    print(f"   ✓ Merged dataset: {len(df):,} studies")
    return df


def preprocess_labels(df):
    """Handle uncertainties and clean labels"""
    print("\n🔧 Preprocessing labels...")

    df_processed = df.copy()

    # Handle uncertainty (-1.0) and NaN
    for label in LABELS:
        if label in df_processed.columns:
            if CONFIG["uncertainty_as_negative"]:
                # Treat -1.0 as 0.0 (negative)
                df_processed[label] = df_processed[label].replace(-1.0, 0.0)

            # Fill NaN with 0.0 (not mentioned = negative)
            df_processed[label] = df_processed[label].fillna(0.0)

            # Ensure binary (0 or 1)
            df_processed[label] = (df_processed[label] > 0).astype(int)

    # Calculate number of labels per study
    df_processed['num_labels'] = df_processed[LABELS].sum(axis=1)

    print(f"   ✓ Labels preprocessed")
    print(f"   ✓ Studies with 0 labels: {(df_processed['num_labels'] == 0).sum():,}")
    print(f"   ✓ Studies with 1 label: {(df_processed['num_labels'] == 1).sum():,}")
    print(f"   ✓ Studies with 2+ labels: {(df_processed['num_labels'] >= 2).sum():,}")

    return df_processed


def analyze_class_distribution(df):
    """Analyze and categorize classes by frequency"""
    print("\n📊 Analyzing class distribution...")

    class_stats = {}
    for label in LABELS:
        count = df[label].sum()
        class_stats[label] = {
            'count': count,
            'percentage': count / len(df) * 100
        }

    # Categorize classes
    rare_classes = []
    medium_classes = []
    common_classes = []

    for label, stats in class_stats.items():
        if stats['count'] < 3000:
            rare_classes.append(label)
            category = "RARE"
        elif stats['count'] < 10000:
            medium_classes.append(label)
            category = "MEDIUM"
        else:
            common_classes.append(label)
            category = "COMMON"

        print(f"   {category:8} | {label:30} | {stats['count']:6,} ({stats['percentage']:5.2f}%)")

    return class_stats, rare_classes, medium_classes, common_classes


def calculate_target_samples(class_stats, rare_classes, medium_classes, common_classes):
    """Calculate how many samples to draw for each class"""
    print("\n🎯 Calculating target samples per class...")

    target_samples = {}

    for label in LABELS:
        count = class_stats[label]['count']

        # Determine sampling rate
        if label in rare_classes:
            rate = CONFIG["sampling_rates"]["rare"]
        elif label in medium_classes:
            rate = CONFIG["sampling_rates"]["medium"]
        else:
            rate = CONFIG["sampling_rates"]["common"]

        # Calculate target
        target = int(count * rate)

        # Apply minimum if specified
        if label in CONFIG["minimum_samples_per_class"]:
            target = max(target, CONFIG["minimum_samples_per_class"][label])

        target_samples[label] = target
        print(f"   {label:30} | Rate: {rate:5.2%} | Target: {target:5,} samples")

    return target_samples


def stratified_sample(df, target_samples):
    """Perform stratified sampling with multi-label awareness"""
    print("\n🎲 Performing stratified sampling...")

    sampled_indices = set()
    label_counts = defaultdict(int)

    # Priority 1: Ensure minimum samples for rare classes
    print("   Step 1: Sampling rare classes...")
    for label in ['Fracture', 'Lung Lesion', 'Pneumothorax', 'Enlarged Cardiomediastinum']:
        target = target_samples[label]
        positive_studies = df[df[label] == 1].index.tolist()

        # Sample without replacement
        available = [idx for idx in positive_studies if idx not in sampled_indices]
        n_to_sample = min(target, len(available))

        if n_to_sample > 0:
            sampled = np.random.choice(available, size=n_to_sample, replace=False)
            sampled_indices.update(sampled)

            # Update counts for all labels in sampled studies
            for idx in sampled:
                for lbl in LABELS:
                    if df.loc[idx, lbl] == 1:
                        label_counts[lbl] += 1

        print(f"      {label:30} | Sampled: {n_to_sample:4,} | Total now: {len(sampled_indices):5,}")

    # Priority 2: Sample multi-label studies (more informative)
    if CONFIG["prioritize_multilabel"]:
        print("   Step 2: Prioritizing multi-label studies...")
        multilabel_studies = df[df['num_labels'] >= 2].index.tolist()
        available_multilabel = [idx for idx in multilabel_studies if idx not in sampled_indices]

        # Sample up to 30% of remaining quota from multi-label studies
        remaining_quota = CONFIG["total_samples"] - len(sampled_indices)
        n_multilabel = min(int(remaining_quota * 0.3), len(available_multilabel))

        if n_multilabel > 0:
            sampled = np.random.choice(available_multilabel, size=n_multilabel, replace=False)
            sampled_indices.update(sampled)

            for idx in sampled:
                for lbl in LABELS:
                    if df.loc[idx, lbl] == 1:
                        label_counts[lbl] += 1

        print(f"      Multi-label studies sampled: {n_multilabel:,} | Total now: {len(sampled_indices):,}")

    # Priority 3: Ensure "No Finding" representation
    print("   Step 3: Ensuring negative cases...")
    target_no_finding = int(CONFIG["total_samples"] * CONFIG["no_finding_ratio"])
    current_no_finding = label_counts['No Finding']

    if current_no_finding < target_no_finding:
        no_finding_studies = df[df['No Finding'] == 1].index.tolist()
        available = [idx for idx in no_finding_studies if idx not in sampled_indices]
        n_needed = min(target_no_finding - current_no_finding, len(available))

        if n_needed > 0:
            sampled = np.random.choice(available, size=n_needed, replace=False)
            sampled_indices.update(sampled)

            for idx in sampled:
                for lbl in LABELS:
                    if df.loc[idx, lbl] == 1:
                        label_counts[lbl] += 1

        print(f"      No Finding cases added: {n_needed:,} | Total now: {len(sampled_indices):,}")

    # Priority 4: Fill remaining quota with balanced sampling
    # Priority 4: Fill remaining quota with balanced sampling
    print("   Step 4: Filling remaining quota...")
    remaining = CONFIG["total_samples"] - len(sampled_indices)

    if remaining > 0:
        # Sample from all studies not yet selected
        available_all = [idx for idx in df.index if idx not in sampled_indices]

        # If nothing left, stop here safely
        if len(available_all) == 0:
            print("⚠️ No available studies left for sampling. Ending early.")
            sampled_df = df.loc[list(sampled_indices)].copy()
            return sampled_df

        # Weight by deficit (labels that need more samples)
        weights = []
        for idx in available_all:
            weight = 0
            for lbl in LABELS:
                if df.loc[idx, lbl] == 1:
                    deficit = max(0, target_samples[lbl] - label_counts[lbl])
                    weight += deficit
            weights.append(weight + 1)  # +1 to avoid zero weight

        weights = np.array(weights)

        # Safety: avoid invalid weights
        if weights.sum() <= 0 or np.any(weights < 0):
            print("⚠️ Invalid weight vector (sum <= 0 or negative values). Using uniform sampling.")
            weights = np.ones_like(weights) / len(weights)
        else:
            weights = weights / weights.sum()

        n_to_sample = min(remaining, len(available_all))
        sampled = np.random.choice(available_all, size=n_to_sample, replace=False, p=weights)
        sampled_indices.update(sampled)

        # Update label counts
        for idx in sampled:
            for lbl in LABELS:
                if df.loc[idx, lbl] == 1:
                    label_counts[lbl] += 1

        print(f"      Additional samples: {n_to_sample:,} | Total now: {len(sampled_indices):,}")

    # Create sampled dataframe
    sampled_df = df.loc[list(sampled_indices)].copy()

    print(f"\n   ✅ Total samples: {len(sampled_df):,}")
    print(f"\n   📊 Final class distribution:")
    for label in LABELS:
        count = sampled_df[label].sum()
        original = df[label].sum()
        percentage = count / len(sampled_df) * 100
        print(f"      {label:30} | {count:5,} / {original:6,} ({percentage:5.2f}%)")

    return sampled_df


def split_train_val_test(df):
    """Split dataset into train/val/test"""
    print("\n✂️  Splitting into train/val/test...")

    # Shuffle
    df_shuffled = df.sample(frac=1, random_state=42).reset_index(drop=True)

    # Calculate split indices
    n_total = len(df_shuffled)
    n_train = int(n_total * CONFIG["split_ratios"]["train"])
    n_val = int(n_total * CONFIG["split_ratios"]["val"])

    # Split
    train_df = df_shuffled.iloc[:n_train].copy()
    val_df = df_shuffled.iloc[n_train:n_train + n_val].copy()
    test_df = df_shuffled.iloc[n_train + n_val:].copy()

    # Add split column
    train_df['split'] = 'train'
    val_df['split'] = 'val'
    test_df['split'] = 'test'

    # Combine
    final_df = pd.concat([train_df, val_df, test_df], ignore_index=True)

    print(f"   ✓ Train: {len(train_df):,} samples ({len(train_df) / n_total * 100:.1f}%)")
    print(f"   ✓ Val:   {len(val_df):,} samples ({len(val_df) / n_total * 100:.1f}%)")
    print(f"   ✓ Test:  {len(test_df):,} samples ({len(test_df) / n_total * 100:.1f}%)")

    return final_df


def save_results(df):
    """Save sampled dataset to CSV"""
    print(f"\n💾 Saving results to {OUTPUT_CSV}...")

    # Select relevant columns
    output_columns = ['subject_id', 'study_id', 'split'] + LABELS
    df_output = df[output_columns].copy()

    # Sort by split then subject_id
    df_output = df_output.sort_values(['split', 'subject_id', 'study_id'])

    # Save
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df_output.to_csv(OUTPUT_CSV, index=False)

    print(f"   ✅ Saved {len(df_output):,} samples")
    print(f"   📄 File: {OUTPUT_CSV}")

    return df_output


# ====================================================================
# MAIN EXECUTION
# ====================================================================

def main():
    print("=" * 70)
    print("🏥 MIMIC-CXR Stratified Sampler for Multi-label Classification")
    print("=" * 70)
    print(f"\n📋 Configuration:")
    print(f"   Total samples: {CONFIG['total_samples']:,}")
    print(
        f"   Train/Val/Test: {CONFIG['split_ratios']['train']:.0%} / {CONFIG['split_ratios']['val']:.0%} / {CONFIG['split_ratios']['test']:.0%}")
    print(f"   Prioritize multi-label: {CONFIG['prioritize_multilabel']}")
    print(f"   No Finding ratio: {CONFIG['no_finding_ratio']:.0%}")

    # Set random seed for reproducibility
    np.random.seed(42)

    # Load data
    df = load_data()

    # Preprocess labels
    df = preprocess_labels(df)

    # Analyze distribution
    class_stats, rare_classes, medium_classes, common_classes = analyze_class_distribution(df)

    # Calculate targets
    target_samples = calculate_target_samples(class_stats, rare_classes, medium_classes, common_classes)

    # Perform sampling
    sampled_df = stratified_sample(df, target_samples)

    # Split into train/val/test
    final_df = split_train_val_test(sampled_df)

    # Save results
    output_df = save_results(final_df)

    print("\n" + "=" * 70)
    print("🎉 SAMPLING COMPLETE!")
    print("=" * 70)
    print(f"\n📊 Summary:")
    print(f"   Total studies sampled: {len(output_df):,}")
    print(f"   Train: {(output_df['split'] == 'train').sum():,}")
    print(f"   Val:   {(output_df['split'] == 'val').sum():,}")
    print(f"   Test:  {(output_df['split'] == 'test').sum():,}")
    print(f"\n🚀 Next step: Run download_reports_only.sh to download reports")
    print("=" * 70)


if __name__ == "__main__":
    main()