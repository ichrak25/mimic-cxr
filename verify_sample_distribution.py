#!/usr/bin/env python3
"""
MIMIC-CXR Sample Distribution Verifier
======================================
Validates the sampled dataset and generates detailed statistics
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from collections import Counter
import warnings

warnings.filterwarnings('ignore')

# ====================================================================
# CONFIGURATION
# ====================================================================

BASE_DIR = Path("D:/SUPCOM/newTutore/mimic-cxr-multilabel")
SAMPLE_CSV = BASE_DIR / "stratified_sample_15000.csv"
REPORTS_DIR = BASE_DIR / "reports"

LABELS = [
    'Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema',
    'Enlarged Cardiomediastinum', 'Fracture', 'Lung Lesion',
    'Lung Opacity', 'No Finding', 'Pleural Effusion',
    'Pleural Other', 'Pneumonia', 'Pneumothorax', 'Support Devices'
]


# ====================================================================
# ANALYSIS FUNCTIONS
# ====================================================================

def load_sample():
    """Load sampled dataset"""
    print("📂 Loading sampled dataset...")
    df = pd.read_csv(SAMPLE_CSV)
    print(f"   ✓ Loaded {len(df):,} samples")
    return df


def verify_file_downloads():
    """Check if report files actually exist"""
    print("\n📁 Verifying downloaded files...")

    df = pd.read_csv(SAMPLE_CSV)
    missing = []

    for split in ['train', 'val', 'test']:
        split_df = df[df['split'] == split]
        split_dir = REPORTS_DIR / split

        if not split_dir.exists():
            print(f"   ⚠️  Directory not found: {split_dir}")
            continue

        count = 0
        for _, row in split_df.iterrows():
            report_file = split_dir / f"s{row['study_id']}.txt"
            if report_file.exists():
                count += 1
            else:
                missing.append((split, row['study_id']))

        print(f"   {split.upper():5} | Found: {count:5,} / {len(split_df):5,} ({count / len(split_df) * 100:5.1f}%)")

    if missing:
        print(f"\n   ⚠️  Missing {len(missing)} files")
        if len(missing) <= 10:
            for split, study_id in missing:
                print(f"      - {split}: study {study_id}")
    else:
        print(f"   ✅ All files downloaded successfully!")

    return len(missing)


def analyze_split_distribution(df):
    """Analyze distribution across splits"""
    print("\n📊 Split Distribution:")
    print("   " + "=" * 60)

    for split in ['train', 'val', 'test']:
        count = (df['split'] == split).sum()
        pct = count / len(df) * 100
        print(f"   {split.upper():5} | {count:6,} samples ({pct:5.2f}%)")

    print("   " + "=" * 60)


def analyze_class_distribution(df):
    """Analyze per-class distribution"""
    print("\n📊 Class Distribution:")
    print("   " + "=" * 70)
    print(f"   {'Class':<35} {'Total':>8} {'Train':>8} {'Val':>8} {'Test':>8}")
    print("   " + "-" * 70)

    for label in LABELS:
        total = df[label].sum()
        train = df[df['split'] == 'train'][label].sum()
        val = df[df['split'] == 'val'][label].sum()
        test = df[df['split'] == 'test'][label].sum()

        print(f"   {label:<35} {total:8,} {train:8,} {val:8,} {test:8,}")

    print("   " + "=" * 70)


def analyze_multilabel_stats(df):
    """Analyze multi-label statistics"""
    print("\n📊 Multi-Label Statistics:")
    print("   " + "=" * 60)

    # Calculate number of labels per sample
    df['num_labels'] = df[LABELS].sum(axis=1)

    print(f"   {'Labels per Sample':<30} {'Count':>10} {'Percentage':>10}")
    print("   " + "-" * 60)

    for i in range(df['num_labels'].max() + 1):
        count = (df['num_labels'] == i).sum()
        pct = count / len(df) * 100
        print(f"   {f'{i} labels':<30} {count:10,} {pct:9.2f}%")

    print("   " + "-" * 60)
    print(f"   {'Average labels per sample':<30} {df['num_labels'].mean():10.2f}")
    print(f"   {'Median labels per sample':<30} {df['num_labels'].median():10.0f}")
    print("   " + "=" * 60)


def analyze_cooccurrence(df):
    """Analyze label co-occurrence patterns"""
    print("\n📊 Top 10 Label Co-occurrence Patterns:")
    print("   " + "=" * 60)

    # Create label combination strings
    label_combos = []
    for _, row in df.iterrows():
        active_labels = [label for label in LABELS if row[label] == 1]
        if active_labels:
            combo = " + ".join(sorted(active_labels))
            label_combos.append(combo)
        else:
            label_combos.append("No Labels")

    # Count combinations
    combo_counts = Counter(label_combos)

    print(f"   {'Rank':<6} {'Count':>8} {'Label Combination'}")
    print("   " + "-" * 60)

    for rank, (combo, count) in enumerate(combo_counts.most_common(10), 1):
        pct = count / len(df) * 100
        combo_short = combo[:50] + "..." if len(combo) > 50 else combo
        print(f"   {rank:<6} {count:8,} ({pct:5.2f}%)  {combo_short}")

    print("   " + "=" * 60)


def check_class_balance(df):
    """Check if rare classes have adequate samples"""
    print("\n⚖️  Class Balance Check:")
    print("   " + "=" * 60)

    rare_threshold = 300
    adequate = True

    for label in LABELS:
        count = df[label].sum()
        status = "✅" if count >= rare_threshold else "⚠️ "

        if count < rare_threshold:
            adequate = False
            print(f"   {status} {label:<35} {count:6,} samples (< {rare_threshold})")
        else:
            print(f"   {status} {label:<35} {count:6,} samples")

    print("   " + "=" * 60)

    if adequate:
        print("   ✅ All classes have adequate representation!")
    else:
        print(f"   ⚠️  Some rare classes have < {rare_threshold} samples")

    return adequate


def analyze_negative_cases(df):
    """Analyze negative (healthy) cases"""
    print("\n🏥 Negative Case Analysis:")
    print("   " + "=" * 60)

    no_finding_count = df['No Finding'].sum()
    no_finding_pct = no_finding_count / len(df) * 100

    # Pure negative (only No Finding, no other conditions)
    pure_negative = df[(df['No Finding'] == 1) & (df[LABELS].sum(axis=1) == 1)]
    pure_negative_count = len(pure_negative)
    pure_negative_pct = pure_negative_count / len(df) * 100

    print(f"   {'Metric':<40} {'Count':>10} {'Percentage':>10}")
    print("   " + "-" * 60)
    label_text = 'Studies with "No Finding"'
    print(f"   {label_text:<40} {no_finding_count:10,} {no_finding_pct:9.2f}%")
    print(f"   {'Pure negative cases':<40} {pure_negative_count:10,} {pure_negative_pct:9.2f}%")
    print("   " + "=" * 60)


def create_visualizations(df):
    """Create distribution visualizations"""
    print("\n📈 Creating visualizations...")

    try:
        # Set style
        sns.set_style("whitegrid")

        # Create figure with subplots
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('MIMIC-CXR Stratified Sample Analysis', fontsize=16, fontweight='bold')

        # 1. Class distribution
        class_counts = df[LABELS].sum().sort_values(ascending=False)
        axes[0, 0].barh(range(len(class_counts)), class_counts.values, color='steelblue')
        axes[0, 0].set_yticks(range(len(class_counts)))
        axes[0, 0].set_yticklabels(class_counts.index, fontsize=9)
        axes[0, 0].set_xlabel('Number of Samples', fontsize=10)
        axes[0, 0].set_title('Class Distribution (All Samples)', fontsize=12, fontweight='bold')
        axes[0, 0].invert_yaxis()

        # Add value labels
        for i, v in enumerate(class_counts.values):
            axes[0, 0].text(v + 50, i, f'{v:,}', va='center', fontsize=8)

        # 2. Labels per sample distribution
        df['num_labels'] = df[LABELS].sum(axis=1)
        label_dist = df['num_labels'].value_counts().sort_index()
        axes[0, 1].bar(label_dist.index, label_dist.values, color='coral')
        axes[0, 1].set_xlabel('Number of Labels per Sample', fontsize=10)
        axes[0, 1].set_ylabel('Frequency', fontsize=10)
        axes[0, 1].set_title('Multi-Label Distribution', fontsize=12, fontweight='bold')
        axes[0, 1].set_xticks(range(int(label_dist.index.max()) + 1))

        # Add value labels
        for i, v in zip(label_dist.index, label_dist.values):
            axes[0, 1].text(i, v + 20, f'{v:,}', ha='center', fontsize=8)

        # 3. Split distribution
        split_counts = df['split'].value_counts()
        colors = ['#2ecc71', '#3498db', '#e74c3c']
        axes[1, 0].pie(split_counts.values, labels=split_counts.index, autopct='%1.1f%%',
                       colors=colors, startangle=90, textprops={'fontsize': 10})
        axes[1, 0].set_title('Train/Val/Test Split', fontsize=12, fontweight='bold')

        # 4. Class distribution by split
        split_data = []
        for split in ['train', 'val', 'test']:
            split_df = df[df['split'] == split]
            split_data.append(split_df[LABELS].sum())

        split_comparison = pd.DataFrame(split_data, index=['Train', 'Val', 'Test']).T
        split_comparison.plot(kind='bar', ax=axes[1, 1], color=colors, width=0.8)
        axes[1, 1].set_xlabel('Class', fontsize=10)
        axes[1, 1].set_ylabel('Number of Samples', fontsize=10)
        axes[1, 1].set_title('Class Distribution by Split', fontsize=12, fontweight='bold')
        axes[1, 1].legend(title='Split', fontsize=9)
        axes[1, 1].tick_params(axis='x', rotation=45, labelsize=8)

        plt.tight_layout()

        # Save figure
        output_file = BASE_DIR / "sample_distribution_analysis.png"
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"   ✅ Saved visualization: {output_file}")

        plt.close()

    except Exception as e:
        print(f"   ⚠️  Could not create visualizations: {e}")


# ====================================================================
# MAIN EXECUTION
# ====================================================================

def main():
    print("=" * 70)
    print("🔍 MIMIC-CXR Sample Distribution Verifier")
    print("=" * 70)

    # Load data
    df = load_sample()

    # Verify downloads
    missing_count = verify_file_downloads()

    # Analyze distributions
    analyze_split_distribution(df)
    analyze_class_distribution(df)
    analyze_multilabel_stats(df)
    analyze_cooccurrence(df)
    analyze_negative_cases(df)
    adequate_balance = check_class_balance(df)

    # Create visualizations
    create_visualizations(df)

    # Final summary
    print("\n" + "=" * 70)
    print("📋 VERIFICATION SUMMARY")
    print("=" * 70)

    status_items = [
        ("Total samples", len(df), "✅"),
        ("Missing files", missing_count, "⚠️" if missing_count > 0 else "✅"),
        ("Class balance", "Adequate" if adequate_balance else "Needs attention",
         "✅" if adequate_balance else "⚠️"),
        ("Multi-label samples", (df[LABELS].sum(axis=1) >= 2).sum(), "✅"),
        ("Negative samples", (df['No Finding'] == 1).sum(), "✅")
    ]

    for label, value, status in status_items:
        print(f"   {status} {label:<25} {value}")

    print("=" * 70)

    if missing_count == 0 and adequate_balance:
        print("\n✅ Your dataset is ready for training!")
    else:
        print("\n⚠️  Please address the issues above before training")

    print("=" * 70)


if __name__ == "__main__":
    main()