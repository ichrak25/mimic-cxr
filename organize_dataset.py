#!/usr/bin/env python3
"""
MIMIC-CXR Dataset Organizer for Text-Only Model Training
=========================================================
Creates clean CSV files and preprocessed report files ready for BERT training
"""

import pandas as pd
import numpy as np
from pathlib import Path
import re
import json

# ====================================================================
# CONFIGURATION
# ====================================================================

BASE_DIR = Path("D:/SUPCOM/newTutore/mimic-cxr-multilabel")
SAMPLE_CSV = BASE_DIR / "stratified_sample_15000.csv"
REPORTS_DIR = BASE_DIR / "reports"
OUTPUT_DIR = BASE_DIR / "processed"

LABELS = [
    'Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema',
    'Enlarged Cardiomediastinum', 'Fracture', 'Lung Lesion',
    'Lung Opacity', 'No Finding', 'Pleural Effusion',
    'Pleural Other', 'Pneumonia', 'Pneumothorax', 'Support Devices'
]


# ====================================================================
# TEXT PREPROCESSING
# ====================================================================

def extract_findings_and_impression(text):
    """Extract FINDINGS and IMPRESSION sections from radiology report"""

    # Common section headers in MIMIC-CXR reports
    findings_pattern = r'FINDINGS?:(.*?)(?=IMPRESSION:|$)'
    impression_pattern = r'IMPRESSION:(.*?)(?=$)'

    findings = ""
    impression = ""

    # Extract FINDINGS
    findings_match = re.search(findings_pattern, text, re.IGNORECASE | re.DOTALL)
    if findings_match:
        findings = findings_match.group(1).strip()

    # Extract IMPRESSION
    impression_match = re.search(impression_pattern, text, re.IGNORECASE | re.DOTALL)
    if impression_match:
        impression = impression_match.group(1).strip()

    return findings, impression


def clean_text(text):
    """Clean and normalize radiology report text"""

    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text)

    # Remove special characters but keep medical terms
    text = re.sub(r'[^\w\s\-\.\,\;\:\(\)]', '', text)

    # Normalize newlines
    text = text.replace('\n', ' ')

    # Remove multiple spaces
    text = re.sub(r' +', ' ', text)

    return text.strip()


def preprocess_report(report_path):
    """Read and preprocess a single radiology report"""

    try:
        with open(report_path, 'r', encoding='utf-8') as f:
            text = f.read()

        # Extract sections
        findings, impression = extract_findings_and_impression(text)

        # Combine sections (impression is usually more important)
        if impression:
            combined_text = f"IMPRESSION: {impression}"
            if findings:
                combined_text += f" FINDINGS: {findings}"
        elif findings:
            combined_text = f"FINDINGS: {findings}"
        else:
            # Fall back to full text if sections not found
            combined_text = text

        # Clean text
        cleaned_text = clean_text(combined_text)

        # Truncate if too long (BERT max length consideration)
        max_length = 512  # tokens ~= words for English
        words = cleaned_text.split()
        if len(words) > max_length:
            cleaned_text = ' '.join(words[:max_length])

        return cleaned_text

    except Exception as e:
        print(f"   ⚠️  Error processing {report_path.name}: {e}")
        return None


# ====================================================================
# DATASET ORGANIZATION
# ====================================================================

def create_training_csvs():
    """Create clean CSV files for each split with preprocessed text"""

    print("📄 Creating training CSV files...")

    # Load sample
    df = pd.read_csv(SAMPLE_CSV)

    # Process each split
    for split in ['train', 'val', 'test']:
        print(f"\n   Processing {split.upper()} split...")

        split_df = df[df['split'] == split].copy()
        split_dir = REPORTS_DIR / split

        # Add columns for preprocessed text
        split_df['report_text'] = ""
        split_df['report_length'] = 0
        split_df['has_report'] = False

        success = 0
        failed = 0

        for idx, row in split_df.iterrows():
            report_path = split_dir / f"s{row['study_id']}.txt"

            if report_path.exists():
                preprocessed_text = preprocess_report(report_path)

                if preprocessed_text:
                    split_df.at[idx, 'report_text'] = preprocessed_text
                    split_df.at[idx, 'report_length'] = len(preprocessed_text.split())
                    split_df.at[idx, 'has_report'] = True
                    success += 1
                else:
                    failed += 1
            else:
                failed += 1

        # Remove samples without reports
        split_df_clean = split_df[split_df['has_report']].copy()

        # Save full CSV (with text)
        output_csv = OUTPUT_DIR / f"{split}_full.csv"
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        split_df_clean.to_csv(output_csv, index=False)

        # Save labels-only CSV (without text, for quick loading)
        label_columns = ['subject_id', 'study_id'] + LABELS
        labels_csv = OUTPUT_DIR / f"{split}_labels.csv"
        split_df_clean[label_columns].to_csv(labels_csv, index=False)

        print(f"      ✅ Processed: {success:,} reports")
        print(f"      ❌ Failed: {failed:,} reports")
        print(f"      💾 Saved: {output_csv}")
        print(f"      💾 Saved: {labels_csv}")
        print(f"      📊 Avg report length: {split_df_clean['report_length'].mean():.0f} words")


def create_dataset_info():
    """Create dataset information JSON file"""

    print("\n📋 Creating dataset info file...")

    df = pd.read_csv(SAMPLE_CSV)

    info = {
        "dataset_name": "MIMIC-CXR Stratified Sample",
        "total_samples": len(df),
        "num_classes": len(LABELS),
        "class_names": LABELS,
        "splits": {},
        "class_distribution": {},
        "multilabel_stats": {}
    }

    # Split statistics
    for split in ['train', 'val', 'test']:
        split_df = df[df['split'] == split]
        info['splits'][split] = {
            "num_samples": len(split_df),
            "percentage": len(split_df) / len(df) * 100
        }

    # Class distribution
    for label in LABELS:
        info['class_distribution'][label] = {
            "total": int(df[label].sum()),
            "percentage": float(df[label].sum() / len(df) * 100),
            "train": int(df[df['split'] == 'train'][label].sum()),
            "val": int(df[df['split'] == 'val'][label].sum()),
            "test": int(df[df['split'] == 'test'][label].sum())
        }

    # Multi-label statistics
    df['num_labels'] = df[LABELS].sum(axis=1)
    info['multilabel_stats'] = {
        "avg_labels_per_sample": float(df['num_labels'].mean()),
        "median_labels_per_sample": float(df['num_labels'].median()),
        "max_labels_per_sample": int(df['num_labels'].max()),
        "samples_with_multiple_labels": int((df['num_labels'] >= 2).sum())
    }

    # Save
    info_file = OUTPUT_DIR / "dataset_info.json"
    with open(info_file, 'w') as f:
        json.dump(info, f, indent=2)

    print(f"   ✅ Saved: {info_file}")


def create_label_mapping():
    """Create label index mapping for model training"""

    print("\n🏷️  Creating label mapping...")

    label_to_idx = {label: idx for idx, label in enumerate(LABELS)}
    idx_to_label = {idx: label for idx, label in enumerate(LABELS)}

    mapping = {
        "label_to_idx": label_to_idx,
        "idx_to_label": idx_to_label,
        "num_classes": len(LABELS)
    }

    mapping_file = OUTPUT_DIR / "label_mapping.json"
    with open(mapping_file, 'w') as f:
        json.dump(mapping, f, indent=2)

    print(f"   ✅ Saved: {mapping_file}")
    print(f"   📊 Number of classes: {len(LABELS)}")


def create_pytorch_dataset_loader():
    """Create a sample PyTorch dataset loader script"""

    print("\n🔥 Creating PyTorch dataset loader template...")

    loader_code = '''"""
MIMIC-CXR PyTorch Dataset Loader for Text-Only Model
====================================================
"""

import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
from transformers import BertTokenizer
import json

class MIMICCXRTextDataset(Dataset):
    """PyTorch Dataset for MIMIC-CXR text reports"""

    def __init__(self, csv_path, tokenizer_name='bert-base-uncased', max_length=512):
        """
        Args:
            csv_path: Path to CSV file (train_full.csv, val_full.csv, test_full.csv)
            tokenizer_name: Pretrained BERT tokenizer
            max_length: Maximum sequence length
        """
        self.df = pd.read_csv(csv_path)
        self.tokenizer = BertTokenizer.from_pretrained(tokenizer_name)
        self.max_length = max_length

        # Load label mapping
        with open('processed/label_mapping.json', 'r') as f:
            mapping = json.load(f)
        self.label_to_idx = mapping['label_to_idx']
        self.labels = list(self.label_to_idx.keys())

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        # Get text
        text = row['report_text']

        # Tokenize
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        # Get labels (multi-label)
        labels = torch.tensor([row[label] for label in self.labels], dtype=torch.float32)

        return {
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze(),
            'labels': labels,
            'study_id': row['study_id']
        }

# Example usage:
if __name__ == "__main__":
    # Create datasets
    train_dataset = MIMICCXRTextDataset('processed/train_full.csv')
    val_dataset = MIMICCXRTextDataset('processed/val_full.csv')
    test_dataset = MIMICCXRTextDataset('processed/test_full.csv')

    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

    # Test
    batch = next(iter(train_loader))
    print(f"Batch shape:")
    print(f"  Input IDs: {batch['input_ids'].shape}")
    print(f"  Attention mask: {batch['attention_mask'].shape}")
    print(f"  Labels: {batch['labels'].shape}")
'''

    loader_file = OUTPUT_DIR / "pytorch_dataset_loader.py"
    with open(loader_file, 'w') as f:
        f.write(loader_code)

    print(f"   ✅ Saved: {loader_file}")


# ====================================================================
# MAIN EXECUTION
# ====================================================================

def main():
    print("=" * 70)
    print("📦 MIMIC-CXR Dataset Organizer for Text-Only Training")
    print("=" * 70)

    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Create training CSVs with preprocessed text
    create_training_csvs()

    # Create dataset info
    create_dataset_info()

    # Create label mapping
    create_label_mapping()

    # Create PyTorch loader template
    create_pytorch_dataset_loader()

    print("\n" + "=" * 70)
    print("✅ DATASET ORGANIZATION COMPLETE!")
    print("=" * 70)
    print(f"\n📂 Processed files saved in: {OUTPUT_DIR}")
    print("\n📄 Files created:")
    print("   ✓ train_full.csv      - Training data with text")
    print("   ✓ val_full.csv        - Validation data with text")
    print("   ✓ test_full.csv       - Test data with text")
    print("   ✓ train_labels.csv    - Training labels only")
    print("   ✓ val_labels.csv      - Validation labels only")
    print("   ✓ test_labels.csv     - Test labels only")
    print("   ✓ dataset_info.json   - Dataset statistics")
    print("   ✓ label_mapping.json  - Label-to-index mapping")
    print("   ✓ pytorch_dataset_loader.py - PyTorch Dataset class")
    print("\n🚀 You're ready to start training your text-only model!")
    print("=" * 70)


if __name__ == "__main__":
    main()