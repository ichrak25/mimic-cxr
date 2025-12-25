#!/usr/bin/env python3
"""
Diagnostic Script - Find Training Issues
========================================
"""

import torch
import pandas as pd
import numpy as np
from pathlib import Path

import sys
# Ajouter le dossier processed au PYTHONPATH
sys.path.append(str(Path("mimic-cxr-multilabel/processed").resolve()))

from pytorch_dataset_loader import MIMICCXRTextDataset
# ====================================================================
# CONFIGURATION
# ====================================================================

DATA_DIR = Path("D:/SUPCOM/newTutore/mimic-cxr-multilabel/processed")
LABELS = [
    'Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema',
    'Enlarged Cardiomediastinum', 'Fracture', 'Lung Lesion',
    'Lung Opacity', 'No Finding', 'Pleural Effusion',
    'Pleural Other', 'Pneumonia', 'Pneumothorax', 'Support Devices'
]


# ====================================================================
# DIAGNOSTIC CHECKS
# ====================================================================

def check_csv_files():
    """Check if CSV files are correctly formatted"""
    print("=" * 70)
    print("🔍 DIAGNOSTIC 1: Checking CSV Files")
    print("=" * 70)

    for split in ['train', 'val', 'test']:
        csv_path = DATA_DIR / f"{split}_full.csv"

        print(f"\n📄 Checking {split}_full.csv...")

        if not csv_path.exists():
            print(f"   ❌ FILE NOT FOUND: {csv_path}")
            continue

        df = pd.read_csv(csv_path)
        print(f"   ✓ File exists: {len(df)} rows")
        print(f"   ✓ Columns: {list(df.columns)[:5]}...")

        # Check if label columns exist
        missing_labels = [label for label in LABELS if label not in df.columns]
        if missing_labels:
            print(f"   ❌ MISSING LABEL COLUMNS: {missing_labels}")
        else:
            print(f"   ✓ All {len(LABELS)} label columns present")

        # Check label values
        print(f"\n   📊 Label Statistics for {split}:")
        for label in LABELS[:5]:  # Check first 5 labels
            if label in df.columns:
                unique_vals = df[label].unique()
                counts = df[label].value_counts()
                print(f"      {label}: unique={unique_vals}, counts={dict(counts)}")

        # Check for report_text column
        if 'report_text' not in df.columns:
            print(f"   ❌ MISSING 'report_text' COLUMN!")
        else:
            # Check text samples
            print(f"\n   📝 Sample texts:")
            for i in range(min(2, len(df))):
                text = df.iloc[i]['report_text']
                print(f"      Sample {i + 1}: {text[:100]}...")

        # Check label distribution
        print(f"\n   📊 Label Distribution:")
        if all(label in df.columns for label in LABELS):
            label_sums = df[LABELS].sum()
            print(f"      Total positive labels: {label_sums.sum()}")
            print(f"      Avg labels per sample: {label_sums.sum() / len(df):.2f}")
            print(f"      Samples with 0 labels: {(df[LABELS].sum(axis=1) == 0).sum()}")


def check_dataloader():
    """Check if DataLoader works correctly"""
    print("\n" + "=" * 70)
    print("🔍 DIAGNOSTIC 2: Testing DataLoader")
    print("=" * 70)

    try:
        from pytorch_dataset_loader import MIMICCXRTextDataset
        from torch.utils.data import DataLoader

        print("\n📦 Loading dataset...")
        dataset = MIMICCXRTextDataset(
            f"{DATA_DIR}/train_full.csv",
            tokenizer_name='bert-base-uncased'
        )

        print(f"   ✓ Dataset loaded: {len(dataset)} samples")

        # Create dataloader
        loader = DataLoader(dataset, batch_size=4, shuffle=False)

        print("\n🔬 Checking first batch...")
        batch = next(iter(loader))

        print(f"   ✓ Batch keys: {batch.keys()}")
        print(f"   ✓ input_ids shape: {batch['input_ids'].shape}")
        print(f"   ✓ attention_mask shape: {batch['attention_mask'].shape}")
        print(f"   ✓ labels shape: {batch['labels'].shape}")

        # Check label values
        labels = batch['labels']
        print(f"\n   📊 Label Analysis:")
        print(f"      Label dtype: {labels.dtype}")
        print(f"      Label range: [{labels.min().item():.4f}, {labels.max().item():.4f}]")
        print(f"      Unique values: {torch.unique(labels).tolist()}")
        print(f"      Mean: {labels.mean().item():.4f}")

        # Print first sample's labels
        print(f"\n   📋 First sample labels:")
        first_labels = labels[0]
        for i, label in enumerate(LABELS):
            if first_labels[i] == 1:
                print(f"      ✓ {label}: {first_labels[i].item()}")

        # Check if labels are all zeros or all ones
        all_zeros = (labels.sum() == 0)
        all_ones = (labels == 1).all()

        if all_zeros:
            print(f"   ❌ WARNING: All labels are ZERO!")
        elif all_ones:
            print(f"   ❌ WARNING: All labels are ONE!")
        else:
            print(f"   ✓ Labels look normal")

        return True

    except Exception as e:
        print(f"   ❌ ERROR: {e}")
        import traceback
        traceback.print_exc()
        return False


def check_model_output():
    """Check if model produces valid outputs"""
    print("\n" + "=" * 70)
    print("🔍 DIAGNOSTIC 3: Testing Model Output")
    print("=" * 70)

    try:
        from bert_multilabel_model import BERTMultiLabelClassifier

        print("\n🔧 Initializing model...")
        model = BERTMultiLabelClassifier(num_labels=14)

        # Create dummy input
        batch_size = 4
        seq_length = 128
        input_ids = torch.randint(0, 30522, (batch_size, seq_length))
        attention_mask = torch.ones(batch_size, seq_length)

        print(f"   ✓ Model initialized")
        print(f"   ✓ Dummy input: {input_ids.shape}")

        # Forward pass
        print("\n⚡ Testing forward pass...")
        logits = model(input_ids, attention_mask)

        print(f"   ✓ Output logits shape: {logits.shape}")
        print(f"   ✓ Logits range: [{logits.min().item():.4f}, {logits.max().item():.4f}]")

        # Test prediction
        predictions, probabilities = model.predict(input_ids, attention_mask)

        print(f"   ✓ Predictions shape: {predictions.shape}")
        print(f"   ✓ Predictions unique: {torch.unique(predictions).tolist()}")
        print(f"   ✓ Probabilities range: [{probabilities.min().item():.4f}, {probabilities.max().item():.4f}]")

        # Check if predictions are reasonable
        pred_mean = predictions.mean().item()
        print(f"\n   📊 Prediction statistics:")
        print(f"      Mean prediction: {pred_mean:.4f}")
        print(f"      Total positives: {predictions.sum().item()}/{predictions.numel()}")

        if pred_mean < 0.01:
            print(f"   ⚠️  WARNING: Almost all predictions are 0!")
        elif pred_mean > 0.99:
            print(f"   ⚠️  WARNING: Almost all predictions are 1!")
        else:
            print(f"   ✓ Predictions look reasonable")

        return True

    except Exception as e:
        print(f"   ❌ ERROR: {e}")
        import traceback
        traceback.print_exc()
        return False


def check_accuracy_calculation():
    """Check if accuracy calculation is correct"""
    print("\n" + "=" * 70)
    print("🔍 DIAGNOSTIC 4: Testing Accuracy Calculation")
    print("=" * 70)

    print("\n🧮 Testing accuracy formula...")

    # Create test cases
    test_cases = [
        {
            'name': 'Perfect predictions',
            'predictions': torch.tensor([[1, 0, 1, 0], [0, 1, 0, 1]]),
            'labels': torch.tensor([[1, 0, 1, 0], [0, 1, 0, 1]]),
            'expected_acc': 1.0
        },
        {
            'name': 'Half correct',
            'predictions': torch.tensor([[1, 0, 1, 0], [1, 1, 0, 0]]),
            'labels': torch.tensor([[1, 0, 1, 0], [0, 1, 0, 1]]),
            'expected_acc': 0.75  # (4 + 2) / 8
        },
        {
            'name': 'All wrong',
            'predictions': torch.tensor([[0, 1, 0, 1], [1, 0, 1, 0]]),
            'labels': torch.tensor([[1, 0, 1, 0], [0, 1, 0, 1]]),
            'expected_acc': 0.0
        }
    ]

    from sklearn.metrics import accuracy_score

    for test in test_cases:
        preds = test['predictions'].numpy()
        labels = test['labels'].numpy()

        # Method 1: Element-wise accuracy
        acc1 = (preds == labels).mean()

        # Method 2: sklearn
        acc2 = accuracy_score(labels, preds)

        # Method 3: Exact match (WRONG for multi-label!)
        acc3 = np.all(preds == labels, axis=1).mean()

        print(f"\n   Test: {test['name']}")
        print(f"      Predictions: {preds.tolist()}")
        print(f"      Labels: {labels.tolist()}")
        print(f"      Expected: {test['expected_acc']:.4f}")
        print(f"      Got (element-wise): {acc1:.4f} {'✓' if abs(acc1 - test['expected_acc']) < 0.01 else '❌'}")
        print(f"      Got (sklearn): {acc2:.4f} {'✓' if abs(acc2 - test['expected_acc']) < 0.01 else '❌'}")
        print(f"      Got (exact match): {acc3:.4f} {'⚠️ WRONG METHOD!' if test['name'] == 'Half correct' else ''}")


def check_label_encoding():
    """Check if labels are properly encoded"""
    print("\n" + "=" * 70)
    print("🔍 DIAGNOSTIC 5: Checking Label Encoding")
    print("=" * 70)

    df = pd.read_csv(DATA_DIR / "train_full.csv")

    print("\n📊 Analyzing label values...")

    issues = []

    for label in LABELS:
        if label not in df.columns:
            issues.append(f"Missing column: {label}")
            continue

        unique_vals = df[label].unique()

        # Check if values are 0 and 1
        if not all(val in [0, 1, 0.0, 1.0] for val in unique_vals if not pd.isna(val)):
            issues.append(f"{label}: Contains non-binary values {unique_vals}")

        # Check for NaN
        if df[label].isna().any():
            nan_count = df[label].isna().sum()
            issues.append(f"{label}: Contains {nan_count} NaN values")

        # Check data type
        if df[label].dtype not in ['int64', 'float64']:
            issues.append(f"{label}: Wrong dtype {df[label].dtype}")

    if issues:
        print("\n   ❌ ISSUES FOUND:")
        for issue in issues:
            print(f"      • {issue}")
    else:
        print("\n   ✓ All labels properly encoded (0/1, no NaN)")

    # Print distribution
    print("\n   📊 Label distribution:")
    for label in LABELS[:7]:
        if label in df.columns:
            pos_count = (df[label] == 1).sum()
            neg_count = (df[label] == 0).sum()
            pos_pct = pos_count / len(df) * 100
            print(f"      {label:30} Pos: {pos_count:5} ({pos_pct:5.1f}%)  Neg: {neg_count:5}")


# ====================================================================
# MAIN EXECUTION
# ====================================================================

def main():
    print("🏥 MIMIC-CXR Training Diagnostic Tool")
    print("=" * 70)
    print("This will check for common training issues...")
    print()

    # Run all diagnostics
    check_csv_files()

    loader_ok = check_dataloader()

    model_ok = check_model_output()

    check_accuracy_calculation()

    check_label_encoding()

    # Final summary
    print("\n" + "=" * 70)
    print("📋 DIAGNOSTIC SUMMARY")
    print("=" * 70)

    if loader_ok and model_ok:
        print("\n✅ All basic checks passed!")
        print("\n🔍 Most likely issue: ACCURACY CALCULATION")
        print("\nYour 20% accuracy suggests you're using EXACT MATCH")
        print("instead of ELEMENT-WISE accuracy for multi-label.")
        print("\n💡 Solution: Use the corrected train_text_model.py")
    else:
        print("\n❌ Found issues - check the output above!")

    print("=" * 70)


if __name__ == "__main__":
    main()