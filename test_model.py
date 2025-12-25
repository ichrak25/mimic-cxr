#!/usr/bin/env python3
"""
Test Model Only
===============
Evaluate your trained model on the test set without retraining
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
from pathlib import Path
from tqdm import tqdm
import json
import warnings

warnings.filterwarnings('ignore')

import sys
from bert_multilabel_model import BERTMultiLabelClassifier, get_loss_function

# Ajouter le dossier processed au PYTHONPATH
sys.path.append(str(Path("mimic-cxr-multilabel/processed").resolve()))

from pytorch_dataset_loader import MIMICCXRTextDataset

# ====================================================================
# CONFIGURATION
# ====================================================================

CONFIG = {
    # Paths
    'data_dir': 'D:/SUPCOM/newTutore/mimic-cxr-multilabel/processed',
    'checkpoint_path': 'D:/SUPCOM/newTutore/mimic-cxr-multilabel/models/best_model.pt',
    'output_dir': 'D:/SUPCOM/newTutore/mimic-cxr-multilabel/models',

    # Test settings
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    'num_workers': 4,
    'batch_size': 16,  # You can adjust this if needed
}

LABELS = [
    'Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema',
    'Enlarged Cardiomediastinum', 'Fracture', 'Lung Lesion',
    'Lung Opacity', 'No Finding', 'Pleural Effusion',
    'Pleural Other', 'Pneumonia', 'Pneumothorax', 'Support Devices'
]


# ====================================================================
# METRICS
# ====================================================================

def calculate_metrics(predictions, labels, probabilities=None):
    """Calculate metrics with CORRECT accuracy for multi-label"""
    predictions = predictions.cpu().numpy()
    labels = labels.cpu().numpy()
    if probabilities is not None:
        probabilities = probabilities.cpu().numpy()

    metrics = {}

    # Element-wise accuracy for multi-label
    metrics['accuracy'] = (predictions == labels).mean()

    # Exact match ratio
    metrics['exact_match_ratio'] = np.all(predictions == labels, axis=1).mean()

    # Hamming loss
    metrics['hamming_loss'] = (predictions != labels).mean()

    # F1 scores
    from sklearn.metrics import f1_score
    metrics['f1_micro'] = f1_score(labels, predictions, average='micro', zero_division=0)
    metrics['f1_macro'] = f1_score(labels, predictions, average='macro', zero_division=0)

    # Per-class metrics
    per_class_acc = []
    per_class_f1 = []
    for i in range(labels.shape[1]):
        acc = (predictions[:, i] == labels[:, i]).mean()
        f1 = f1_score(labels[:, i], predictions[:, i], zero_division=0)
        per_class_acc.append(acc)
        per_class_f1.append(f1)

    metrics['per_class_accuracy'] = per_class_acc
    metrics['per_class_f1'] = per_class_f1

    # AUC
    if probabilities is not None:
        try:
            from sklearn.metrics import roc_auc_score
            metrics['auc_macro'] = roc_auc_score(labels, probabilities, average='macro')

            # Per-class AUC
            per_class_auc = []
            for i in range(labels.shape[1]):
                try:
                    auc = roc_auc_score(labels[:, i], probabilities[:, i])
                    per_class_auc.append(auc)
                except:
                    per_class_auc.append(0.0)
            metrics['per_class_auc'] = per_class_auc
        except:
            metrics['auc_macro'] = 0.0
            metrics['per_class_auc'] = [0.0] * labels.shape[1]

    return metrics


# ====================================================================
# EVALUATION FUNCTION
# ====================================================================

@torch.no_grad()
def evaluate(model, dataloader, criterion, device, split="Test"):
    """Evaluate model"""
    model.eval()

    total_loss = 0
    all_predictions = []
    all_labels = []
    all_probabilities = []

    pbar = tqdm(dataloader, desc=f"Evaluating [{split}]")

    for batch in pbar:
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)

        logits = model(input_ids, attention_mask)
        loss = criterion(logits, labels)
        total_loss += loss.item()

        probabilities = torch.sigmoid(logits)
        predictions = (probabilities > 0.5).float()

        all_predictions.append(predictions)
        all_labels.append(labels)
        all_probabilities.append(probabilities)

        pbar.set_postfix({'loss': f"{loss.item():.4f}"})

    all_predictions = torch.cat(all_predictions, dim=0)
    all_labels = torch.cat(all_labels, dim=0)
    all_probabilities = torch.cat(all_probabilities, dim=0)

    metrics = calculate_metrics(all_predictions, all_labels, all_probabilities)
    metrics['loss'] = total_loss / len(dataloader)

    return metrics


# ====================================================================
# MAIN TEST FUNCTION
# ====================================================================

def test_model():
    """Test the trained model"""

    print("=" * 70)
    print("🧪 Testing Trained Model")
    print("=" * 70)

    # Check if checkpoint exists
    checkpoint_path = Path(CONFIG['checkpoint_path'])
    if not checkpoint_path.exists():
        print(f"\n❌ Checkpoint not found: {checkpoint_path}")
        print("\n💡 Available files:")
        models_dir = Path(CONFIG['output_dir'])
        for file in models_dir.glob("*.pt"):
            print(f"   - {file.name}")
        return

    # Set device
    device = torch.device(CONFIG['device'])
    print(f"\n🖥️  Device: {device}")

    if device.type == 'cuda':
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
        print(f"   Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

    # Load checkpoint
    print(f"\n📂 Loading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    saved_config = checkpoint.get('config', {})

    print(f"   ✅ Checkpoint loaded!")
    print(f"   📅 Trained until epoch: {checkpoint.get('epoch', 'N/A')}")
    print(f"   📊 Best val accuracy: {checkpoint.get('val_accuracy', 'N/A'):.4f}")

    # Load test dataset
    print(f"\n📂 Loading test dataset...")
    test_dataset = MIMICCXRTextDataset(
        f"{CONFIG['data_dir']}/test_full.csv",
        tokenizer_name=saved_config.get('bert_model', 'bert-base-uncased')
    )
    print(f"   ✓ Test: {len(test_dataset):,} samples")

    # Create dataloader
    test_loader = DataLoader(
        test_dataset,
        batch_size=CONFIG['batch_size'],
        shuffle=False,
        num_workers=CONFIG['num_workers'],
        pin_memory=True if device.type == 'cuda' else False
    )

    # Initialize model
    print(f"\n🔧 Initializing model...")
    model = BERTMultiLabelClassifier(
        num_labels=saved_config.get('num_labels', 14),
        bert_model_name=saved_config.get('bert_model', 'bert-base-uncased'),
        hidden_dims=saved_config.get('hidden_dims', [768, 512, 256]),
        dropout_rate=saved_config.get('dropout_rate', 0.3),
        freeze_bert_layers=saved_config.get('freeze_bert_layers', 6)
    )

    # Load model weights
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()

    print(f"   ✅ Model loaded and ready!")

    # Loss function
    loss_function = saved_config.get('loss_function', 'bce')
    criterion = get_loss_function(
        loss_function,
        **saved_config.get('loss_params', {}).get(loss_function, {})
    )

    # Run evaluation
    print("\n" + "=" * 70)
    print("🔍 Running Test Evaluation...")
    print("=" * 70)

    test_metrics = evaluate(model, test_loader, criterion, device, split="Test")

    # Display results
    print("\n" + "=" * 70)
    print("📊 FINAL TEST RESULTS")
    print("=" * 70)
    print(f"\n  Overall Metrics:")
    print(f"  ├─ Test Loss:          {test_metrics['loss']:.4f}")
    print(f"  ├─ Overall Accuracy:   {test_metrics['accuracy']:.4f}")
    print(f"  ├─ Exact Match Ratio:  {test_metrics['exact_match_ratio']:.4f}")
    print(f"  ├─ Hamming Loss:       {test_metrics['hamming_loss']:.4f}")
    print(f"  ├─ F1 Micro:           {test_metrics['f1_micro']:.4f}")
    print(f"  ├─ F1 Macro:           {test_metrics['f1_macro']:.4f}")
    print(f"  └─ AUC Macro:          {test_metrics.get('auc_macro', 0.0):.4f}")

    print(f"\n  Per-Class Results:")
    print(f"  {'Label':<30} {'Accuracy':<10} {'F1':<10} {'AUC':<10}")
    print(f"  {'-' * 60}")

    for i, label in enumerate(LABELS):
        acc = test_metrics['per_class_accuracy'][i]
        f1 = test_metrics['per_class_f1'][i]
        auc = test_metrics.get('per_class_auc', [0.0] * 14)[i]
        print(f"  {label:<30} {acc:<10.4f} {f1:<10.4f} {auc:<10.4f}")

    print("=" * 70)

    # Save test metrics
    test_metrics_path = Path(CONFIG['output_dir']) / 'test_metrics.json'
    test_metrics_serializable = {
        k: (v.tolist() if isinstance(v, np.ndarray) else
            [float(x) for x in v] if isinstance(v, list) else v)
        for k, v in test_metrics.items()
    }

    # Add labels for reference
    test_metrics_serializable['labels'] = LABELS

    with open(test_metrics_path, 'w') as f:
        json.dump(test_metrics_serializable, f, indent=2)

    print(f"\n💾 Test metrics saved to: {test_metrics_path}")
    print("\n🎉 Testing complete!")
    print("=" * 70)


if __name__ == "__main__":
    test_model()