#!/usr/bin/env python3
"""
Resume Training from Checkpoint
================================
Continue training from where you left off!
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup
from torch.optim import AdamW
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
import json
import time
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

    # Resume settings
    'total_epochs': 20,  # Your original goal
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    'num_workers': 4,
}

LABELS = [
    'Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema',
    'Enlarged Cardiomediastinum', 'Fracture', 'Lung Lesion',
    'Lung Opacity', 'No Finding', 'Pleural Effusion',
    'Pleural Other', 'Pneumonia', 'Pneumothorax', 'Support Devices'
]


# ====================================================================
# METRICS (FIXED VERSION!)
# ====================================================================

def calculate_metrics(predictions, labels, probabilities=None):
    """Calculate metrics with CORRECT accuracy for multi-label"""
    predictions = predictions.cpu().numpy()
    labels = labels.cpu().numpy()
    if probabilities is not None:
        probabilities = probabilities.cpu().numpy()

    metrics = {}

    # FIXED: Element-wise accuracy for multi-label!
    metrics['accuracy'] = (predictions == labels).mean()

    # Exact match ratio
    metrics['exact_match_ratio'] = np.all(predictions == labels, axis=1).mean()

    # Hamming loss
    metrics['hamming_loss'] = (predictions != labels).mean()

    # F1 scores
    from sklearn.metrics import f1_score
    metrics['f1_micro'] = f1_score(labels, predictions, average='micro', zero_division=0)
    metrics['f1_macro'] = f1_score(labels, predictions, average='macro', zero_division=0)

    # Per-class accuracy
    per_class_acc = []
    for i in range(labels.shape[1]):
        acc = (predictions[:, i] == labels[:, i]).mean()
        per_class_acc.append(acc)
    metrics['per_class_accuracy'] = per_class_acc

    # AUC
    if probabilities is not None:
        try:
            from sklearn.metrics import roc_auc_score
            metrics['auc_macro'] = roc_auc_score(labels, probabilities, average='macro')
        except:
            metrics['auc_macro'] = 0.0

    return metrics


# ====================================================================
# TRAINING FUNCTIONS
# ====================================================================

def train_epoch(model, dataloader, optimizer, scheduler, criterion, device, epoch):
    """Train for one epoch"""
    model.train()

    total_loss = 0
    all_predictions = []
    all_labels = []
    all_probabilities = []

    pbar = tqdm(dataloader, desc=f"Epoch {epoch} [Train]")

    for batch_idx, batch in enumerate(pbar):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)

        optimizer.zero_grad()
        logits = model(input_ids, attention_mask)
        loss = criterion(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        total_loss += loss.item()

        with torch.no_grad():
            probabilities = torch.sigmoid(logits)
            predictions = (probabilities > 0.5).float()
            all_predictions.append(predictions)
            all_labels.append(labels)
            all_probabilities.append(probabilities)

        pbar.set_postfix({
            'loss': f"{loss.item():.4f}",
            'avg_loss': f"{total_loss / (batch_idx + 1):.4f}"
        })

    all_predictions = torch.cat(all_predictions, dim=0)
    all_labels = torch.cat(all_labels, dim=0)
    all_probabilities = torch.cat(all_probabilities, dim=0)

    metrics = calculate_metrics(all_predictions, all_labels, all_probabilities)
    metrics['loss'] = total_loss / len(dataloader)

    return metrics


@torch.no_grad()
def evaluate(model, dataloader, criterion, device, split="Val"):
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
# MAIN RESUME FUNCTION
# ====================================================================

def resume_training():
    """Resume training from checkpoint"""

    print("=" * 70)
    print("🔄 Resuming Training from Checkpoint")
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

    # Load checkpoint
    print(f"\n📂 Loading checkpoint: {checkpoint_path}")
    device = torch.device(CONFIG['device'])
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # Get info from checkpoint
    start_epoch = checkpoint.get('epoch', 0)
    saved_config = checkpoint.get('config', {})

    print(f"   ✅ Checkpoint loaded!")
    print(f"   📅 Trained until epoch: {start_epoch}")
    print(f"   📊 Best val accuracy: {checkpoint.get('val_accuracy', 'N/A')}")

    # Calculate remaining epochs
    remaining_epochs = CONFIG['total_epochs'] - start_epoch

    if remaining_epochs <= 0:
        print(f"\n✅ Training already complete! ({start_epoch}/{CONFIG['total_epochs']} epochs)")
        print("\n🎉 Your model is ready to use!")
        return

    print(f"\n⏳ Remaining epochs: {remaining_epochs}")
    print(f"   Will train from epoch {start_epoch + 1} to {CONFIG['total_epochs']}")

    # Load datasets
    print(f"\n📂 Loading datasets...")
    train_dataset = MIMICCXRTextDataset(
        f"{CONFIG['data_dir']}/train_full.csv",
        tokenizer_name=saved_config.get('bert_model', 'bert-base-uncased')
    )
    val_dataset = MIMICCXRTextDataset(
        f"{CONFIG['data_dir']}/val_full.csv",
        tokenizer_name=saved_config.get('bert_model', 'bert-base-uncased')
    )

    print(f"   ✓ Train: {len(train_dataset):,} samples")
    print(f"   ✓ Val:   {len(val_dataset):,} samples")

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=saved_config.get('batch_size', 16),
        shuffle=True,
        num_workers=CONFIG['num_workers'],
        pin_memory=True if device.type == 'cuda' else False
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=saved_config.get('batch_size', 16),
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
    print(f"   ✅ Model weights loaded!")

    # Loss function
    loss_function = saved_config.get('loss_function', 'focal')
    print(f"\n📉 Loss function: {loss_function}")
    criterion = get_loss_function(
        loss_function,
        **saved_config.get('loss_params', {}).get(loss_function, {})
    )

    # Optimizer
    optimizer = AdamW(
        model.parameters(),
        lr=saved_config.get('learning_rate', 2e-5),
        weight_decay=saved_config.get('weight_decay', 0.01)
    )

    # Try to load optimizer state
    if 'optimizer_state_dict' in checkpoint:
        try:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            print(f"   ✅ Optimizer state loaded!")
        except:
            print(f"   ⚠️  Could not load optimizer state, using fresh optimizer")

    # Scheduler
    total_steps = len(train_loader) * remaining_epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=0,  # No warmup for resume
        num_training_steps=total_steps
    )

    # Load training history
    history_path = Path(CONFIG['output_dir']) / 'training_history.json'
    if history_path.exists():
        with open(history_path, 'r') as f:
            history = json.load(f)
        print(f"   ✅ Training history loaded!")
    else:
        history = {
            'train_loss': [], 'train_acc': [], 'train_emr': [],
            'val_loss': [], 'val_acc': [], 'val_emr': [],
            'learning_rate': []
        }

    best_val_acc = checkpoint.get('val_accuracy', 0)

    print("\n" + "=" * 70)
    print(f"🚀 Resuming training from epoch {start_epoch + 1}...")
    print("=" * 70)

    start_time = time.time()

    # Training loop
    for epoch in range(start_epoch + 1, CONFIG['total_epochs'] + 1):
        print(f"\n📅 Epoch {epoch}/{CONFIG['total_epochs']}")
        print("-" * 70)

        # Train
        train_metrics = train_epoch(
            model, train_loader, optimizer, scheduler, criterion, device, epoch
        )

        # Evaluate
        val_metrics = evaluate(model, val_loader, criterion, device, split="Val")

        # Print results with CORRECTED metrics
        print(f"\n📊 Epoch {epoch} Results:")
        print(
            f"   Train Loss: {train_metrics['loss']:.4f} | Acc: {train_metrics['accuracy']:.4f} | EMR: {train_metrics['exact_match_ratio']:.4f}")
        print(
            f"   Val Loss:   {val_metrics['loss']:.4f} | Acc: {val_metrics['accuracy']:.4f} | EMR: {val_metrics['exact_match_ratio']:.4f}")

        # Update history
        history['train_loss'].append(train_metrics['loss'])
        history['train_acc'].append(train_metrics['accuracy'])
        history['train_emr'].append(train_metrics['exact_match_ratio'])
        history['val_loss'].append(val_metrics['loss'])
        history['val_acc'].append(val_metrics['accuracy'])
        history['val_emr'].append(val_metrics['exact_match_ratio'])
        history['learning_rate'].append(optimizer.param_groups[0]['lr'])

        # Save if better
        if val_metrics['accuracy'] > best_val_acc:
            best_val_acc = val_metrics['accuracy']

            model_path = Path(CONFIG['output_dir']) / 'best_model.pt'
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_accuracy': val_metrics['accuracy'],
                'val_metrics': val_metrics,
                'config': saved_config
            }, model_path)

            print(f"   💾 Best model saved! (Val Acc: {best_val_acc:.4f})")

        # Save history after each epoch
        with open(history_path, 'w') as f:
            json.dump(history, f, indent=2)

    elapsed_time = time.time() - start_time

    print("\n" + "=" * 70)
    print("✅ Training Complete!")
    print("=" * 70)
    print(f"   Completed epochs: {start_epoch} → {CONFIG['total_epochs']}")
    print(f"   Time for remaining epochs: {elapsed_time / 60:.2f} minutes")
    print(f"   Best val accuracy: {best_val_acc:.4f}")
    print(f"   Model saved to: {CONFIG['output_dir']}/best_model.pt")
    print("=" * 70)

    # Load best model for final evaluation
    print("\n🔍 Final evaluation on test set...")
    test_dataset = MIMICCXRTextDataset(
        f"{CONFIG['data_dir']}/test_full.csv",
        tokenizer_name=saved_config.get('bert_model', 'bert-base-uncased')
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=saved_config.get('batch_size', 16),
        shuffle=False,
        num_workers=CONFIG['num_workers']
    )

    checkpoint = torch.load(Path(CONFIG['output_dir']) / 'best_model.pt', weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])

    test_metrics = evaluate(model, test_loader, criterion, device, split="Test")

    print("\n📊 Final Test Results:")
    print("=" * 70)
    print(f"  Overall Accuracy:     {test_metrics['accuracy']:.4f}")
    print(f"  Exact Match Ratio:    {test_metrics['exact_match_ratio']:.4f}")
    print(f"  F1 Micro:             {test_metrics['f1_micro']:.4f}")
    print(f"  F1 Macro:             {test_metrics['f1_macro']:.4f}")
    print("\n  Per-Class Accuracy:")
    for i, label in enumerate(LABELS):
        print(f"    {label:30} {test_metrics['per_class_accuracy'][i]:.4f}")
    print("=" * 70)

    # Save test metrics
    test_metrics_path = Path(CONFIG['output_dir']) / 'test_metrics.json'
    test_metrics_serializable = {
        k: v.tolist() if isinstance(v, np.ndarray) else v
        for k, v in test_metrics.items()
    }
    with open(test_metrics_path, 'w') as f:
        json.dump(test_metrics_serializable, f, indent=2)

    print(f"\n💾 Test metrics saved to: {test_metrics_path}")
    print("\n🎉 Your model is complete and ready to use!")


if __name__ == "__main__":
    resume_training()