#!/usr/bin/env python3
"""
Train DenseNet121 Image Model for MIMIC-CXR
===========================================
Optimized for GTX 1650 4GB GPU
Uses DenseNet121 (CheXNet architecture)
"""

import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import numpy as np
from pathlib import Path
from tqdm import tqdm
import json
import time
import warnings

warnings.filterwarnings('ignore')

from densenet_model import DenseNet121MultiLabelClassifier
from image_dataset_loader import get_image_dataloaders

# ====================================================================
# CONFIGURATION - OPTIMIZED FOR GTX 1650 4GB
# ====================================================================

CONFIG = {
    # Paths
    'output_dir': 'D:/SUPCOM/newTutore/mimic-cxr-multilabel/models_image',

    # Model
    'num_labels': 14,
    'hidden_dims': [1024, 512, 256],
    'dropout_rate': 0.3,
    'freeze_features': False,  # Can train full model now!
    'pretrained': True,

    # Training
    'num_epochs': 20,
    'batch_size': 16,  # Can use larger batch now!
    'learning_rate': 1e-4,
    'weight_decay': 1e-4,
    'warmup_epochs': 2,

    # Loss
    'loss_function': 'bce',

    # Optimization
    'gradient_clip': 1.0,
    'early_stopping_patience': 5,

    # Hardware
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    'num_workers': 4,

    # Checkpointing
    'save_every_n_epochs': 5,
}

LABELS = [
    'Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema',
    'Enlarged Cardiomediastinum', 'Fracture', 'Lung Lesion',
    'Lung Opacity', 'No Finding', 'Pleural Effusion',
    'Pleural Other', 'Pneumonia', 'Pneumothorax', 'Support Devices'
]


# ====================================================================
# FOCAL LOSS
# ====================================================================

class FocalLoss(nn.Module):
    """Focal Loss for class imbalance"""

    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, inputs, targets):
        BCE_loss = nn.functional.binary_cross_entropy_with_logits(
            inputs, targets, reduction='none'
        )
        pt = torch.exp(-BCE_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * BCE_loss
        return focal_loss.mean()


# ====================================================================
# METRICS
# ====================================================================

def calculate_metrics(predictions, labels, probabilities=None):
    """Calculate comprehensive metrics"""
    predictions = predictions.cpu().numpy()
    labels = labels.cpu().numpy()

    metrics = {}

    # Element-wise accuracy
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
            probabilities = probabilities.cpu().numpy()
            metrics['auc_macro'] = roc_auc_score(labels, probabilities, average='macro')
        except:
            metrics['auc_macro'] = 0.0

    return metrics


# ====================================================================
# TRAINING & EVALUATION
# ====================================================================

def train_epoch(model, dataloader, criterion, optimizer, scheduler, device, epoch):
    """Train for one epoch"""
    model.train()

    total_loss = 0
    all_predictions = []
    all_labels = []
    all_probabilities = []

    pbar = tqdm(dataloader, desc=f"Epoch {epoch} [Train]")

    for batch in pbar:
        images = batch['image'].to(device)
        labels = batch['labels'].to(device)

        # Forward
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)

        # Backward
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), CONFIG['gradient_clip'])
        optimizer.step()

        # Metrics
        total_loss += loss.item()
        probabilities = torch.sigmoid(logits)
        predictions = (probabilities > 0.5).float()

        all_predictions.append(predictions.detach())
        all_labels.append(labels.detach())
        all_probabilities.append(probabilities.detach())

        pbar.set_postfix({
            'loss': f"{loss.item():.4f}",
            'lr': f"{scheduler.get_last_lr()[0]:.6f}"
        })

    scheduler.step()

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
        images = batch['image'].to(device)
        labels = batch['labels'].to(device)

        logits = model(images)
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
# MAIN TRAINING
# ====================================================================

def train():
    """Main training function"""

    print("=" * 70)
    print("🚀 Training DenseNet121 Image Model (CheXNet Architecture)")
    print("=" * 70)

    # Create output directory
    output_dir = Path(CONFIG['output_dir'])
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save config
    with open(output_dir / 'config.json', 'w') as f:
        json.dump(CONFIG, f, indent=2)

    # Setup device
    device = torch.device(CONFIG['device'])
    print(f"\n🖥️  Device: {device}")

    if device.type == 'cuda':
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
        print(f"   Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

        # Clear cache
        torch.cuda.empty_cache()
        print(f"   ✅ GPU cache cleared")

    # Load data
    print("\n📂 Loading datasets...")
    train_loader, val_loader, test_loader = get_image_dataloaders(
        batch_size=CONFIG['batch_size'],
        num_workers=CONFIG['num_workers'],
        image_size=224,  # DenseNet uses 224
        augment_train=True
    )

    # Initialize model
    print("\n🔧 Initializing DenseNet121...")
    model = DenseNet121MultiLabelClassifier(
        num_labels=CONFIG['num_labels'],
        hidden_dims=CONFIG['hidden_dims'],
        dropout_rate=CONFIG['dropout_rate'],
        freeze_features=CONFIG['freeze_features'],
        pretrained=CONFIG['pretrained']
    )
    model = model.to(device)

    # Model stats
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\n📊 Model size:")
    print(f"   Total params: {total_params:,}")
    print(f"   Trainable: {trainable_params:,}")
    print(f"   Size: ~{total_params * 4 / 1e6:.1f} MB")

    # Loss
    criterion = nn.BCEWithLogitsLoss()
    print(f"   Loss: Binary Cross-Entropy")

    # Optimizer
    optimizer = AdamW(
        model.parameters(),
        lr=CONFIG['learning_rate'],
        weight_decay=CONFIG['weight_decay']
    )

    # Scheduler
    total_steps = len(train_loader) * CONFIG['num_epochs']
    warmup_steps = len(train_loader) * CONFIG['warmup_epochs']

    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=total_steps - warmup_steps,
        eta_min=CONFIG['learning_rate'] * 0.01
    )

    print(f"   Optimizer: AdamW (lr={CONFIG['learning_rate']})")

    # Training history
    history = {
        'train_loss': [], 'train_acc': [], 'train_f1': [],
        'val_loss': [], 'val_acc': [], 'val_f1': [], 'val_auc': [],
    }

    best_val_acc = 0
    patience_counter = 0

    # Training loop
    print("\n" + "=" * 70)
    print("🏋️  Starting Training")
    print("=" * 70)
    print(f"⏱️  Estimated: ~10-12 minutes/epoch")
    print(f"⏱️  Total: ~3-4 hours for 20 epochs")
    print("=" * 70)

    start_time = time.time()

    for epoch in range(1, CONFIG['num_epochs'] + 1):
        epoch_start = time.time()

        print(f"\n📅 Epoch {epoch}/{CONFIG['num_epochs']}")
        print("-" * 70)

        # Train
        train_metrics = train_epoch(
            model, train_loader, criterion, optimizer, scheduler, device, epoch
        )

        # Validate
        val_metrics = evaluate(model, val_loader, criterion, device)

        epoch_time = time.time() - epoch_start

        # Log
        print(f"\n📊 Epoch {epoch} ({epoch_time / 60:.1f} min):")
        print(f"   Train - Loss: {train_metrics['loss']:.4f}, "
              f"Acc: {train_metrics['accuracy']:.4f}, F1: {train_metrics['f1_macro']:.4f}")
        print(f"   Val   - Loss: {val_metrics['loss']:.4f}, "
              f"Acc: {val_metrics['accuracy']:.4f}, F1: {val_metrics['f1_macro']:.4f}, "
              f"AUC: {val_metrics.get('auc_macro', 0):.4f}")

        # Time estimate
        elapsed = time.time() - start_time
        avg_time = elapsed / epoch
        remaining = avg_time * (CONFIG['num_epochs'] - epoch)
        print(f"   ⏱️  Remaining: {remaining / 3600:.1f} hours")

        # Save history
        history['train_loss'].append(train_metrics['loss'])
        history['train_acc'].append(train_metrics['accuracy'])
        history['train_f1'].append(train_metrics['f1_macro'])
        history['val_loss'].append(val_metrics['loss'])
        history['val_acc'].append(val_metrics['accuracy'])
        history['val_f1'].append(val_metrics['f1_macro'])
        history['val_auc'].append(val_metrics.get('auc_macro', 0))

        # Save best
        if val_metrics['accuracy'] > best_val_acc:
            best_val_acc = val_metrics['accuracy']
            patience_counter = 0

            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_accuracy': val_metrics['accuracy'],
                'val_f1': val_metrics['f1_macro'],
                'config': CONFIG
            }

            torch.save(checkpoint, output_dir / 'best_model.pt')
            print(f"   ✅ Best model saved! (Acc: {best_val_acc:.4f})")
        else:
            patience_counter += 1

        # Periodic save
        if epoch % CONFIG['save_every_n_epochs'] == 0:
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'config': CONFIG
            }
            torch.save(checkpoint, output_dir / f'checkpoint_epoch_{epoch}.pt')

        # Early stopping
        if patience_counter >= CONFIG['early_stopping_patience']:
            print(f"\n⚠️  Early stopping (patience={CONFIG['early_stopping_patience']})")
            break

    # Complete
    training_time = time.time() - start_time

    print("\n" + "=" * 70)
    print("✅ Training Complete!")
    print("=" * 70)
    print(f"⏱️  Total: {training_time / 3600:.2f} hours")
    print(f"🏆 Best val accuracy: {best_val_acc:.4f}")

    # Save history
    with open(output_dir / 'training_history.json', 'w') as f:
        json.dump(history, f, indent=2)

    print(f"\n💾 Saved to: {output_dir}")
    print("=" * 70)


if __name__ == "__main__":
    train()