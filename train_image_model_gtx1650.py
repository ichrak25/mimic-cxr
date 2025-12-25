#!/usr/bin/env python3
"""
Train MedSigLIP Image Model - GTX 1650 4GB Optimized
====================================================
Optimized for GTX 1650 with 4GB memory
"""

import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
# Set Hugging Face cache to D: drive
os.environ['HF_HOME'] = 'D:/huggingface_cache'
os.environ['TRANSFORMERS_CACHE'] = 'D:/huggingface_cache'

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

from medsiglip_model import MedSigLIPMultiLabelClassifier
from image_dataset_loader import get_image_dataloaders

# ====================================================================
# CONFIGURATION - OPTIMIZED FOR GTX 1650 4GB
# ====================================================================

CONFIG = {
    # Paths
    'output_dir': 'D:/SUPCOM/newTutore/mimic-cxr-multilabel/models_image',

    # Model - CRITICAL FOR 4GB GPU
    'num_labels': 14,
    'hidden_dims': [1152, 512, 256],  # Match MedSigLIP embedding (1152)
    'dropout_rate': 0.3,
    'freeze_encoder': True,  # ⚠️ CRITICAL: Must freeze for 4GB GPU!

    # Training
    'num_epochs': 20,
    'batch_size': 4,  # ⚠️ Small batch for 4GB GPU
    'learning_rate': 2e-4,  # Higher LR since only training head
    'weight_decay': 0.01,
    'warmup_epochs': 2,

    # Loss
    'loss_function': 'bce',
    'focal_alpha': 0.25,
    'focal_gamma': 2.0,

    # Optimization
    'gradient_clip': 1.0,
    'early_stopping_patience': 5,

    # Hardware - OPTIMIZED FOR LOW MEMORY
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    'num_workers': 0,  # ⚠️ Set to 0 to save RAM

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
# LOSS FUNCTIONS
# ====================================================================

class FocalLoss(nn.Module):
    """Focal Loss for handling class imbalance"""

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

    # AUC if probabilities provided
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

        # Forward pass
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)

        # Backward pass
        loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), CONFIG['gradient_clip'])

        optimizer.step()

        # Metrics
        total_loss += loss.item()
        probabilities = torch.sigmoid(logits)
        predictions = (probabilities > 0.5).float()

        all_predictions.append(predictions.detach())
        all_labels.append(labels.detach())
        all_probabilities.append(probabilities.detach())

        # Update progress bar
        pbar.set_postfix({
            'loss': f"{loss.item():.4f}",
            'lr': f"{scheduler.get_last_lr()[0]:.6f}"
        })

    # Update learning rate
    scheduler.step()

    # Calculate epoch metrics
    all_predictions = torch.cat(all_predictions, dim=0)
    all_labels = torch.cat(all_labels, dim=0)
    all_probabilities = torch.cat(all_probabilities, dim=0)

    metrics = calculate_metrics(all_predictions, all_labels, all_probabilities)
    metrics['loss'] = total_loss / len(dataloader)

    return metrics


@torch.no_grad()
def evaluate(model, dataloader, criterion, device, split="Val"):
    """Evaluate the model"""
    model.eval()

    total_loss = 0
    all_predictions = []
    all_labels = []
    all_probabilities = []

    pbar = tqdm(dataloader, desc=f"Evaluating [{split}]")

    for batch in pbar:
        images = batch['image'].to(device)
        labels = batch['labels'].to(device)

        # Forward pass
        logits = model(images)
        loss = criterion(logits, labels)

        total_loss += loss.item()
        probabilities = torch.sigmoid(logits)
        predictions = (probabilities > 0.5).float()

        all_predictions.append(predictions)
        all_labels.append(labels)
        all_probabilities.append(probabilities)

        pbar.set_postfix({'loss': f"{loss.item():.4f}"})

    # Calculate metrics
    all_predictions = torch.cat(all_predictions, dim=0)
    all_labels = torch.cat(all_labels, dim=0)
    all_probabilities = torch.cat(all_probabilities, dim=0)

    metrics = calculate_metrics(all_predictions, all_labels, all_probabilities)
    metrics['loss'] = total_loss / len(dataloader)

    return metrics


# ====================================================================
# MAIN TRAINING LOOP
# ====================================================================

def train():
    """Main training function"""

    print("=" * 70)
    print("🚀 Training MedSigLIP Image Model (GTX 1650 Optimized)")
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
        print(f"   ⚠️  GTX 1650 4GB - Using optimized settings")

    # Load data
    print("\n📂 Loading datasets...")
    train_loader, val_loader, test_loader = get_image_dataloaders(
        batch_size=CONFIG['batch_size'],
        num_workers=CONFIG['num_workers'],
        image_size=448,
        augment_train=True
    )

    # Initialize model
    print("\n🔧 Initializing MedSigLIP model...")
    model = MedSigLIPMultiLabelClassifier(
        num_labels=CONFIG['num_labels'],
        hidden_dims=CONFIG['hidden_dims'],
        dropout_rate=CONFIG['dropout_rate'],
        freeze_encoder=CONFIG['freeze_encoder']
    )
    model = model.to(device)

    # Count trainable parameters
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\n📊 Model size:")
    print(f"   Total params: {total_params:,}")
    print(f"   Trainable params: {trainable_params:,}")
    print(f"   Frozen params: {total_params - trainable_params:,}")

    # Loss function
    if CONFIG['loss_function'] == 'focal':
        criterion = FocalLoss(
            alpha=CONFIG['focal_alpha'],
            gamma=CONFIG['focal_gamma']
        )
        print(f"   Loss: Focal Loss (α={CONFIG['focal_alpha']}, γ={CONFIG['focal_gamma']})")
    else:
        criterion = nn.BCEWithLogitsLoss()
        print(f"   Loss: Binary Cross-Entropy")

    # Optimizer
    optimizer = AdamW(
        model.parameters(),
        lr=CONFIG['learning_rate'],
        weight_decay=CONFIG['weight_decay']
    )

    # Learning rate scheduler
    total_steps = len(train_loader) * CONFIG['num_epochs']
    warmup_steps = len(train_loader) * CONFIG['warmup_epochs']

    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=total_steps - warmup_steps,
        eta_min=CONFIG['learning_rate'] * 0.01
    )

    print(f"   Optimizer: AdamW (lr={CONFIG['learning_rate']}, wd={CONFIG['weight_decay']})")
    print(f"   Scheduler: CosineAnnealing")

    # Training history
    history = {
        'train_loss': [],
        'train_acc': [],
        'train_f1': [],
        'val_loss': [],
        'val_acc': [],
        'val_f1': [],
        'val_auc': [],
    }

    best_val_acc = 0
    patience_counter = 0

    # Training loop
    print("\n" + "=" * 70)
    print("🏋️  Starting Training")
    print("=" * 70)
    print(f"⏱️  Estimated time per epoch: ~25-30 minutes")
    print(f"⏱️  Total estimated time: ~8-10 hours")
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
        val_metrics = evaluate(model, val_loader, criterion, device, split="Val")

        epoch_time = time.time() - epoch_start

        # Log metrics
        print(f"\n📊 Epoch {epoch} Results (took {epoch_time / 60:.1f} min):")
        print(f"   Train - Loss: {train_metrics['loss']:.4f}, "
              f"Acc: {train_metrics['accuracy']:.4f}, "
              f"F1: {train_metrics['f1_macro']:.4f}")
        print(f"   Val   - Loss: {val_metrics['loss']:.4f}, "
              f"Acc: {val_metrics['accuracy']:.4f}, "
              f"F1: {val_metrics['f1_macro']:.4f}, "
              f"AUC: {val_metrics.get('auc_macro', 0):.4f}")

        # Estimate remaining time
        elapsed = time.time() - start_time
        avg_time_per_epoch = elapsed / epoch
        remaining_epochs = CONFIG['num_epochs'] - epoch
        estimated_remaining = avg_time_per_epoch * remaining_epochs
        print(f"   ⏱️  Estimated time remaining: {estimated_remaining / 3600:.1f} hours")

        # Save history
        history['train_loss'].append(train_metrics['loss'])
        history['train_acc'].append(train_metrics['accuracy'])
        history['train_f1'].append(train_metrics['f1_macro'])
        history['val_loss'].append(val_metrics['loss'])
        history['val_acc'].append(val_metrics['accuracy'])
        history['val_f1'].append(val_metrics['f1_macro'])
        history['val_auc'].append(val_metrics.get('auc_macro', 0))

        # Save best model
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
            print(f"   ✅ Best model saved! (Val Acc: {best_val_acc:.4f})")
        else:
            patience_counter += 1

        # Save checkpoint periodically
        if epoch % CONFIG['save_every_n_epochs'] == 0:
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_accuracy': val_metrics['accuracy'],
                'config': CONFIG
            }
            torch.save(checkpoint, output_dir / f'checkpoint_epoch_{epoch}.pt')

        # Early stopping
        if patience_counter >= CONFIG['early_stopping_patience']:
            print(f"\n⚠️  Early stopping triggered (patience={CONFIG['early_stopping_patience']})")
            break

    # Training complete
    training_time = time.time() - start_time

    print("\n" + "=" * 70)
    print("✅ Training Complete!")
    print("=" * 70)
    print(f"⏱️  Total time: {training_time / 3600:.2f} hours")
    print(f"🏆 Best validation accuracy: {best_val_acc:.4f}")

    # Save history
    with open(output_dir / 'training_history.json', 'w') as f:
        json.dump(history, f, indent=2)

    print(f"\n💾 All files saved to: {output_dir}")
    print("=" * 70)


if __name__ == "__main__":
    train()