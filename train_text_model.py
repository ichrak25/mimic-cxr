#!/usr/bin/env python3
"""
Training Script for BERT Multi-Label Classifier
===============================================
Complete training pipeline with:
- Multiple loss functions
- Early stopping
- Model checkpointing
- Comprehensive evaluation
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import BertTokenizer, get_linear_schedule_with_warmup
from torch.optim import AdamW
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
import json
import time
from sklearn.metrics import accuracy_score, hamming_loss, f1_score, roc_auc_score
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
    'output_dir': 'D:/SUPCOM/newTutore/mimic-cxr-multilabel/models',
    'log_dir': 'D:/SUPCOM/newTutore/mimic-cxr-multilabel/logs',

    # Model
    'bert_model': 'bert-base-uncased',
    'num_labels': 14,
    'hidden_dims': [448, 416, 256],
    'dropout_rate': 0.1337,
    'freeze_bert_layers': 7,

    # Training
    'batch_size': 4,
    'num_epochs': 20,
    'learning_rate': 1.74175e-5,
    'weight_decay': 0.06806,
    'warmup_steps': 500,
    'max_grad_norm': 1.0,

    # Loss function
    'loss_function': 'bce',  # On utilise BCE car c’est ce qui a été trouvé
    'loss_params': {
        'focal': {'alpha': 0.4927, 'gamma': 2.1259},
        'dice': {'smooth': 1.0},
        'asymmetric': {'gamma_neg': 4, 'gamma_pos': 1, 'clip': 0.05}
    },

    # Early stopping
    'patience': 5,
    'min_delta': 0.001,

    # Device
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    'num_workers': 4,

    # Evaluation
    'eval_every_n_steps': 500,
    'threshold': 0.5,

    # Reproducibility
    'seed': 42
}


LABELS = [
    'Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema',
    'Enlarged Cardiomediastinum', 'Fracture', 'Lung Lesion',
    'Lung Opacity', 'No Finding', 'Pleural Effusion',
    'Pleural Other', 'Pneumonia', 'Pneumothorax', 'Support Devices'
]


# ====================================================================
# UTILITY FUNCTIONS
# ====================================================================

def set_seed(seed):
    """Set random seeds for reproducibility"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def create_directories():
    """Create necessary directories"""
    Path(CONFIG['output_dir']).mkdir(parents=True, exist_ok=True)
    Path(CONFIG['log_dir']).mkdir(parents=True, exist_ok=True)


def save_config(config, path):
    """Save configuration to JSON"""
    with open(path, 'w') as f:
        json.dump(config, f, indent=2)


# ====================================================================
# METRICS
# ====================================================================

def calculate_metrics(predictions, labels, probabilities=None):
    """
    Calculate comprehensive metrics for multi-label classification

    Args:
        predictions: [batch_size, num_labels] (binary)
        labels: [batch_size, num_labels] (binary)
        probabilities: [batch_size, num_labels] (optional, for AUC)

    Returns:
        Dictionary of metrics
    """
    # Convert to numpy
    predictions = predictions.cpu().numpy()
    labels = labels.cpu().numpy()
    if probabilities is not None:
        probabilities = probabilities.cpu().numpy()

    metrics = {}

    # Overall accuracy (ELEMENT-WISE for multi-label!)
    # This is the proportion of correct individual label predictions
    metrics['accuracy'] = (predictions == labels).mean()

    # Exact match ratio (all labels must match)
    exact_matches = np.all(predictions == labels, axis=1).mean()
    metrics['exact_match_ratio'] = exact_matches

    # Hamming loss (proportion of incorrect labels)
    metrics['hamming_loss'] = hamming_loss(labels, predictions)

    # F1 scores
    metrics['f1_micro'] = f1_score(labels, predictions, average='micro', zero_division=0)
    metrics['f1_macro'] = f1_score(labels, predictions, average='macro', zero_division=0)
    metrics['f1_weighted'] = f1_score(labels, predictions, average='weighted', zero_division=0)

    # Per-class metrics
    per_class_acc = []
    per_class_f1 = []

    for i in range(labels.shape[1]):
        acc = accuracy_score(labels[:, i], predictions[:, i])
        f1 = f1_score(labels[:, i], predictions[:, i], zero_division=0)
        per_class_acc.append(acc)
        per_class_f1.append(f1)

    metrics['per_class_accuracy'] = per_class_acc
    metrics['per_class_f1'] = per_class_f1

    # AUC (if probabilities provided)
    if probabilities is not None:
        try:
            metrics['auc_macro'] = roc_auc_score(labels, probabilities, average='macro')
            metrics['auc_weighted'] = roc_auc_score(labels, probabilities, average='weighted')
        except:
            metrics['auc_macro'] = 0.0
            metrics['auc_weighted'] = 0.0

    return metrics


def print_metrics(metrics, prefix=""):
    """Pretty print metrics"""
    print(f"\n{prefix}Metrics:")
    print("=" * 70)
    print(f"  Overall Accuracy:     {metrics['accuracy']:.4f}")
    print(f"  Exact Match Ratio:    {metrics['exact_match_ratio']:.4f}")
    print(f"  Hamming Loss:         {metrics['hamming_loss']:.4f}")
    print(f"  F1 Micro:             {metrics['f1_micro']:.4f}")
    print(f"  F1 Macro:             {metrics['f1_macro']:.4f}")
    print(f"  F1 Weighted:          {metrics['f1_weighted']:.4f}")

    if 'auc_macro' in metrics:
        print(f"  AUC Macro:            {metrics['auc_macro']:.4f}")
        print(f"  AUC Weighted:         {metrics['auc_weighted']:.4f}")

    print("\n  Per-Class Accuracy:")
    for i, label in enumerate(LABELS):
        print(f"    {label:30} {metrics['per_class_accuracy'][i]:.4f}")
    print("=" * 70)


# ====================================================================
# TRAINING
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
        # Move to device
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)

        # Forward pass
        optimizer.zero_grad()
        logits = model(input_ids, attention_mask)

        # Calculate loss
        loss = criterion(logits, labels)

        # Backward pass
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), CONFIG['max_grad_norm'])
        optimizer.step()
        scheduler.step()

        # Track metrics
        total_loss += loss.item()

        # Get predictions
        with torch.no_grad():
            probabilities = torch.sigmoid(logits)
            predictions = (probabilities > CONFIG['threshold']).float()

            all_predictions.append(predictions)
            all_labels.append(labels)
            all_probabilities.append(probabilities)

        # Update progress bar
        pbar.set_postfix({
            'loss': f"{loss.item():.4f}",
            'avg_loss': f"{total_loss / (batch_idx + 1):.4f}"
        })

    # Calculate epoch metrics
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
        # Move to device
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)

        # Forward pass
        logits = model(input_ids, attention_mask)

        # Calculate loss
        loss = criterion(logits, labels)
        total_loss += loss.item()

        # Get predictions
        probabilities = torch.sigmoid(logits)
        predictions = (probabilities > CONFIG['threshold']).float()

        all_predictions.append(predictions)
        all_labels.append(labels)
        all_probabilities.append(probabilities)

        # Update progress bar
        pbar.set_postfix({'loss': f"{loss.item():.4f}"})

    # Calculate metrics
    all_predictions = torch.cat(all_predictions, dim=0)
    all_labels = torch.cat(all_labels, dim=0)
    all_probabilities = torch.cat(all_probabilities, dim=0)

    metrics = calculate_metrics(all_predictions, all_labels, all_probabilities)
    metrics['loss'] = total_loss / len(dataloader)

    return metrics


# ====================================================================
# EARLY STOPPING
# ====================================================================

class EarlyStopping:
    """Early stopping to prevent overfitting"""

    def __init__(self, patience=5, min_delta=0.001, mode='max'):
        """
        Args:
            patience: Number of epochs to wait
            min_delta: Minimum change to qualify as improvement
            mode: 'max' for accuracy, 'min' for loss
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, score):
        if self.best_score is None:
            self.best_score = score
            return False

        if self.mode == 'max':
            improved = score > self.best_score + self.min_delta
        else:
            improved = score < self.best_score - self.min_delta

        if improved:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True

        return self.early_stop


# ====================================================================
# MAIN TRAINING LOOP
# ====================================================================

def train():
    """Main training function"""

    print("=" * 70)
    print("🏥 MIMIC-CXR Text-Only Model Training")
    print("=" * 70)

    # Setup
    set_seed(CONFIG['seed'])
    create_directories()

    # Save config
    config_path = Path(CONFIG['output_dir']) / 'config.json'
    save_config(CONFIG, config_path)
    print(f"\n💾 Config saved to: {config_path}")

    # Device
    device = torch.device(CONFIG['device'])
    print(f"\n🖥️  Using device: {device}")
    if device.type == 'cuda':
        print(f"   GPU: {torch.cuda.get_device_name(0)}")
        print(f"   Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

    # Load datasets
    print("\n📂 Loading datasets...")
    train_dataset = MIMICCXRTextDataset(
        f"{CONFIG['data_dir']}/train_full.csv",
        tokenizer_name=CONFIG['bert_model']
    )
    val_dataset = MIMICCXRTextDataset(
        f"{CONFIG['data_dir']}/val_full.csv",
        tokenizer_name=CONFIG['bert_model']
    )
    test_dataset = MIMICCXRTextDataset(
        f"{CONFIG['data_dir']}/test_full.csv",
        tokenizer_name=CONFIG['bert_model']
    )

    print(f"   Train: {len(train_dataset):,} samples")
    print(f"   Val:   {len(val_dataset):,} samples")
    print(f"   Test:  {len(test_dataset):,} samples")

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=CONFIG['batch_size'],
        shuffle=True,
        num_workers=CONFIG['num_workers'],
        pin_memory=True if device.type == 'cuda' else False
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=CONFIG['batch_size'],
        shuffle=False,
        num_workers=CONFIG['num_workers'],
        pin_memory=True if device.type == 'cuda' else False
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=CONFIG['batch_size'],
        shuffle=False,
        num_workers=CONFIG['num_workers'],
        pin_memory=True if device.type == 'cuda' else False
    )

    # Initialize model
    print("\n🔧 Initializing model...")
    model = BERTMultiLabelClassifier(
        num_labels=CONFIG['num_labels'],
        bert_model_name=CONFIG['bert_model'],
        hidden_dims=CONFIG['hidden_dims'],
        dropout_rate=CONFIG['dropout_rate'],
        freeze_bert_layers=CONFIG['freeze_bert_layers']
    )
    model = model.to(device)

    # Loss function
    print(f"\n📉 Loss function: {CONFIG['loss_function']}")
    criterion = get_loss_function(
        CONFIG['loss_function'],
        **CONFIG['loss_params'].get(CONFIG['loss_function'], {})
    )

    # Optimizer
    optimizer = AdamW(
        model.parameters(),
        lr=CONFIG['learning_rate'],
        weight_decay=CONFIG['weight_decay']
    )

    # Scheduler
    total_steps = len(train_loader) * CONFIG['num_epochs']
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=CONFIG['warmup_steps'],
        num_training_steps=total_steps
    )

    print(f"\n⚙️  Optimizer: AdamW (lr={CONFIG['learning_rate']})")
    print(f"   Scheduler: Linear with warmup ({CONFIG['warmup_steps']} steps)")
    print(f"   Total training steps: {total_steps:,}")

    # Early stopping
    early_stopping = EarlyStopping(
        patience=CONFIG['patience'],
        min_delta=CONFIG['min_delta'],
        mode='max'
    )

    # Training history
    history = {
        'train_loss': [],
        'train_acc': [],
        'train_emr': [],
        'val_loss': [],
        'val_acc': [],
        'val_emr': [],
        'learning_rate': []
    }

    best_val_acc = 0
    best_epoch = 0

    print("\n" + "=" * 70)
    print("🚀 Starting training...")
    print("=" * 70)

    start_time = time.time()

    # Training loop
    for epoch in range(1, CONFIG['num_epochs'] + 1):
        print(f"\n📅 Epoch {epoch}/{CONFIG['num_epochs']}")
        print("-" * 70)

        # Train
        train_metrics = train_epoch(
            model, train_loader, optimizer, scheduler, criterion, device, epoch
        )

        # Evaluate
        val_metrics = evaluate(model, val_loader, criterion, device, split="Val")

        # Print results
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

        # Save best model
        if val_metrics['accuracy'] > best_val_acc:
            best_val_acc = val_metrics['accuracy']
            best_epoch = epoch

            # Save model
            model_path = Path(CONFIG['output_dir']) / 'best_model.pt'
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_accuracy': val_metrics['accuracy'],
                'val_metrics': val_metrics,
                'config': CONFIG
            }, model_path)

            print(f"   💾 Best model saved! (Val Acc: {best_val_acc:.4f})")

        # Early stopping
        if early_stopping(val_metrics['accuracy']):
            print(f"\n⏹️  Early stopping triggered at epoch {epoch}")
            print(f"   No improvement for {CONFIG['patience']} epochs")
            break

    # Training complete
    elapsed_time = time.time() - start_time
    print("\n" + "=" * 70)
    print("✅ Training Complete!")
    print("=" * 70)
    print(f"   Total time: {elapsed_time / 60:.2f} minutes")
    print(f"   Best epoch: {best_epoch}")
    print(f"   Best val accuracy: {best_val_acc:.4f}")

    # Save history
    history_path = Path(CONFIG['output_dir']) / 'training_history.json'
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)
    print(f"   📊 History saved to: {history_path}")

    # Load best model for final evaluation
    print("\n🔍 Final evaluation on test set...")
    checkpoint = torch.load(Path(CONFIG['output_dir']) / 'best_model.pt')
    model.load_state_dict(checkpoint['model_state_dict'])

    test_metrics = evaluate(model, test_loader, criterion, device, split="Test")
    print_metrics(test_metrics, prefix="Test ")

    # Save test metrics
    test_metrics_path = Path(CONFIG['output_dir']) / 'test_metrics.json'
    with open(test_metrics_path, 'w') as f:
        # Convert numpy arrays to lists for JSON serialization
        test_metrics_serializable = {
            k: v.tolist() if isinstance(v, np.ndarray) else v
            for k, v in test_metrics.items()
        }
        json.dump(test_metrics_serializable, f, indent=2)
    print(f"\n💾 Test metrics saved to: {test_metrics_path}")

    print("\n" + "=" * 70)
    print("🎉 All done! Your model is ready for deployment!")
    print("=" * 70)


if __name__ == "__main__":
    train()