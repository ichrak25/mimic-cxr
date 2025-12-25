#!/usr/bin/env python3
"""
Hyperparameter Tuning with Optuna
=================================
Optimize model hyperparameters using Bayesian optimization
Based on the paper's approach (50 trials)
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
import optuna
from optuna.trial import TrialState
import pandas as pd
import numpy as np
from pathlib import Path
import json
import warnings

warnings.filterwarnings('ignore')

from bert_multilabel_model import BERTMultiLabelClassifier, get_loss_function
import sys
from pathlib import Path

# Ajouter le dossier processed au PYTHONPATH
sys.path.append(str(Path("mimic-cxr-multilabel/processed").resolve()))

from pytorch_dataset_loader import MIMICCXRTextDataset


# ====================================================================
# CONFIGURATION
# ====================================================================

CONFIG = {
    'data_dir': 'D:/SUPCOM/newTutore/mimic-cxr-multilabel/processed',
    'output_dir': 'D:/SUPCOM/newTutore/mimic-cxr-multilabel/optuna',
    'bert_model': 'bert-base-uncased',
    'num_labels': 14,
    'num_trials': 50,  # Like in the paper
    'num_epochs_per_trial': 5,  # Quick evaluation per trial
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
    'num_workers': 4,
    'seed': 42
}


# ====================================================================
# HYPERPARAMETER SEARCH SPACE
# ====================================================================

def get_hyperparameters(trial):
    """
    Define hyperparameter search space
    Based on paper's Table II
    """
    return {
        # Architecture
        'hidden1': trial.suggest_int('hidden1', 256, 512, step=32),
        'hidden2': trial.suggest_int('hidden2', 64, 448, step=32),
        'hidden3': trial.suggest_int('hidden3', 160, 416, step=32),

        # Regularization
        'dropout_rate': trial.suggest_float('dropout_rate', 0.1, 0.5),
        'freeze_bert_layers': trial.suggest_int('freeze_bert_layers', 0, 8),

        # Training
        'batch_size': trial.suggest_categorical('batch_size', [2, 4, 8]),
        'learning_rate': trial.suggest_float('learning_rate', 1e-5, 1e-4, log=True),
        'weight_decay': trial.suggest_float('weight_decay', 0.0, 0.1),

        # Loss function
        'loss_function': trial.suggest_categorical('loss_function',
                                                   ['bce', 'focal', 'dice', 'asymmetric']),

        # Loss-specific parameters
        'focal_alpha': trial.suggest_float('focal_alpha', 0.1, 0.5) if 'focal' else 0.25,
        'focal_gamma': trial.suggest_float('focal_gamma', 1.0, 3.0) if 'focal' else 2.0,
    }


# ====================================================================
# OBJECTIVE FUNCTION
# ====================================================================

def objective(trial):
    """
    Optuna objective function
    Returns validation accuracy to maximize
    """

    # Get hyperparameters
    params = get_hyperparameters(trial)

    # Device
    device = torch.device(CONFIG['device'])

    # Load datasets
    train_dataset = MIMICCXRTextDataset(
        f"{CONFIG['data_dir']}/train_full.csv",
        tokenizer_name=CONFIG['bert_model']
    )
    val_dataset = MIMICCXRTextDataset(
        f"{CONFIG['data_dir']}/val_full.csv",
        tokenizer_name=CONFIG['bert_model']
    )

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=params['batch_size'],
        shuffle=True,
        num_workers=CONFIG['num_workers']
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=params['batch_size'],
        shuffle=False,
        num_workers=CONFIG['num_workers']
    )

    # Initialize model
    model = BERTMultiLabelClassifier(
        num_labels=CONFIG['num_labels'],
        bert_model_name=CONFIG['bert_model'],
        hidden_dims=[params['hidden1'], params['hidden2'], params['hidden3']],
        dropout_rate=params['dropout_rate'],
        freeze_bert_layers=params['freeze_bert_layers']
    )
    model = model.to(device)

    # Loss function
    loss_params = {}
    if params['loss_function'] == 'focal':
        loss_params = {
            'alpha': params['focal_alpha'],
            'gamma': params['focal_gamma']
        }

    criterion = get_loss_function(params['loss_function'], **loss_params)

    # Optimizer
    optimizer = AdamW(
        model.parameters(),
        lr=params['learning_rate'],
        weight_decay=params['weight_decay']
    )

    # Training loop
    best_val_acc = 0

    for epoch in range(CONFIG['num_epochs_per_trial']):
        # Train
        model.train()
        for batch in train_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)

            optimizer.zero_grad()
            logits = model(input_ids, attention_mask)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

        # Validate
        model.eval()
        all_predictions = []
        all_labels = []

        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['labels'].to(device)

                logits = model(input_ids, attention_mask)
                probabilities = torch.sigmoid(logits)
                predictions = (probabilities > 0.5).float()

                all_predictions.append(predictions.cpu())
                all_labels.append(labels.cpu())

        # Calculate accuracy
        all_predictions = torch.cat(all_predictions, dim=0).numpy()
        all_labels = torch.cat(all_labels, dim=0).numpy()

        accuracy = (all_predictions == all_labels).mean()

        if accuracy > best_val_acc:
            best_val_acc = accuracy

        # Report intermediate value for pruning
        trial.report(accuracy, epoch)

        # Handle pruning based on intermediate value
        if trial.should_prune():
            raise optuna.TrialPruned()

    return best_val_acc


# ====================================================================
# MAIN EXECUTION
# ====================================================================

def main():
    print("=" * 70)
    print("🔍 Hyperparameter Tuning with Optuna")
    print("=" * 70)

    # Create output directory
    Path(CONFIG['output_dir']).mkdir(parents=True, exist_ok=True)

    # Create study
    study = optuna.create_study(
        direction='maximize',
        study_name='mimic_cxr_text_model',
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=2)
    )

    print(f"\n📊 Configuration:")
    print(f"   Trials: {CONFIG['num_trials']}")
    print(f"   Epochs per trial: {CONFIG['num_epochs_per_trial']}")
    print(f"   Device: {CONFIG['device']}")

    print("\n🚀 Starting optimization...")
    print("   This may take several hours...")
    print("=" * 70)

    # Optimize
    study.optimize(
        objective,
        n_trials=CONFIG['num_trials'],
        show_progress_bar=True
    )

    # Results
    print("\n" + "=" * 70)
    print("✅ Optimization Complete!")
    print("=" * 70)

    # Best trial
    best_trial = study.best_trial
    print(f"\n🏆 Best Trial:")
    print(f"   Trial number: {best_trial.number}")
    print(f"   Validation Accuracy: {best_trial.value:.4f}")

    print(f"\n📊 Best Hyperparameters:")
    for key, value in best_trial.params.items():
        print(f"   {key}: {value}")

    # Save results
    results = {
        'best_trial_number': best_trial.number,
        'best_value': best_trial.value,
        'best_params': best_trial.params,
        'n_trials': len(study.trials),
        'trials': []
    }

    for trial in study.trials:
        if trial.state == TrialState.COMPLETE:
            results['trials'].append({
                'number': trial.number,
                'value': trial.value,
                'params': trial.params
            })

    results_path = Path(CONFIG['output_dir']) / 'optuna_results.json'
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n💾 Results saved to: {results_path}")

    # Statistics
    print(f"\n📈 Statistics:")
    print(f"   Completed trials: {len([t for t in study.trials if t.state == TrialState.COMPLETE])}")
    print(f"   Pruned trials: {len([t for t in study.trials if t.state == TrialState.PRUNED])}")
    print(f"   Failed trials: {len([t for t in study.trials if t.state == TrialState.FAIL])}")

    # Create comparison table (like paper's Table II)
    print("\n📊 Top 5 Trials Comparison:")
    print("=" * 70)

    sorted_trials = sorted(
        [t for t in study.trials if t.state == TrialState.COMPLETE],
        key=lambda t: t.value,
        reverse=True
    )[:5]

    comparison_data = []
    for trial in sorted_trials:
        comparison_data.append({
            'Trial': trial.number,
            'Accuracy': f"{trial.value:.4f}",
            'Loss': trial.params['loss_function'],
            'Hidden1': trial.params['hidden1'],
            'Hidden2': trial.params['hidden2'],
            'Hidden3': trial.params['hidden3'],
            'Batch': trial.params['batch_size'],
            'LR': f"{trial.params['learning_rate']:.6f}"
        })

    df = pd.DataFrame(comparison_data)
    print(df.to_string(index=False))

    # Save comparison table
    comparison_path = Path(CONFIG['output_dir']) / 'top_trials_comparison.csv'
    df.to_csv(comparison_path, index=False)
    print(f"\n💾 Comparison table saved to: {comparison_path}")

    print("\n" + "=" * 70)
    print("🎉 Use the best hyperparameters in your training config!")
    print("=" * 70)


if __name__ == "__main__":
    main()