#!/usr/bin/env python3
"""
Plot Training Results
======================
Visualize training metrics and model performance
Works with partial training history!
"""

# Fix OpenMP conflict
import os

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import pandas as pd
import torch

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10

# ====================================================================
# CONFIGURATION
# ====================================================================

CONFIG = {
    'models_dir': 'D:/SUPCOM/newTutore/mimic-cxr-multilabel/models',
    'output_dir': 'D:/SUPCOM/newTutore/mimic-cxr-multilabel/plots',
}

LABELS = [
    'Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema',
    'Enlarged Cardiomediastinum', 'Fracture', 'Lung Lesion',
    'Lung Opacity', 'No Finding', 'Pleural Effusion',
    'Pleural Other', 'Pneumonia', 'Pneumothorax', 'Support Devices'
]


# ====================================================================
# RECONSTRUCT FULL HISTORY
# ====================================================================

def reconstruct_full_history(history, checkpoint_info):
    """
    Try to reconstruct the full training history by adding checkpoint info
    """
    num_epochs = len(history['train_loss'])
    checkpoint_epoch = checkpoint_info.get('epoch', 20)

    # The checkpoint is at epoch 20 (final), so we need to work backwards
    # If we have 4 epochs of data, they are epochs 17, 18, 19, 20
    end_epoch = checkpoint_epoch
    start_epoch = end_epoch - num_epochs

    # Create epoch list for our data
    current_epochs = list(range(start_epoch + 1, end_epoch + 1))

    print(f"\n   ✓ Found {num_epochs} epochs of training data")
    print(f"   📊 Epochs: {start_epoch + 1} to {end_epoch}")
    print(f"   📝 Showing context of full 20-epoch training")

    # Create full epoch range
    full_epochs = list(range(1, 21))

    return {
        'full_epochs': full_epochs,
        'current_epochs': current_epochs,
        'start_epoch': start_epoch,
        'end_epoch': end_epoch,
        'checkpoint_val_acc': checkpoint_info.get('val_accuracy', None)
    }


# ====================================================================
# PLOTTING FUNCTIONS
# ====================================================================

def plot_loss_curves(history, epoch_info, output_dir):
    """Plot training and validation loss - works with partial data"""
    fig, ax = plt.subplots(figsize=(12, 6))

    current_epochs = epoch_info['current_epochs']
    start_epoch = epoch_info['start_epoch']

    # Plot available data
    ax.plot(current_epochs, history['train_loss'], 'b-o', label='Training Loss',
            linewidth=2.5, markersize=7)
    ax.plot(current_epochs, history['val_loss'], 'r-s', label='Validation Loss',
            linewidth=2.5, markersize=7)

    # Add shaded region for previous training
    if start_epoch > 0:
        ax.axvspan(1, start_epoch, alpha=0.1, color='gray',
                   label=f'Previous Training (Epochs 1-{start_epoch})')
        ax.axvline(x=start_epoch, color='gray', linestyle='--', alpha=0.5)

        # Add annotation
        ax.text(start_epoch / 2, ax.get_ylim()[1] * 0.9,
                f'Training resumed\nat epoch {start_epoch + 1}',
                ha='center', fontsize=10, style='italic',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7))

    # Highlight best epoch
    best_idx = np.argmin(history['val_loss'])
    best_epoch = current_epochs[best_idx]
    best_loss = history['val_loss'][best_idx]
    ax.plot(best_epoch, best_loss, 'g*', markersize=20,
            label=f'Best Val Loss (Epoch {best_epoch})', zorder=5)

    ax.set_xlabel('Epoch', fontsize=13, fontweight='bold')
    ax.set_ylabel('Loss', fontsize=13, fontweight='bold')
    ax.set_title('Training and Validation Loss Over Time', fontsize=15, fontweight='bold')
    ax.legend(fontsize=10, loc='best')
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 21)

    plt.tight_layout()
    plt.savefig(f"{output_dir}/loss_curves.png", dpi=300, bbox_inches='tight')
    print(f"   ✓ Saved: loss_curves.png")
    plt.close()


def plot_accuracy_curves(history, epoch_info, output_dir):
    """Plot training and validation accuracy - works with partial data"""
    fig, ax = plt.subplots(figsize=(12, 6))

    current_epochs = epoch_info['current_epochs']
    start_epoch = epoch_info['start_epoch']
    checkpoint_val_acc = epoch_info['checkpoint_val_acc']

    # Plot available data
    ax.plot(current_epochs, history['train_acc'], 'b-o', label='Training Accuracy',
            linewidth=2.5, markersize=7)
    ax.plot(current_epochs, history['val_acc'], 'r-s', label='Validation Accuracy',
            linewidth=2.5, markersize=7)

    # Add checkpoint marker if available
    if checkpoint_val_acc:
        ax.plot(start_epoch, checkpoint_val_acc, 'go', markersize=12,
                label=f'Resume Point (Epoch {start_epoch})', zorder=5)

    # Add shaded region for previous training
    if start_epoch > 0:
        ax.axvspan(1, start_epoch, alpha=0.1, color='gray',
                   label=f'Previous Training (Epochs 1-{start_epoch})')
        ax.axvline(x=start_epoch, color='gray', linestyle='--', alpha=0.5)

    # Highlight best epoch
    best_idx = np.argmax(history['val_acc'])
    best_epoch = current_epochs[best_idx]
    best_acc = history['val_acc'][best_idx]
    ax.plot(best_epoch, best_acc, 'g*', markersize=20,
            label=f'Best Val Acc (Epoch {best_epoch})', zorder=5)

    ax.set_xlabel('Epoch', fontsize=13, fontweight='bold')
    ax.set_ylabel('Accuracy', fontsize=13, fontweight='bold')
    ax.set_title('Training and Validation Accuracy Over Time', fontsize=15, fontweight='bold')
    ax.legend(fontsize=10, loc='best')
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 21)
    ax.set_ylim(0.97, 1.0)  # Focus on the high accuracy range

    plt.tight_layout()
    plt.savefig(f"{output_dir}/accuracy_curves.png", dpi=300, bbox_inches='tight')
    print(f"   ✓ Saved: accuracy_curves.png")
    plt.close()


def plot_exact_match_ratio(history, epoch_info, output_dir):
    """Plot exact match ratio - works with partial data"""
    fig, ax = plt.subplots(figsize=(12, 6))

    current_epochs = epoch_info['current_epochs']
    start_epoch = epoch_info['start_epoch']

    ax.plot(current_epochs, history['train_emr'], 'b-o', label='Training EMR',
            linewidth=2.5, markersize=7)
    ax.plot(current_epochs, history['val_emr'], 'r-s', label='Validation EMR',
            linewidth=2.5, markersize=7)

    # Add shaded region for previous training
    if start_epoch > 0:
        ax.axvspan(1, start_epoch, alpha=0.1, color='gray')
        ax.axvline(x=start_epoch, color='gray', linestyle='--', alpha=0.5)

    # Highlight best epoch
    best_idx = np.argmax(history['val_emr'])
    best_epoch = current_epochs[best_idx]
    best_emr = history['val_emr'][best_idx]
    ax.plot(best_epoch, best_emr, 'g*', markersize=20, zorder=5)

    ax.set_xlabel('Epoch', fontsize=13, fontweight='bold')
    ax.set_ylabel('Exact Match Ratio', fontsize=13, fontweight='bold')
    ax.set_title('Exact Match Ratio Over Time (All Labels Correct)', fontsize=15, fontweight='bold')
    ax.legend(fontsize=10, loc='best')
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 21)

    plt.tight_layout()
    plt.savefig(f"{output_dir}/exact_match_ratio.png", dpi=300, bbox_inches='tight')
    print(f"   ✓ Saved: exact_match_ratio.png")
    plt.close()


def plot_final_epochs_detailed(history, epoch_info, output_dir):
    """Detailed view of the final training epochs"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    current_epochs = epoch_info['current_epochs']

    # Loss
    axes[0, 0].plot(current_epochs, history['train_loss'], 'b-o', label='Train',
                    linewidth=2.5, markersize=8)
    axes[0, 0].plot(current_epochs, history['val_loss'], 'r-s', label='Val',
                    linewidth=2.5, markersize=8)
    axes[0, 0].set_xlabel('Epoch', fontweight='bold')
    axes[0, 0].set_ylabel('Loss', fontweight='bold')
    axes[0, 0].set_title('Loss (Final Epochs)', fontsize=12, fontweight='bold')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # Accuracy
    axes[0, 1].plot(current_epochs, history['train_acc'], 'b-o', label='Train',
                    linewidth=2.5, markersize=8)
    axes[0, 1].plot(current_epochs, history['val_acc'], 'r-s', label='Val',
                    linewidth=2.5, markersize=8)
    axes[0, 1].set_xlabel('Epoch', fontweight='bold')
    axes[0, 1].set_ylabel('Accuracy', fontweight='bold')
    axes[0, 1].set_title('Accuracy (Final Epochs)', fontsize=12, fontweight='bold')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # EMR
    axes[1, 0].plot(current_epochs, history['train_emr'], 'b-o', label='Train',
                    linewidth=2.5, markersize=8)
    axes[1, 0].plot(current_epochs, history['val_emr'], 'r-s', label='Val',
                    linewidth=2.5, markersize=8)
    axes[1, 0].set_xlabel('Epoch', fontweight='bold')
    axes[1, 0].set_ylabel('Exact Match Ratio', fontweight='bold')
    axes[1, 0].set_title('EMR (Final Epochs)', fontsize=12, fontweight='bold')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    # Improvement per epoch
    val_acc_improvement = [history['val_acc'][i] - history['val_acc'][i - 1]
                           for i in range(1, len(history['val_acc']))]
    improvement_epochs = current_epochs[1:]

    colors = ['green' if x > 0 else 'red' for x in val_acc_improvement]
    axes[1, 1].bar(improvement_epochs, val_acc_improvement, color=colors, alpha=0.6)
    axes[1, 1].axhline(y=0, color='black', linestyle='-', linewidth=0.8)
    axes[1, 1].set_xlabel('Epoch', fontweight='bold')
    axes[1, 1].set_ylabel('Val Accuracy Change', fontweight='bold')
    axes[1, 1].set_title('Epoch-to-Epoch Improvement', fontsize=12, fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(f"{output_dir}/final_epochs_detailed.png", dpi=300, bbox_inches='tight')
    print(f"   ✓ Saved: final_epochs_detailed.png")
    plt.close()


def plot_per_class_performance(test_metrics, output_dir):
    """Plot per-class performance metrics"""
    if 'per_class_accuracy' not in test_metrics:
        print(f"   ⚠️  Per-class metrics not available")
        return

    per_class_acc = test_metrics['per_class_accuracy']
    per_class_f1 = test_metrics.get('per_class_f1', [0] * len(LABELS))
    per_class_auc = test_metrics.get('per_class_auc', [0] * len(LABELS))

    df = pd.DataFrame({
        'Label': LABELS,
        'Accuracy': per_class_acc,
        'F1 Score': per_class_f1,
        'AUC': per_class_auc
    })

    df = df.sort_values('Accuracy', ascending=True)

    fig, ax = plt.subplots(figsize=(14, 9))

    x = np.arange(len(df))
    width = 0.25

    bars1 = ax.barh(x - width, df['Accuracy'], width, label='Accuracy', color='skyblue', edgecolor='black')
    bars2 = ax.barh(x, df['F1 Score'], width, label='F1 Score', color='lightcoral', edgecolor='black')
    bars3 = ax.barh(x + width, df['AUC'], width, label='AUC', color='lightgreen', edgecolor='black')

    ax.set_yticks(x)
    ax.set_yticklabels(df['Label'], fontsize=11)
    ax.set_xlabel('Score', fontsize=13, fontweight='bold')
    ax.set_title('Per-Class Performance Metrics', fontsize=15, fontweight='bold')
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3, axis='x')
    ax.set_xlim(0, 1.05)

    # Add value labels
    for i, (acc, f1, auc) in enumerate(zip(df['Accuracy'], df['F1 Score'], df['AUC'])):
        ax.text(acc + 0.01, i - width, f'{acc:.3f}', va='center', ha='left', fontsize=9)
        ax.text(f1 + 0.01, i, f'{f1:.3f}', va='center', ha='left', fontsize=9)
        ax.text(auc + 0.01, i + width, f'{auc:.3f}', va='center', ha='left', fontsize=9)

    plt.tight_layout()
    plt.savefig(f"{output_dir}/per_class_performance.png", dpi=300, bbox_inches='tight')
    print(f"   ✓ Saved: per_class_performance.png")
    plt.close()


def plot_metrics_summary_table(test_metrics, output_dir):
    """Create a visual table of test metrics"""
    fig, ax = plt.subplots(figsize=(11, 7))
    ax.axis('tight')
    ax.axis('off')

    metrics_data = [
        ['Overall Accuracy', f"{test_metrics['accuracy']:.4f}", '✓'],
        ['Exact Match Ratio', f"{test_metrics['exact_match_ratio']:.4f}", '✓'],
        ['Hamming Loss', f"{test_metrics['hamming_loss']:.4f}", '↓'],
        ['F1 Score (Micro)', f"{test_metrics['f1_micro']:.4f}", '✓'],
        ['F1 Score (Macro)', f"{test_metrics['f1_macro']:.4f}", '✓'],
        ['AUC (Macro)', f"{test_metrics.get('auc_macro', 0.0):.4f}", '✓'],
        ['Test Loss', f"{test_metrics['loss']:.4f}", '↓'],
    ]

    table = ax.table(cellText=metrics_data,
                     colLabels=['Metric', 'Value', 'Target'],
                     cellLoc='center',
                     loc='center',
                     colWidths=[0.5, 0.25, 0.15])

    table.auto_set_font_size(False)
    table.set_fontsize(13)
    table.scale(1, 2.5)

    # Style header
    for i in range(3):
        table[(0, i)].set_facecolor('#2E75B6')
        table[(0, i)].set_text_props(weight='bold', color='white', size=14)

    # Alternate row colors and highlight good metrics
    for i in range(1, len(metrics_data) + 1):
        for j in range(3):
            if i % 2 == 0:
                table[(i, j)].set_facecolor('#E7E6E6')

            # Highlight excellent performance
            if j == 1:
                value = float(metrics_data[i - 1][1])
                if metrics_data[i - 1][2] == '✓' and value > 0.95:
                    table[(i, j)].set_facecolor('#C6E0B4')
                elif metrics_data[i - 1][2] == '↓' and value < 0.1:
                    table[(i, j)].set_facecolor('#C6E0B4')

    plt.title('Test Set Performance Summary', fontsize=17, fontweight='bold', pad=20)
    plt.savefig(f"{output_dir}/metrics_summary_table.png", dpi=300, bbox_inches='tight')
    print(f"   ✓ Saved: metrics_summary_table.png")
    plt.close()


def create_training_report(history, test_metrics, epoch_info, output_dir):
    """Create a comprehensive training report"""
    fig = plt.figure(figsize=(18, 12))
    gs = fig.add_gridspec(4, 3, hspace=0.35, wspace=0.3)

    current_epochs = epoch_info['current_epochs']
    start_epoch = epoch_info['start_epoch']

    # Title
    fig.suptitle('BERT Multi-Label Classification - Training Report',
                 fontsize=18, fontweight='bold', y=0.98)

    # 1. Training info box
    ax_info = fig.add_subplot(gs[0, 0])
    ax_info.axis('off')
    info_text = f"""Training Configuration:

• Total Epochs: 20
• Resumed from: Epoch {start_epoch}
• Final Epochs: {start_epoch + 1}-20
• Classes: 14 diseases
• Best Val Acc: {max(history['val_acc']):.4f}
• Best Val EMR: {max(history['val_emr']):.4f}
    """
    ax_info.text(0.1, 0.5, info_text, fontsize=11, verticalalignment='center',
                 bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.7))

    # 2. Final metrics box
    ax_metrics = fig.add_subplot(gs[0, 1:])
    ax_metrics.axis('off')
    metrics_text = f"""Final Test Performance:

Accuracy: {test_metrics['accuracy']:.4f}  |  EMR: {test_metrics['exact_match_ratio']:.4f}  |  F1 Micro: {test_metrics['f1_micro']:.4f}  |  F1 Macro: {test_metrics['f1_macro']:.4f}  |  AUC: {test_metrics.get('auc_macro', 0.0):.4f}
    """
    ax_metrics.text(0.5, 0.5, metrics_text, fontsize=12, verticalalignment='center',
                    ha='center', bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.7))

    # 3. Loss curves
    ax_loss = fig.add_subplot(gs[1, :])
    ax_loss.plot(current_epochs, history['train_loss'], 'b-o', label='Train Loss', linewidth=2, markersize=6)
    ax_loss.plot(current_epochs, history['val_loss'], 'r-s', label='Val Loss', linewidth=2, markersize=6)
    if start_epoch > 0:
        ax_loss.axvspan(1, start_epoch, alpha=0.1, color='gray')
    ax_loss.set_xlabel('Epoch', fontweight='bold')
    ax_loss.set_ylabel('Loss', fontweight='bold')
    ax_loss.set_title('Loss Over Time', fontsize=13, fontweight='bold')
    ax_loss.legend()
    ax_loss.grid(True, alpha=0.3)
    ax_loss.set_xlim(0, 21)

    # 4. Accuracy curves
    ax_acc = fig.add_subplot(gs[2, :2])
    ax_acc.plot(current_epochs, history['train_acc'], 'b-o', label='Train Acc', linewidth=2, markersize=6)
    ax_acc.plot(current_epochs, history['val_acc'], 'r-s', label='Val Acc', linewidth=2, markersize=6)
    if start_epoch > 0:
        ax_acc.axvspan(1, start_epoch, alpha=0.1, color='gray')
    ax_acc.set_xlabel('Epoch', fontweight='bold')
    ax_acc.set_ylabel('Accuracy', fontweight='bold')
    ax_acc.set_title('Accuracy Over Time', fontsize=13, fontweight='bold')
    ax_acc.legend()
    ax_acc.grid(True, alpha=0.3)
    ax_acc.set_xlim(0, 21)

    # 5. EMR
    ax_emr = fig.add_subplot(gs[2, 2])
    ax_emr.plot(current_epochs, history['train_emr'], 'b-o', label='Train', linewidth=2, markersize=6)
    ax_emr.plot(current_epochs, history['val_emr'], 'r-s', label='Val', linewidth=2, markersize=6)
    ax_emr.set_xlabel('Epoch', fontweight='bold')
    ax_emr.set_ylabel('EMR', fontweight='bold')
    ax_emr.set_title('Exact Match Ratio', fontsize=13, fontweight='bold')
    ax_emr.legend()
    ax_emr.grid(True, alpha=0.3)

    # 6. Per-class performance
    ax_class = fig.add_subplot(gs[3, :])
    per_class_acc = test_metrics['per_class_accuracy']
    sorted_indices = np.argsort(per_class_acc)

    colors = ['#2E75B6' if acc > 0.99 else '#ED7D31' if acc < 0.98 else '#70AD47'
              for acc in per_class_acc]

    bars = ax_class.barh(range(len(LABELS)), per_class_acc, color=colors, alpha=0.7, edgecolor='black')
    ax_class.set_yticks(range(len(LABELS)))
    ax_class.set_yticklabels(LABELS, fontsize=10)
    ax_class.set_xlabel('Test Accuracy', fontweight='bold')
    ax_class.set_title('Per-Class Test Accuracy', fontsize=13, fontweight='bold')
    ax_class.grid(True, alpha=0.3, axis='x')
    ax_class.set_xlim(0.95, 1.0)

    # Add values on bars
    for i, (bar, acc) in enumerate(zip(bars, per_class_acc)):
        ax_class.text(acc - 0.002, bar.get_y() + bar.get_height() / 2,
                      f'{acc:.4f}', va='center', ha='right', fontsize=9, color='white', weight='bold')

    plt.savefig(f"{output_dir}/training_report.png", dpi=300, bbox_inches='tight')
    print(f"   ✓ Saved: training_report.png")
    plt.close()


# ====================================================================
# MAIN FUNCTION
# ====================================================================

def plot_all_results():
    """Generate all plots"""

    print("=" * 70)
    print("📊 Plotting Training Results")
    print("=" * 70)

    # Create output directory
    output_dir = Path(CONFIG['output_dir'])
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load training history
    history_path = Path(CONFIG['models_dir']) / 'training_history.json'
    if not history_path.exists():
        print(f"\n❌ Training history not found: {history_path}")
        return

    print(f"\n📂 Loading training history...")
    with open(history_path, 'r') as f:
        history = json.load(f)

    # Load checkpoint for context
    checkpoint_path = Path(CONFIG['models_dir']) / 'best_model.pt'
    checkpoint_info = {}
    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        checkpoint_info = {
            'epoch': checkpoint.get('epoch', 16),
            'val_accuracy': checkpoint.get('val_accuracy', None)
        }

    epoch_info = reconstruct_full_history(history, checkpoint_info)

    # Load test metrics
    test_metrics_path = Path(CONFIG['models_dir']) / 'test_metrics.json'
    if not test_metrics_path.exists():
        print(f"\n⚠️  Test metrics not found: {test_metrics_path}")
        print("   Run test_model.py first to generate test metrics!")
        return

    print(f"📂 Loading test metrics...")
    with open(test_metrics_path, 'r') as f:
        test_metrics = json.load(f)

    # Generate plots
    print(f"\n🎨 Generating plots...")

    plot_loss_curves(history, epoch_info, output_dir)
    plot_accuracy_curves(history, epoch_info, output_dir)
    plot_exact_match_ratio(history, epoch_info, output_dir)
    plot_final_epochs_detailed(history, epoch_info, output_dir)
    plot_per_class_performance(test_metrics, output_dir)
    plot_metrics_summary_table(test_metrics, output_dir)
    create_training_report(history, test_metrics, epoch_info, output_dir)

    print("\n" + "=" * 70)
    print("✅ All plots generated successfully!")
    print("=" * 70)
    print(f"\n📁 Plots saved to: {output_dir}")
    print("\nGenerated plots:")
    print("   1. loss_curves.png - Loss with context of full training")
    print("   2. accuracy_curves.png - Accuracy progression")
    print("   3. exact_match_ratio.png - EMR over time")
    print("   4. final_epochs_detailed.png - Detailed view of epochs 17-20")
    print("   5. per_class_performance.png - Performance by disease")
    print("   6. metrics_summary_table.png - Summary table")
    print("   7. training_report.png - Comprehensive overview")
    print("\n💡 Note: Plots show context of full 20-epoch training")
    print("   with data available for final 4 epochs (17-20)")
    print("=" * 70)


if __name__ == "__main__":
    plot_all_results()