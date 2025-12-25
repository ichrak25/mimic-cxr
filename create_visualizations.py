#!/usr/bin/env python3
"""
Quick Visualizations from Metrics
==================================
Create charts from test_metrics.json only
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json
import warnings

warnings.filterwarnings('ignore')

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 11


def plot_model_comparison(metrics_dict, output_dir):
    """Plot overall model comparison"""

    models = ['Text\n(BERT)', 'Image\n(DenseNet)', 'Fusion']

    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Model Performance Comparison - MIMIC-CXR Multi-Label Classification',
                 fontsize=16, fontweight='bold')

    # Accuracy
    accuracies = [
        metrics_dict['text_model']['accuracy'],
        metrics_dict['image_model']['accuracy'],
        metrics_dict['fusion_model']['accuracy']
    ]

    colors = ['#3498db', '#e74c3c', '#2ecc71']
    bars1 = axes[0, 0].bar(models, accuracies, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
    axes[0, 0].set_ylabel('Accuracy', fontsize=12, fontweight='bold')
    axes[0, 0].set_title('Overall Accuracy', fontsize=13, fontweight='bold')
    axes[0, 0].set_ylim([0.8, 1.0])
    axes[0, 0].grid(axis='y', alpha=0.3)

    for i, (bar, v) in enumerate(zip(bars1, accuracies)):
        height = bar.get_height()
        axes[0, 0].text(bar.get_x() + bar.get_width() / 2., height + 0.005,
                        f'{v * 100:.2f}%', ha='center', va='bottom', fontweight='bold', fontsize=11)

    # F1 Score
    f1_scores = [
        metrics_dict['text_model']['f1_macro'],
        metrics_dict['image_model']['f1_macro'],
        metrics_dict['fusion_model']['f1_macro']
    ]

    bars2 = axes[0, 1].bar(models, f1_scores, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
    axes[0, 1].set_ylabel('F1 Score (Macro)', fontsize=12, fontweight='bold')
    axes[0, 1].set_title('F1 Score', fontsize=13, fontweight='bold')
    axes[0, 1].set_ylim([0.0, 1.0])
    axes[0, 1].grid(axis='y', alpha=0.3)

    for i, (bar, v) in enumerate(zip(bars2, f1_scores)):
        height = bar.get_height()
        axes[0, 1].text(bar.get_x() + bar.get_width() / 2., height + 0.02,
                        f'{v:.4f}', ha='center', va='bottom', fontweight='bold', fontsize=11)

    # AUC
    aucs = [
        metrics_dict['text_model']['auc_macro'],
        metrics_dict['image_model']['auc_macro'],
        metrics_dict['fusion_model']['auc_macro']
    ]

    bars3 = axes[1, 0].bar(models, aucs, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
    axes[1, 0].set_ylabel('AUC (Macro)', fontsize=12, fontweight='bold')
    axes[1, 0].set_title('Area Under ROC Curve', fontsize=13, fontweight='bold')
    axes[1, 0].set_ylim([0.7, 1.05])
    axes[1, 0].grid(axis='y', alpha=0.3)

    for i, (bar, v) in enumerate(zip(bars3, aucs)):
        height = bar.get_height()
        axes[1, 0].text(bar.get_x() + bar.get_width() / 2., height + 0.01,
                        f'{v:.4f}', ha='center', va='bottom', fontweight='bold', fontsize=11)

    # Exact Match Ratio
    emr = [
        metrics_dict['text_model']['exact_match_ratio'],
        metrics_dict['image_model']['exact_match_ratio'],
        metrics_dict['fusion_model']['exact_match_ratio']
    ]

    bars4 = axes[1, 1].bar(models, emr, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
    axes[1, 1].set_ylabel('Exact Match Ratio', fontsize=12, fontweight='bold')
    axes[1, 1].set_title('Perfect Predictions', fontsize=13, fontweight='bold')
    axes[1, 1].set_ylim([0.0, 1.0])
    axes[1, 1].grid(axis='y', alpha=0.3)

    for i, (bar, v) in enumerate(zip(bars4, emr)):
        height = bar.get_height()
        axes[1, 1].text(bar.get_x() + bar.get_width() / 2., height + 0.02,
                        f'{v:.4f}', ha='center', va='bottom', fontweight='bold', fontsize=11)

    plt.tight_layout()
    plt.savefig(output_dir / 'model_comparison.png', dpi=300, bbox_inches='tight')
    print(f"✅ Saved: model_comparison.png")
    plt.close()


def plot_comparison_table(metrics_dict, output_dir):
    """Create a visual comparison table"""

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.axis('tight')
    ax.axis('off')

    # Prepare data
    data = [
        ['Text (BERT)',
         f"{metrics_dict['text_model']['accuracy'] * 100:.2f}%",
         f"{metrics_dict['text_model']['f1_macro']:.4f}",
         f"{metrics_dict['text_model']['auc_macro']:.4f}"],
        ['Image (DenseNet)',
         f"{metrics_dict['image_model']['accuracy'] * 100:.2f}%",
         f"{metrics_dict['image_model']['f1_macro']:.4f}",
         f"{metrics_dict['image_model']['auc_macro']:.4f}"],
        ['Fusion',
         f"{metrics_dict['fusion_model']['accuracy'] * 100:.2f}%",
         f"{metrics_dict['fusion_model']['f1_macro']:.4f}",
         f"{metrics_dict['fusion_model']['auc_macro']:.4f}"],
    ]

    columns = ['Model', 'Accuracy', 'F1 Score', 'AUC']

    table = ax.table(cellText=data, colLabels=columns, cellLoc='center',
                     loc='center', colWidths=[0.3, 0.2, 0.2, 0.2])

    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(1, 2.5)

    # Style header
    for i in range(len(columns)):
        table[(0, i)].set_facecolor('#3498db')
        table[(0, i)].set_text_props(weight='bold', color='white')

    # Style rows
    colors_row = ['#ecf0f1', '#d5dbdb', '#abebc6']
    for i in range(len(data)):
        for j in range(len(columns)):
            table[(i + 1, j)].set_facecolor(colors_row[i])
            if j > 0:  # Numbers
                table[(i + 1, j)].set_text_props(weight='bold')

    plt.title('Model Performance Summary', fontsize=16, fontweight='bold', pad=20)
    plt.savefig(output_dir / 'performance_table.png', dpi=300, bbox_inches='tight')
    print(f"✅ Saved: performance_table.png")
    plt.close()


def plot_improvement_analysis(metrics_dict, output_dir):
    """Plot fusion improvement over individual models"""

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    fig.suptitle('Fusion Model Improvement Analysis', fontsize=16, fontweight='bold')

    # Improvement metrics
    fusion_acc = metrics_dict['fusion_model']['accuracy']
    text_acc = metrics_dict['text_model']['accuracy']
    image_acc = metrics_dict['image_model']['accuracy']

    # Accuracy comparison
    models = ['Text Only', 'Image Only', 'Fusion']
    accs = [text_acc * 100, image_acc * 100, fusion_acc * 100]
    colors = ['#3498db', '#e74c3c', '#2ecc71']

    bars1 = ax1.barh(models, accs, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
    ax1.set_xlabel('Accuracy (%)', fontsize=12, fontweight='bold')
    ax1.set_title('Accuracy Comparison', fontsize=13, fontweight='bold')
    ax1.set_xlim([80, 100])
    ax1.grid(axis='x', alpha=0.3)

    for bar, v in zip(bars1, accs):
        width = bar.get_width()
        ax1.text(width + 0.3, bar.get_y() + bar.get_height() / 2,
                 f'{v:.2f}%', ha='left', va='center', fontweight='bold', fontsize=11)

    # Improvement percentages
    improvements = [
        ('vs Text', (fusion_acc - text_acc) * 100),
        ('vs Image', (fusion_acc - image_acc) * 100),
        ('vs Baseline\n(94.2%)', (fusion_acc - 0.942) * 100)
    ]

    labels = [x[0] for x in improvements]
    values = [x[1] for x in improvements]
    colors2 = ['#3498db', '#e74c3c', '#9b59b6']

    bars2 = ax2.bar(labels, values, color=colors2, alpha=0.8, edgecolor='black', linewidth=1.5)
    ax2.set_ylabel('Improvement (%)', fontsize=12, fontweight='bold')
    ax2.set_title('Fusion Model Improvements', fontsize=13, fontweight='bold')
    ax2.grid(axis='y', alpha=0.3)

    for bar, v in zip(bars2, values):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2., height + 0.05,
                 f'+{v:.2f}%', ha='center', va='bottom', fontweight='bold', fontsize=11)

    plt.tight_layout()
    plt.savefig(output_dir / 'fusion_improvement.png', dpi=300, bbox_inches='tight')
    print(f"✅ Saved: fusion_improvement.png")
    plt.close()


def create_summary_slide(metrics_dict, output_dir):
    """Create a summary slide for presentations"""

    fig = plt.figure(figsize=(16, 10))
    fig.patch.set_facecolor('white')

    # Title
    fig.text(0.5, 0.95, 'MIMIC-CXR Multi-Label Classification Results',
             ha='center', fontsize=24, fontweight='bold')

    # Best result box
    fusion_acc = metrics_dict['fusion_model']['accuracy'] * 100

    ax_main = fig.add_axes([0.15, 0.60, 0.7, 0.25])
    ax_main.axis('off')

    # Big result
    ax_main.text(0.5, 0.7, f'{fusion_acc:.2f}%',
                 ha='center', va='center', fontsize=80, fontweight='bold', color='#2ecc71',
                 transform=ax_main.transAxes)

    ax_main.text(0.5, 0.3, 'Fusion Model Accuracy',
                 ha='center', va='center', fontsize=20, color='#34495e',
                 transform=ax_main.transAxes)

    # Key metrics table
    ax_table = fig.add_axes([0.15, 0.25, 0.7, 0.3])
    ax_table.axis('off')

    data = [
        ['Text Model', f"{metrics_dict['text_model']['accuracy'] * 100:.2f}%",
         f"{metrics_dict['text_model']['f1_macro']:.3f}",
         f"{metrics_dict['text_model']['auc_macro']:.3f}"],
        ['Image Model', f"{metrics_dict['image_model']['accuracy'] * 100:.2f}%",
         f"{metrics_dict['image_model']['f1_macro']:.3f}",
         f"{metrics_dict['image_model']['auc_macro']:.3f}"],
        ['Fusion Model', f"{metrics_dict['fusion_model']['accuracy'] * 100:.2f}%",
         f"{metrics_dict['fusion_model']['f1_macro']:.3f}",
         f"{metrics_dict['fusion_model']['auc_macro']:.3f}"],
    ]

    table = ax_table.table(cellText=data,
                           colLabels=['Model', 'Accuracy', 'F1 Score', 'AUC'],
                           cellLoc='center', loc='center',
                           colWidths=[0.3, 0.23, 0.23, 0.23])

    table.auto_set_font_size(False)
    table.set_fontsize(14)
    table.scale(1, 3)

    # Style
    for i in range(4):
        table[(0, i)].set_facecolor('#34495e')
        table[(0, i)].set_text_props(weight='bold', color='white', size=14)

    for i in range(3):
        color = '#ecf0f1' if i < 2 else '#abebc6'
        for j in range(4):
            table[(i + 1, j)].set_facecolor(color)
            table[(i + 1, j)].set_text_props(size=13, weight='bold' if i == 2 else 'normal')

    # Footer
    fig.text(0.5, 0.15, f'Dataset: MIMIC-CXR | Validation Set: 1,500 studies | 14 diseases',
             ha='center', fontsize=14, color='#7f8c8d')

    fig.text(0.5, 0.10, f'Improvement over baseline: +{(metrics_dict["fusion_model"]["accuracy"] - 0.942) * 100:.1f}%',
             ha='center', fontsize=14, fontweight='bold', color='#27ae60')

    plt.savefig(output_dir / 'summary_slide.png', dpi=300, bbox_inches='tight', facecolor='white')
    print(f"✅ Saved: summary_slide.png")
    plt.close()


def main():
    print("=" * 70)
    print("📊 Creating Visualizations")
    print("=" * 70)

    results_dir = Path("D:/SUPCOM/newTutore/mimic-cxr-multilabel/evaluation_results")

    if not (results_dir / 'test_metrics.json').exists():
        print("❌ Error: test_metrics.json not found!")
        print("   Run quick_evaluate_robust.py first!")
        return

    # Load metrics
    with open(results_dir / 'test_metrics.json', 'r') as f:
        metrics_dict = json.load(f)

    print("\n📊 Creating visualizations...")

    # 1. Model comparison
    print("\n1. Model Comparison Chart")
    plot_model_comparison(metrics_dict, results_dir)

    # 2. Comparison table
    print("2. Performance Table")
    plot_comparison_table(metrics_dict, results_dir)

    # 3. Improvement analysis
    print("3. Fusion Improvement Analysis")
    plot_improvement_analysis(metrics_dict, results_dir)

    # 4. Summary slide
    print("4. Summary Slide (for presentations)")
    create_summary_slide(metrics_dict, results_dir)

    print("\n" + "=" * 70)
    print("✅ ALL VISUALIZATIONS CREATED!")
    print("=" * 70)
    print(f"\n📂 Location: {results_dir}")
    print("\nGenerated files:")
    print("  • model_comparison.png - Main comparison chart")
    print("  • performance_table.png - Clean table view")
    print("  • fusion_improvement.png - Improvement analysis")
    print("  • summary_slide.png - Presentation-ready summary")
    print("\n💡 Use these in your report!")
    print("=" * 70)


if __name__ == "__main__":
    main()