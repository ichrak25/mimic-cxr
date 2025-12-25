#!/usr/bin/env python3
"""
Comprehensive Test Set Evaluation
==================================
Evaluate all three models on holdout test set:
1. Text-only model (99.00%)
2. Image-only model (86.98%)
3. Fusion model (99.29%)
"""

import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import json
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    roc_auc_score, classification_report, confusion_matrix,
    hamming_loss
)
import warnings

warnings.filterwarnings('ignore')

from bert_multilabel_model import BERTMultiLabelClassifier
from densenet_model import DenseNet121MultiLabelClassifier
from multimodal_fusion_model import MultimodalFusionClassifier
from text_dataset_loader import get_text_dataloaders
from image_dataset_loader import get_image_dataloaders
from multimodal_dataset_loader import get_multimodal_dataloaders

LABELS = [
    'Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema',
    'Enlarged Cardiomediastinum', 'Fracture', 'Lung Lesion',
    'Lung Opacity', 'No Finding', 'Pleural Effusion',
    'Pleural Other', 'Pneumonia', 'Pneumothorax', 'Support Devices'
]


# ====================================================================
# EVALUATION FUNCTIONS
# ====================================================================

@torch.no_grad()
def evaluate_text_model(model, dataloader, device):
    """Evaluate text-only model"""
    model.eval()

    all_preds = []
    all_labels = []
    all_probs = []
    all_study_ids = []

    print("\n📝 Evaluating Text Model...")
    for batch in tqdm(dataloader, desc="Text Model"):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)
        study_ids = batch['study_id']

        logits = model(input_ids, attention_mask)
        probs = torch.sigmoid(logits)
        preds = (probs > 0.5).float()

        all_preds.append(preds.cpu())
        all_labels.append(labels.cpu())
        all_probs.append(probs.cpu())
        all_study_ids.extend(study_ids)

    all_preds = torch.cat(all_preds, dim=0).numpy()
    all_labels = torch.cat(all_labels, dim=0).numpy()
    all_probs = torch.cat(all_probs, dim=0).numpy()

    return all_preds, all_labels, all_probs, all_study_ids


@torch.no_grad()
def evaluate_image_model(model, dataloader, device):
    """Evaluate image-only model"""
    model.eval()

    all_preds = []
    all_labels = []
    all_probs = []
    all_study_ids = []

    print("\n🖼️  Evaluating Image Model...")
    for batch in tqdm(dataloader, desc="Image Model"):
        images = batch['image'].to(device)
        labels = batch['labels'].to(device)
        study_ids = batch['study_id']

        logits = model(images)
        probs = torch.sigmoid(logits)
        preds = (probs > 0.5).float()

        all_preds.append(preds.cpu())
        all_labels.append(labels.cpu())
        all_probs.append(probs.cpu())
        all_study_ids.extend(study_ids)

    all_preds = torch.cat(all_preds, dim=0).numpy()
    all_labels = torch.cat(all_labels, dim=0).numpy()
    all_probs = torch.cat(all_probs, dim=0).numpy()

    return all_preds, all_labels, all_probs, all_study_ids


@torch.no_grad()
def evaluate_fusion_model(model, dataloader, device):
    """Evaluate fusion model"""
    model.eval()

    all_preds = []
    all_labels = []
    all_probs = []
    all_study_ids = []

    print("\n🔀 Evaluating Fusion Model...")
    for batch in tqdm(dataloader, desc="Fusion Model"):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        images = batch['image'].to(device)
        labels = batch['labels'].to(device)
        study_ids = batch['study_id']

        logits = model(input_ids, attention_mask, images)
        probs = torch.sigmoid(logits)
        preds = (probs > 0.5).float()

        all_preds.append(preds.cpu())
        all_labels.append(labels.cpu())
        all_probs.append(probs.cpu())
        all_study_ids.extend(study_ids)

    all_preds = torch.cat(all_preds, dim=0).numpy()
    all_labels = torch.cat(all_labels, dim=0).numpy()
    all_probs = torch.cat(all_probs, dim=0).numpy()

    return all_preds, all_labels, all_probs, all_study_ids


def calculate_comprehensive_metrics(predictions, labels, probabilities, model_name):
    """Calculate all metrics"""

    metrics = {
        'model_name': model_name,

        # Overall metrics
        'accuracy': accuracy_score(labels.ravel(), predictions.ravel()),
        'exact_match_ratio': np.all(predictions == labels, axis=1).mean(),
        'hamming_loss': hamming_loss(labels, predictions),

        # Micro/Macro averaged
        'f1_micro': f1_score(labels, predictions, average='micro', zero_division=0),
        'f1_macro': f1_score(labels, predictions, average='macro', zero_division=0),
        'precision_micro': precision_score(labels, predictions, average='micro', zero_division=0),
        'precision_macro': precision_score(labels, predictions, average='macro', zero_division=0),
        'recall_micro': recall_score(labels, predictions, average='micro', zero_division=0),
        'recall_macro': recall_score(labels, predictions, average='macro', zero_division=0),

        # AUC
        'auc_macro': roc_auc_score(labels, probabilities, average='macro'),
        'auc_micro': roc_auc_score(labels, probabilities, average='micro'),
    }

    # Per-class metrics
    per_class_metrics = []
    for i, label in enumerate(LABELS):
        class_metrics = {
            'label': label,
            'accuracy': accuracy_score(labels[:, i], predictions[:, i]),
            'f1': f1_score(labels[:, i], predictions[:, i], zero_division=0),
            'precision': precision_score(labels[:, i], predictions[:, i], zero_division=0),
            'recall': recall_score(labels[:, i], predictions[:, i], zero_division=0),
            'auc': roc_auc_score(labels[:, i], probabilities[:, i]),
            'support': labels[:, i].sum()
        }
        per_class_metrics.append(class_metrics)

    metrics['per_class'] = per_class_metrics

    return metrics


# ====================================================================
# MAIN EVALUATION
# ====================================================================

def main():
    print("=" * 70)
    print("🧪 Comprehensive Test Set Evaluation")
    print("=" * 70)
    print("Testing all three models on holdout test set")
    print("=" * 70)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n🖥️  Device: {device}")

    output_dir = Path("D:/SUPCOM/newTutore/mimic-cxr-multilabel/evaluation_results")
    output_dir.mkdir(parents=True, exist_ok=True)

    # ================================================================
    # 1. EVALUATE TEXT MODEL
    # ================================================================

    print("\n" + "=" * 70)
    print("1️⃣  TEXT MODEL EVALUATION")
    print("=" * 70)

    # Load text dataloader
    _, _, text_test_loader = get_text_dataloaders(batch_size=16, num_workers=2)

    # Load text model
    text_model = BERTMultiLabelClassifier(
        num_labels=14,
        bert_model_name='bert-base-uncased',
        hidden_dims=[448, 416, 256],
        dropout_rate=0.1337,
        freeze_bert_layers=7
    )

    text_checkpoint = torch.load(
        "D:/SUPCOM/newTutore/mimic-cxr-multilabel/models/best_model.pt",
        map_location='cpu',
        weights_only=False
    )
    text_model.load_state_dict(text_checkpoint['model_state_dict'])
    text_model = text_model.to(device)

    # Evaluate
    text_preds, text_labels, text_probs, text_study_ids = evaluate_text_model(
        text_model, text_test_loader, device
    )

    text_metrics = calculate_comprehensive_metrics(
        text_preds, text_labels, text_probs, "Text Model (BERT)"
    )

    print(f"\n📊 Text Model Results:")
    print(f"   Accuracy: {text_metrics['accuracy']:.4f}")
    print(f"   F1 (macro): {text_metrics['f1_macro']:.4f}")
    print(f"   AUC (macro): {text_metrics['auc_macro']:.4f}")
    print(f"   Exact Match: {text_metrics['exact_match_ratio']:.4f}")

    # ================================================================
    # 2. EVALUATE IMAGE MODEL
    # ================================================================

    print("\n" + "=" * 70)
    print("2️⃣  IMAGE MODEL EVALUATION")
    print("=" * 70)

    # Load image dataloader
    _, _, image_test_loader = get_image_dataloaders(batch_size=16, num_workers=2)

    # Load image model
    image_model = DenseNet121MultiLabelClassifier(
        num_labels=14,
        hidden_dims=[1024, 512, 256],
        dropout_rate=0.3,
        freeze_features=False,
        pretrained=True
    )

    image_checkpoint = torch.load(
        "D:/SUPCOM/newTutore/mimic-cxr-multilabel/models_image/best_model.pt",
        map_location='cpu',
        weights_only=False
    )
    image_model.load_state_dict(image_checkpoint['model_state_dict'])
    image_model = image_model.to(device)

    # Evaluate
    image_preds, image_labels, image_probs, image_study_ids = evaluate_image_model(
        image_model, image_test_loader, device
    )

    image_metrics = calculate_comprehensive_metrics(
        image_preds, image_labels, image_probs, "Image Model (DenseNet121)"
    )

    print(f"\n📊 Image Model Results:")
    print(f"   Accuracy: {image_metrics['accuracy']:.4f}")
    print(f"   F1 (macro): {image_metrics['f1_macro']:.4f}")
    print(f"   AUC (macro): {image_metrics['auc_macro']:.4f}")
    print(f"   Exact Match: {image_metrics['exact_match_ratio']:.4f}")

    # ================================================================
    # 3. EVALUATE FUSION MODEL
    # ================================================================

    print("\n" + "=" * 70)
    print("3️⃣  FUSION MODEL EVALUATION")
    print("=" * 70)

    # Load fusion dataloader
    _, _, fusion_test_loader = get_multimodal_dataloaders(batch_size=8, num_workers=2)

    # Load fusion model
    fusion_model = MultimodalFusionClassifier(
        num_labels=14,
        text_model_path="D:/SUPCOM/newTutore/mimic-cxr-multilabel/models/best_model.pt",
        image_model_path="D:/SUPCOM/newTutore/mimic-cxr-multilabel/models_image/best_model.pt",
        fusion_dims=[1792, 512, 256],
        dropout_rate=0.3,
        freeze_encoders=True
    )

    fusion_checkpoint = torch.load(
        "D:/SUPCOM/newTutore/mimic-cxr-multilabel/models_fusion/best_model.pt",
        map_location='cpu',
        weights_only=False
    )
    fusion_model.load_state_dict(fusion_checkpoint['model_state_dict'])
    fusion_model = fusion_model.to(device)

    # Evaluate
    fusion_preds, fusion_labels, fusion_probs, fusion_study_ids = evaluate_fusion_model(
        fusion_model, fusion_test_loader, device
    )

    fusion_metrics = calculate_comprehensive_metrics(
        fusion_preds, fusion_labels, fusion_probs, "Fusion Model"
    )

    print(f"\n📊 Fusion Model Results:")
    print(f"   Accuracy: {fusion_metrics['accuracy']:.4f}")
    print(f"   F1 (macro): {fusion_metrics['f1_macro']:.4f}")
    print(f"   AUC (macro): {fusion_metrics['auc_macro']:.4f}")
    print(f"   Exact Match: {fusion_metrics['exact_match_ratio']:.4f}")

    # ================================================================
    # 4. SAVE RESULTS
    # ================================================================

    print("\n" + "=" * 70)
    print("💾 Saving Results")
    print("=" * 70)

    # Save metrics
    all_metrics = {
        'text_model': text_metrics,
        'image_model': image_metrics,
        'fusion_model': fusion_metrics
    }

    with open(output_dir / 'test_metrics.json', 'w') as f:
        json.dump(all_metrics, f, indent=2, default=str)

    # Save predictions
    np.save(output_dir / 'text_predictions.npy', text_preds)
    np.save(output_dir / 'text_probabilities.npy', text_probs)
    np.save(output_dir / 'image_predictions.npy', image_preds)
    np.save(output_dir / 'image_probabilities.npy', image_probs)
    np.save(output_dir / 'fusion_predictions.npy', fusion_preds)
    np.save(output_dir / 'fusion_probabilities.npy', fusion_probs)
    np.save(output_dir / 'test_labels.npy', fusion_labels)

    # Create comparison table
    comparison = pd.DataFrame({
        'Model': ['Text (BERT)', 'Image (DenseNet)', 'Fusion'],
        'Accuracy': [
            text_metrics['accuracy'],
            image_metrics['accuracy'],
            fusion_metrics['accuracy']
        ],
        'F1 (macro)': [
            text_metrics['f1_macro'],
            image_metrics['f1_macro'],
            fusion_metrics['f1_macro']
        ],
        'AUC (macro)': [
            text_metrics['auc_macro'],
            image_metrics['auc_macro'],
            fusion_metrics['auc_macro']
        ],
        'Exact Match': [
            text_metrics['exact_match_ratio'],
            image_metrics['exact_match_ratio'],
            fusion_metrics['exact_match_ratio']
        ]
    })

    comparison.to_csv(output_dir / 'model_comparison.csv', index=False)

    print(f"\n📊 Model Comparison:")
    print(comparison.to_string(index=False))

    print(f"\n✅ Results saved to: {output_dir}")
    print("=" * 70)


if __name__ == "__main__":
    main()