#!/usr/bin/env python3
"""
Inspect Saved Model Configurations
===================================
Check what architecture was used for trained models
"""

import torch
from pathlib import Path
import json


def inspect_model(model_path, model_name):
    """Inspect a saved model checkpoint"""

    print(f"\n{'=' * 70}")
    print(f"📊 Inspecting {model_name}")
    print(f"{'=' * 70}")
    print(f"Path: {model_path}")

    if not Path(model_path).exists():
        print(f"❌ Model not found!")
        return None

    # Load checkpoint
    checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)

    # Get config
    config = checkpoint.get('config', {})

    print(f"\n📋 Configuration:")
    for key, value in config.items():
        print(f"   {key}: {value}")

    # Get model state dict keys
    state_dict = checkpoint.get('model_state_dict', {})

    print(f"\n🔑 Model Architecture (from state_dict):")

    # Find hidden layer dimensions from weights
    if 'dense_layers.0.weight' in state_dict:
        layer1_shape = state_dict['dense_layers.0.weight'].shape
        print(f"   Layer 1: {layer1_shape[1]} → {layer1_shape[0]}")

    if 'dense_layers.3.weight' in state_dict:
        layer2_shape = state_dict['dense_layers.3.weight'].shape
        print(f"   Layer 2: {layer2_shape[1]} → {layer2_shape[0]}")

    if 'dense_layers.6.weight' in state_dict:
        layer3_shape = state_dict['dense_layers.6.weight'].shape
        print(f"   Layer 3: {layer3_shape[1]} → {layer3_shape[0]}")

    if 'classifier.weight' in state_dict:
        output_shape = state_dict['classifier.weight'].shape
        print(f"   Output: {output_shape[1]} → {output_shape[0]}")

    # Extract architecture
    if 'dense_layers.0.weight' in state_dict:
        hidden1 = state_dict['dense_layers.0.weight'].shape[0]
        hidden2 = state_dict['dense_layers.3.weight'].shape[0]
        hidden3 = state_dict['dense_layers.6.weight'].shape[0]

        print(f"\n✅ Hidden dimensions: [{hidden1}, {hidden2}, {hidden3}]")
        return [hidden1, hidden2, hidden3]

    return None


def main():
    print("=" * 70)
    print("🔍 Model Configuration Inspector")
    print("=" * 70)

    # Inspect text model
    text_model_path = "D:/SUPCOM/newTutore/mimic-cxr-multilabel/models/best_model.pt"
    text_hidden_dims = inspect_model(text_model_path, "Text Model (BERT)")

    # Inspect image model
    image_model_path = "D:/SUPCOM/newTutore/mimic-cxr-multilabel/models_image/best_model.pt"
    image_hidden_dims = inspect_model(image_model_path, "Image Model (DenseNet)")

    # Generate corrected fusion config
    print(f"\n{'=' * 70}")
    print(f"🔧 Corrected Fusion Configuration")
    print(f"{'=' * 70}")

    if text_hidden_dims:
        print(f"\nUse these settings in multimodal_fusion_model.py:")
        print(f"\n# When initializing text model:")
        print(f"self.text_model = BERTMultiLabelClassifier(")
        print(f"    num_labels=num_labels,")
        print(f"    bert_model_name='bert-base-uncased',")
        print(f"    hidden_dims={text_hidden_dims},  # ← Corrected!")
        print(f"    dropout_rate=dropout_rate,")
        print(f"    freeze_bert_layers=6")
        print(f")")

    if text_hidden_dims and image_hidden_dims:
        # Calculate fusion dimensions
        text_feature_dim = 768  # BERT output
        image_feature_dim = 1024  # DenseNet output
        fusion_input_dim = text_feature_dim + image_feature_dim

        print(f"\n# Fusion layer configuration:")
        print(f"fusion_input_dim = {fusion_input_dim}  # {text_feature_dim} (text) + {image_feature_dim} (image)")
        print(f"fusion_dims = [{fusion_input_dim}, 512, 256]  # Adjust as needed")

    print(f"\n{'=' * 70}")


if __name__ == "__main__":
    main()