#!/usr/bin/env python3
"""
Multimodal Fusion Model for MIMIC-CXR
=====================================
Combines text (BERT) and image (DenseNet121) models
Late fusion architecture (concatenate features)
"""

import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn as nn
from transformers import BertModel, BertTokenizer
from pathlib import Path
import warnings

warnings.filterwarnings('ignore')

from bert_multilabel_model import BERTMultiLabelClassifier
from densenet_model import DenseNet121MultiLabelClassifier


class MultimodalFusionClassifier(nn.Module):
    """
    Late Fusion: Combines text and image features

    Architecture:
        Text (BERT) → 768 dims  ↘
                                  Concatenate (1792) → Dense → 14 labels
        Image (DenseNet) → 1024 dims ↗
    """

    def __init__(
            self,
            num_labels=14,
            text_model_path=None,
            image_model_path=None,
            fusion_dims=[1792, 512, 256],
            dropout_rate=0.3,
            freeze_encoders=True
    ):
        """
        Args:
            num_labels: Number of disease classes (14)
            text_model_path: Path to trained text model checkpoint
            image_model_path: Path to trained image model checkpoint
            fusion_dims: Hidden dimensions for fusion layer
            dropout_rate: Dropout probability
            freeze_encoders: Freeze text and image encoders
        """
        super(MultimodalFusionClassifier, self).__init__()

        self.num_labels = num_labels
        self.freeze_encoders = freeze_encoders

        print(f"🔧 Initializing Multimodal Fusion Model...")

        # Load text model (BERT)
        print(f"\n📝 Loading text model...")
        self.text_model = BERTMultiLabelClassifier(
            num_labels=num_labels,
            bert_model_name='bert-base-uncased',
            hidden_dims=[448, 416, 256],  # Match trained model!
            dropout_rate=0.1337,  # Match trained model!
            freeze_bert_layers=7  # Match trained model!
        )

        if text_model_path and Path(text_model_path).exists():
            checkpoint = torch.load(text_model_path, map_location='cpu', weights_only=False)
            self.text_model.load_state_dict(checkpoint['model_state_dict'])
            print(f"   ✅ Loaded from: {text_model_path}")
        else:
            print(f"   ⚠️  No checkpoint - using random initialization")

        # Remove text classification head (we'll use fusion head instead)
        self.text_feature_dim = 768  # BERT output

        # Load image model (DenseNet121)
        print(f"\n🖼️  Loading image model...")
        self.image_model = DenseNet121MultiLabelClassifier(
            num_labels=num_labels,
            hidden_dims=[1024, 512, 256],  # Match trained model!
            dropout_rate=0.3,  # Match trained model!
            freeze_features=False,
            pretrained=True
        )

        if image_model_path and Path(image_model_path).exists():
            checkpoint = torch.load(image_model_path, map_location='cpu', weights_only=False)
            self.image_model.load_state_dict(checkpoint['model_state_dict'])
            print(f"   ✅ Loaded from: {image_model_path}")
        else:
            print(f"   ⚠️  No checkpoint - using random initialization")

        # Remove image classification head
        self.image_feature_dim = 1024  # DenseNet output

        # Freeze encoders if requested
        if freeze_encoders:
            print(f"\n🔒 Freezing encoders...")
            for param in self.text_model.bert.parameters():
                param.requires_grad = False
            for param in self.image_model.densenet.parameters():
                param.requires_grad = False
            print(f"   ✅ Text and image encoders frozen")
        else:
            print(f"\n🔓 Encoders trainable (fine-tuning)")

        # Fusion layer
        self.fusion_dim = self.text_feature_dim + self.image_feature_dim  # 768 + 1024 = 1792

        print(f"\n🔀 Building fusion layer...")
        print(f"   Text features: {self.text_feature_dim}")
        print(f"   Image features: {self.image_feature_dim}")
        print(f"   Concatenated: {self.fusion_dim}")

        # Dropout
        self.dropout = nn.Dropout(dropout_rate)

        # Fusion classification head
        layers = []
        input_dim = self.fusion_dim

        for hidden_dim in fusion_dims:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
            input_dim = hidden_dim

        self.fusion_head = nn.Sequential(*layers)

        # Final classifier
        self.classifier = nn.Linear(fusion_dims[-1], num_labels)

        print(f"   Fusion dims: {fusion_dims}")
        print(f"   Output: {num_labels} labels")
        print(f"   ✅ Fusion model initialized!")

    def forward(self, input_ids, attention_mask, images):
        """
        Forward pass

        Args:
            input_ids: [batch_size, seq_length] - Text tokens
            attention_mask: [batch_size, seq_length] - Text mask
            images: [batch_size, 3, 224, 224] - Images

        Returns:
            logits: [batch_size, num_labels]
        """
        # Extract text features (use BERT output, not classification head)
        text_outputs = self.text_model.bert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        text_features = text_outputs.pooler_output  # [batch_size, 768]

        # Extract image features (use DenseNet output, not classification head)
        image_features = self.image_model.densenet(images)  # [batch_size, 1024]

        # Concatenate features
        combined_features = torch.cat([text_features, image_features], dim=1)  # [batch_size, 1792]

        # Dropout
        combined_features = self.dropout(combined_features)

        # Fusion head
        fused = self.fusion_head(combined_features)

        # Final classification
        logits = self.classifier(fused)

        return logits

    def predict(self, input_ids, attention_mask, images, threshold=0.5):
        """
        Make predictions

        Args:
            input_ids: Text tokens
            attention_mask: Text mask
            images: Images
            threshold: Classification threshold

        Returns:
            predictions: [batch_size, num_labels] (binary)
            probabilities: [batch_size, num_labels] (sigmoid)
        """
        logits = self.forward(input_ids, attention_mask, images)
        probabilities = torch.sigmoid(logits)
        predictions = (probabilities > threshold).float()

        return predictions, probabilities

    def get_features(self, input_ids, attention_mask, images):
        """
        Extract fused features (for visualization/analysis)

        Args:
            input_ids: Text tokens
            attention_mask: Text mask
            images: Images

        Returns:
            features: [batch_size, fusion_dim]
        """
        with torch.no_grad():
            text_outputs = self.text_model.bert(input_ids=input_ids, attention_mask=attention_mask)
            text_features = text_outputs.pooler_output

            image_features = self.image_model.densenet(images)

            combined_features = torch.cat([text_features, image_features], dim=1)

        return combined_features


# ====================================================================
# TEST THE MODEL
# ====================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("🧪 Testing Multimodal Fusion Model")
    print("=" * 70)

    # Paths to trained models
    TEXT_MODEL_PATH = "D:/SUPCOM/newTutore/mimic-cxr-multilabel/models/best_model.pt"
    IMAGE_MODEL_PATH = "D:/SUPCOM/newTutore/mimic-cxr-multilabel/models_image/best_model.pt"

    print(f"\n📂 Model paths:")
    print(f"   Text:  {TEXT_MODEL_PATH}")
    print(f"   Image: {IMAGE_MODEL_PATH}")

    # Check if models exist
    text_exists = Path(TEXT_MODEL_PATH).exists()
    image_exists = Path(IMAGE_MODEL_PATH).exists()

    print(f"\n📊 Status:")
    print(f"   Text model:  {'✅ Found' if text_exists else '❌ Not found'}")
    print(f"   Image model: {'✅ Found' if image_exists else '❌ Not found'}")

    if not text_exists or not image_exists:
        print(f"\n⚠️  One or both models not found!")
        print(f"   Make sure you've trained both models first.")

    # Create dummy data
    batch_size = 4
    seq_length = 128
    num_labels = 14

    print(f"\n📊 Creating dummy batch...")
    input_ids = torch.randint(0, 30522, (batch_size, seq_length))
    attention_mask = torch.ones(batch_size, seq_length)
    images = torch.randn(batch_size, 3, 224, 224)

    print(f"   Text input: {input_ids.shape}")
    print(f"   Text mask: {attention_mask.shape}")
    print(f"   Images: {images.shape}")

    # Initialize fusion model
    print(f"\n🔧 Initializing fusion model...")
    model = MultimodalFusionClassifier(
        num_labels=num_labels,
        text_model_path=TEXT_MODEL_PATH if text_exists else None,
        image_model_path=IMAGE_MODEL_PATH if image_exists else None,
        fusion_dims=[1792, 512, 256],
        dropout_rate=0.3,
        freeze_encoders=True
    )

    # Forward pass
    print(f"\n⚡ Testing forward pass...")
    logits = model(input_ids, attention_mask, images)
    print(f"   Output logits: {logits.shape}")

    # Prediction
    print(f"\n🎯 Testing prediction...")
    predictions, probabilities = model.predict(input_ids, attention_mask, images)
    print(f"   Predictions: {predictions.shape}")
    print(f"   Sample: {predictions[0]}")

    # Features
    print(f"\n🔍 Testing feature extraction...")
    features = model.get_features(input_ids, attention_mask, images)
    print(f"   Fused features: {features.shape}")

    # Model stats
    print(f"\n📊 Model statistics:")
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = total_params - trainable_params

    print(f"   Total parameters: {total_params:,}")
    print(f"   Trainable: {trainable_params:,}")
    print(f"   Frozen: {frozen_params:,}")
    print(f"   Model size: ~{total_params * 4 / 1e6:.0f} MB")

    # GPU test
    if torch.cuda.is_available():
        print(f"\n🖥️  Testing on GPU...")
        device = torch.device('cuda')
        model = model.to(device)
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        images = images.to(device)

        with torch.no_grad():
            output = model(input_ids, attention_mask, images)

        torch.cuda.synchronize()
        allocated = torch.cuda.memory_allocated(0) / 1e9

        print(f"   GPU memory: {allocated:.2f} GB")
        print(f"   ✅ GPU inference working!")

    print(f"\n" + "=" * 70)
    print(f"✅ All tests passed! Fusion model ready.")
    print(f"=" * 70)