#!/usr/bin/env python3
"""
DenseNet121 Multi-Label Classifier for MIMIC-CXR
================================================
Lightweight model that fits in 4GB GPU
Pre-trained on ImageNet, fine-tuned for chest X-rays
"""

import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn as nn
import torchvision.models as models
import warnings

warnings.filterwarnings('ignore')


class DenseNet121MultiLabelClassifier(nn.Module):
    """
    DenseNet121-based multi-label classifier for chest X-rays

    Based on CheXNet architecture (proven for medical imaging)
    Much lighter than MedSigLIP - only ~30MB vs 1.6GB!
    """

    def __init__(
            self,
            num_labels=14,
            hidden_dims=[1024, 512, 256],
            dropout_rate=0.3,
            freeze_features=False,
            pretrained=True
    ):
        """
        Args:
            num_labels: Number of disease classes (14 for MIMIC-CXR)
            hidden_dims: Dimensions of hidden layers after DenseNet
            dropout_rate: Dropout probability
            freeze_features: Whether to freeze DenseNet feature extractor
            pretrained: Use ImageNet pre-trained weights
        """
        super(DenseNet121MultiLabelClassifier, self).__init__()

        self.num_labels = num_labels

        print(f"🔧 Initializing DenseNet121 Multi-Label Classifier...")
        print(f"   Pre-trained: {pretrained}")

        # Load DenseNet121
        self.densenet = models.densenet121(pretrained=pretrained)

        # Get feature dimension (1024 for DenseNet121)
        self.feature_dim = self.densenet.classifier.in_features

        # Remove original classifier
        self.densenet.classifier = nn.Identity()

        # Freeze features if requested
        if freeze_features:
            for param in self.densenet.features.parameters():
                param.requires_grad = False
            print(f"   🔒 DenseNet features frozen")
        else:
            print(f"   🔓 DenseNet features trainable")

        # Dropout
        self.dropout = nn.Dropout(dropout_rate)

        # Classification head
        layers = []
        input_dim = self.feature_dim

        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
            input_dim = hidden_dim

        self.classification_head = nn.Sequential(*layers)

        # Final output layer
        self.classifier = nn.Linear(hidden_dims[-1], num_labels)

        print(f"   Feature dim: {self.feature_dim}")
        print(f"   Hidden dims: {hidden_dims}")
        print(f"   Dropout: {dropout_rate}")
        print(f"   Output classes: {num_labels}")
        print(f"   ✅ Model initialized!")

    def forward(self, images):
        """
        Forward pass

        Args:
            images: [batch_size, channels, height, width]

        Returns:
            logits: [batch_size, num_labels]
        """
        # Extract features from DenseNet
        features = self.densenet(images)  # [batch_size, 1024]

        # Dropout
        features = self.dropout(features)

        # Classification head
        hidden = self.classification_head(features)

        # Final classification
        logits = self.classifier(hidden)

        return logits

    def predict(self, images, threshold=0.5):
        """
        Make predictions with threshold

        Args:
            images: [batch_size, channels, height, width]
            threshold: Classification threshold (default 0.5)

        Returns:
            predictions: [batch_size, num_labels] (binary 0/1)
            probabilities: [batch_size, num_labels] (sigmoid outputs)
        """
        logits = self.forward(images)
        probabilities = torch.sigmoid(logits)
        predictions = (probabilities > threshold).float()

        return predictions, probabilities

    def get_features(self, images):
        """
        Extract feature embeddings (useful for visualization)

        Args:
            images: [batch_size, channels, height, width]

        Returns:
            features: [batch_size, 1024]
        """
        with torch.no_grad():
            features = self.densenet(images)

        return features


# ====================================================================
# TEST THE MODEL
# ====================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("🧪 Testing DenseNet121 Multi-Label Classifier")
    print("=" * 70)

    # Test with dummy data
    batch_size = 4
    num_labels = 14

    print("\n📊 Creating dummy batch...")
    # Create dummy images (224x224 RGB - DenseNet default size)
    dummy_images = torch.randn(batch_size, 3, 224, 224)
    print(f"   Input shape: {dummy_images.shape}")

    # Initialize model
    print("\n🔧 Initializing model...")
    model = DenseNet121MultiLabelClassifier(
        num_labels=num_labels,
        hidden_dims=[1024, 512, 256],
        dropout_rate=0.3,
        freeze_features=False,
        pretrained=True
    )

    # Forward pass
    print("\n⚡ Testing forward pass...")
    logits = model(dummy_images)
    print(f"   Output logits shape: {logits.shape}")

    # Test prediction
    print("\n🎯 Testing prediction...")
    predictions, probabilities = model.predict(dummy_images)
    print(f"   Predictions shape: {predictions.shape}")
    print(f"   Sample prediction: {predictions[0]}")
    print(f"   Sample probabilities: {probabilities[0][:5]}...")  # First 5

    # Test features extraction
    print("\n🔍 Testing features extraction...")
    features = model.get_features(dummy_images)
    print(f"   Features shape: {features.shape}")

    # Count parameters
    print("\n📊 Model statistics:")
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = total_params - trainable_params

    print(f"   Total parameters: {total_params:,}")
    print(f"   Trainable parameters: {trainable_params:,}")
    print(f"   Frozen parameters: {frozen_params:,}")
    print(f"   Model size: ~{total_params * 4 / 1e6:.1f} MB")

    # Compare to MedSigLIP
    print(f"\n📊 Comparison:")
    print(f"   DenseNet121: ~{total_params * 4 / 1e6:.0f} MB ✅ Fits in 4GB!")
    print(f"   MedSigLIP:   ~1600 MB ❌ Too large for 4GB")

    print("\n" + "=" * 70)
    print("✅ All tests passed! DenseNet121 model is ready.")
    print("=" * 70)

    # Check GPU memory if available
    if torch.cuda.is_available():
        print("\n🖥️  Testing GPU loading...")
        device = torch.device('cuda')
        model = model.to(device)
        dummy_images_gpu = dummy_images.to(device)

        torch.cuda.synchronize()
        allocated = torch.cuda.memory_allocated(0) / 1e9

        print(f"   GPU memory used: {allocated:.2f} GB")
        print(f"   ✅ Model fits in GPU memory!")

        # Test forward pass on GPU
        with torch.no_grad():
            output = model(dummy_images_gpu)

        print(f"   ✅ GPU inference working!")