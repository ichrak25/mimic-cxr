#!/usr/bin/env python3
"""
MedSigLIP Multi-Label Classifier for MIMIC-CXR
==============================================
Uses Google's MedSigLIP (specialized medical image encoder) for chest X-ray classification

Architecture:
    Chest X-ray → MedSigLIP (400M) → Embeddings (768) → Dense Layers → 14 Labels
"""

import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn as nn
from transformers import AutoModel, AutoProcessor
from PIL import Image
import warnings

warnings.filterwarnings('ignore')


class MedSigLIPMultiLabelClassifier(nn.Module):
    """
    MedSigLIP-based multi-label classifier for chest X-rays

    Uses Google's MedSigLIP as the image encoder (pre-trained on medical images)
    and adds a classification head for 14 chest pathologies
    """

    def __init__(
            self,
            num_labels=14,
            hidden_dims=[768, 512, 256],
            dropout_rate=0.3,
            freeze_encoder=False,
            medsiglip_model_name="google/medsiglip-448"
    ):
        """
        Args:
            num_labels: Number of disease classes (14 for MIMIC-CXR)
            hidden_dims: Dimensions of hidden layers after MedSigLIP
            dropout_rate: Dropout probability
            freeze_encoder: Whether to freeze MedSigLIP weights
            medsiglip_model_name: MedSigLIP model identifier on Hugging Face
        """
        super(MedSigLIPMultiLabelClassifier, self).__init__()

        self.num_labels = num_labels

        print(f"🔧 Initializing MedSigLIP Multi-Label Classifier...")
        print(f"   Model: {medsiglip_model_name}")

        # Load MedSigLIP model
        try:
            self.medsiglip = AutoModel.from_pretrained(
                medsiglip_model_name,
                trust_remote_code=True
            )
            print(f"   ✅ MedSigLIP loaded successfully")
        except Exception as e:
            print(f"   ⚠️  Could not load from Hugging Face: {e}")
            print(f"   ℹ️  You may need to:")
            print(f"      1. Run: huggingface-cli login")
            print(f"      2. Accept model terms on Hugging Face")
            raise

        # Get embedding dimension
        # MedSigLIP uses vision_config for the image encoder
        if hasattr(self.medsiglip.config, 'vision_config'):
            self.embedding_dim = self.medsiglip.config.vision_config.hidden_size
        elif hasattr(self.medsiglip.config, 'hidden_size'):
            self.embedding_dim = self.medsiglip.config.hidden_size
        else:
            # Default to 768 for MedSigLIP
            self.embedding_dim = 768
            print(f"   ⚠️  Could not detect embedding dim, using default: 768")

        print(f"   Embedding dim: {self.embedding_dim}")

        # Freeze encoder if requested
        if freeze_encoder:
            for param in self.medsiglip.parameters():
                param.requires_grad = False
            print(f"   🔒 MedSigLIP encoder frozen")
        else:
            print(f"   🔓 MedSigLIP encoder trainable")

        # Dropout
        self.dropout = nn.Dropout(dropout_rate)

        # Classification head
        layers = []
        input_dim = self.embedding_dim

        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
            input_dim = hidden_dim

        self.classification_head = nn.Sequential(*layers)

        # Final output layer
        self.classifier = nn.Linear(hidden_dims[-1], num_labels)

        print(f"   Hidden dims: {hidden_dims}")
        print(f"   Dropout: {dropout_rate}")
        print(f"   Output classes: {num_labels}")
        print(f"   ✅ Model initialized!")

    def forward(self, pixel_values):
        """
        Forward pass

        Args:
            pixel_values: [batch_size, channels, height, width]

        Returns:
            logits: [batch_size, num_labels]
        """
        # Get image embeddings from MedSigLIP
        outputs = self.medsiglip.vision_model(pixel_values=pixel_values)

        # Extract pooled features
        # Use pooler_output if available, else use last_hidden_state
        if hasattr(outputs, 'pooler_output') and outputs.pooler_output is not None:
            image_embeddings = outputs.pooler_output
        else:
            # Take mean of last hidden state
            image_embeddings = outputs.last_hidden_state.mean(dim=1)

        # Dropout
        image_embeddings = self.dropout(image_embeddings)

        # Classification head
        hidden = self.classification_head(image_embeddings)

        # Final classification
        logits = self.classifier(hidden)

        return logits

    def predict(self, pixel_values, threshold=0.5):
        """
        Make predictions with threshold

        Args:
            pixel_values: [batch_size, channels, height, width]
            threshold: Classification threshold (default 0.5)

        Returns:
            predictions: [batch_size, num_labels] (binary 0/1)
            probabilities: [batch_size, num_labels] (sigmoid outputs)
        """
        logits = self.forward(pixel_values)
        probabilities = torch.sigmoid(logits)
        predictions = (probabilities > threshold).float()

        return predictions, probabilities

    def get_image_embeddings(self, pixel_values):
        """
        Extract image embeddings (useful for visualization/analysis)

        Args:
            pixel_values: [batch_size, channels, height, width]

        Returns:
            embeddings: [batch_size, embedding_dim]
        """
        with torch.no_grad():
            outputs = self.medsiglip.vision_model(pixel_values=pixel_values)
            if hasattr(outputs, 'pooler_output') and outputs.pooler_output is not None:
                embeddings = outputs.pooler_output
            else:
                embeddings = outputs.last_hidden_state.mean(dim=1)

        return embeddings


# ====================================================================
# PROCESSOR FOR IMAGE PREPROCESSING
# ====================================================================

class MedSigLIPProcessor:
    """
    Handles image preprocessing for MedSigLIP
    """

    def __init__(self, medsiglip_model_name="google/medsiglip-448"):
        """
        Args:
            medsiglip_model_name: MedSigLIP model identifier
        """
        try:
            self.processor = AutoProcessor.from_pretrained(
                medsiglip_model_name,
                trust_remote_code=True
            )
            print(f"✅ MedSigLIP processor loaded")
        except Exception as e:
            print(f"⚠️  Could not load processor: {e}")
            # Fallback to manual preprocessing
            from torchvision import transforms
            self.processor = None
            self.transforms = transforms.Compose([
                transforms.Resize((448, 448)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])
            print(f"✅ Using fallback preprocessing")

    def __call__(self, images):
        """
        Process images for MedSigLIP

        Args:
            images: PIL Image or list of PIL Images

        Returns:
            Processed tensor ready for MedSigLIP
        """
        if self.processor is not None:
            # Use official processor
            processed = self.processor(images=images, return_tensors="pt")
            return processed['pixel_values']
        else:
            # Use fallback transforms
            if not isinstance(images, list):
                images = [images]

            tensors = [self.transforms(img) for img in images]
            return torch.stack(tensors)


# ====================================================================
# TEST THE MODEL
# ====================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("🧪 Testing MedSigLIP Multi-Label Classifier")
    print("=" * 70)

    # Test with dummy data
    batch_size = 4
    num_labels = 14

    print("\n📊 Creating dummy batch...")
    # Create dummy images (448x448 RGB)
    dummy_images = torch.randn(batch_size, 3, 448, 448)
    print(f"   Input shape: {dummy_images.shape}")

    # Initialize model
    print("\n🔧 Initializing model...")
    try:
        model = MedSigLIPMultiLabelClassifier(
            num_labels=num_labels,
            hidden_dims=[768, 512, 256],
            dropout_rate=0.3,
            freeze_encoder=False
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
        print(f"   Sample probabilities: {probabilities[0]}")

        # Test embeddings extraction
        print("\n🔍 Testing embeddings extraction...")
        embeddings = model.get_image_embeddings(dummy_images)
        print(f"   Embeddings shape: {embeddings.shape}")

        # Count parameters
        print("\n📊 Model statistics:")
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        frozen_params = total_params - trainable_params

        print(f"   Total parameters: {total_params:,}")
        print(f"   Trainable parameters: {trainable_params:,}")
        print(f"   Frozen parameters: {frozen_params:,}")
        print(f"   Trainable ratio: {trainable_params / total_params * 100:.2f}%")

        print("\n" + "=" * 70)
        print("✅ All tests passed! MedSigLIP model is ready.")
        print("=" * 70)

    except Exception as e:
        print(f"\n❌ Error during testing: {e}")
        print("\n💡 Make sure you have:")
        print("   1. Installed required packages (run install_medsiglip.py)")
        print("   2. Logged into Hugging Face (huggingface-cli login)")
        print("   3. Accepted MedSigLIP terms on Hugging Face")
        print("=" * 70)