#!/usr/bin/env python3
"""
BERT Multi-Label Classifier for MIMIC-CXR
=========================================
Text-only model for 14 chest pathology classification
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import torch.nn as nn
from transformers import BertModel, BertConfig
import torch.nn.functional as F


class BERTMultiLabelClassifier(nn.Module):
    """
    BERT-based multi-label classifier for chest X-ray reports
    """

    def __init__(
            self,
            num_labels=14,
            bert_model_name='bert-base-uncased',
            dropout_rate=0.3,
            hidden_dims=[768, 512, 256],
            freeze_bert_layers=6
    ):
        """
        Args:
            num_labels: Number of disease classes (14 for MIMIC-CXR)
            bert_model_name: Pretrained BERT model
            dropout_rate: Dropout probability
            hidden_dims: Dimensions of hidden layers after BERT
            freeze_bert_layers: Number of initial BERT layers to freeze
        """
        super(BERTMultiLabelClassifier, self).__init__()

        self.num_labels = num_labels

        # Load pretrained BERT
        self.bert = BertModel.from_pretrained(bert_model_name)
        self.bert_hidden_size = self.bert.config.hidden_size  # 768 for base

        # Freeze early BERT layers (like in the paper)
        if freeze_bert_layers > 0:
            for i, layer in enumerate(self.bert.encoder.layer):
                if i < freeze_bert_layers:
                    for param in layer.parameters():
                        param.requires_grad = False

        # Dropout
        self.dropout = nn.Dropout(dropout_rate)

        # Dense layers after BERT
        layers = []
        input_dim = self.bert_hidden_size

        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
            input_dim = hidden_dim

        self.dense_layers = nn.Sequential(*layers)

        # Final classification layer
        self.classifier = nn.Linear(hidden_dims[-1], num_labels)

        print(f"✅ Model initialized:")
        print(f"   BERT: {bert_model_name}")
        print(f"   Frozen layers: {freeze_bert_layers}/12")
        print(f"   Hidden dims: {hidden_dims}")
        print(f"   Dropout: {dropout_rate}")
        print(f"   Output classes: {num_labels}")

    def forward(self, input_ids, attention_mask):
        """
        Forward pass

        Args:
            input_ids: [batch_size, seq_length]
            attention_mask: [batch_size, seq_length]

        Returns:
            logits: [batch_size, num_labels]
        """
        # BERT encoding
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        # Use [CLS] token representation
        pooled_output = outputs.pooler_output  # [batch_size, 768]

        # Dropout
        pooled_output = self.dropout(pooled_output)

        # Dense layers
        hidden = self.dense_layers(pooled_output)

        # Classification
        logits = self.classifier(hidden)

        return logits

    def predict(self, input_ids, attention_mask, threshold=0.5):
        """
        Make predictions with threshold

        Args:
            input_ids: [batch_size, seq_length]
            attention_mask: [batch_size, seq_length]
            threshold: Classification threshold (default 0.5)

        Returns:
            predictions: [batch_size, num_labels] (binary 0/1)
            probabilities: [batch_size, num_labels] (sigmoid outputs)
        """
        logits = self.forward(input_ids, attention_mask)
        probabilities = torch.sigmoid(logits)
        predictions = (probabilities > threshold).float()

        return predictions, probabilities


class FocalLoss(nn.Module):
    """
    Focal Loss for handling class imbalance
    From: Lin et al. "Focal Loss for Dense Object Detection"
    """

    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        """
        Args:
            alpha: Weighting factor (default 0.25)
            gamma: Focusing parameter (default 2.0)
            reduction: 'mean' or 'sum'
        """
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        """
        Args:
            inputs: [batch_size, num_labels] (logits)
            targets: [batch_size, num_labels] (binary labels)
        """
        BCE_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
        pt = torch.exp(-BCE_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * BCE_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class DiceLoss(nn.Module):
    """
    Dice Loss for multi-label classification
    From: Sudre et al. "Generalised Dice overlap as a deep learning loss function"
    """

    def __init__(self, smooth=1.0):
        """
        Args:
            smooth: Smoothing factor to avoid division by zero
        """
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, inputs, targets):
        """
        Args:
            inputs: [batch_size, num_labels] (logits)
            targets: [batch_size, num_labels] (binary labels)
        """
        # Apply sigmoid to get probabilities
        inputs_sigmoid = torch.sigmoid(inputs)

        # Flatten
        inputs_flat = inputs_sigmoid.view(-1)
        targets_flat = targets.view(-1)

        # Calculate intersection and union
        intersection = (inputs_flat * targets_flat).sum()

        # Dice coefficient
        dice = (2. * intersection + self.smooth) / (
                inputs_flat.sum() + targets_flat.sum() + self.smooth
        )

        # Dice loss
        return 1 - dice


class AsymmetricLoss(nn.Module):
    """
    Asymmetric Loss for multi-label classification
    Handles positive/negative imbalance differently
    """

    def __init__(self, gamma_neg=4, gamma_pos=1, clip=0.05):
        super(AsymmetricLoss, self).__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip

    def forward(self, inputs, targets):
        """
        Args:
            inputs: [batch_size, num_labels] (logits)
            targets: [batch_size, num_labels] (binary labels)
        """
        # Probabilities
        probs = torch.sigmoid(inputs)

        # Asymmetric clipping
        if self.clip is not None and self.clip > 0:
            probs = probs.clamp(min=self.clip, max=1 - self.clip)

        # Calculate losses
        pos_loss = targets * torch.log(probs)
        neg_loss = (1 - targets) * torch.log(1 - probs)

        # Asymmetric focusing
        pos_loss = pos_loss * (1 - probs) ** self.gamma_pos
        neg_loss = neg_loss * probs ** self.gamma_neg

        loss = -(pos_loss + neg_loss)

        return loss.mean()


def get_loss_function(loss_name='bce', **kwargs):
    """
    Factory function to get loss function by name

    Args:
        loss_name: 'bce', 'focal', 'dice', or 'asymmetric'
        **kwargs: Additional parameters for the loss

    Returns:
        Loss function
    """
    if loss_name == 'bce':
        return nn.BCEWithLogitsLoss()
    elif loss_name == 'focal':
        alpha = kwargs.get('alpha', 0.25)
        gamma = kwargs.get('gamma', 2.0)
        return FocalLoss(alpha=alpha, gamma=gamma)
    elif loss_name == 'dice':
        smooth = kwargs.get('smooth', 1.0)
        return DiceLoss(smooth=smooth)
    elif loss_name == 'asymmetric':
        gamma_neg = kwargs.get('gamma_neg', 4)
        gamma_pos = kwargs.get('gamma_pos', 1)
        clip = kwargs.get('clip', 0.05)
        return AsymmetricLoss(gamma_neg=gamma_neg, gamma_pos=gamma_pos, clip=clip)
    else:
        raise ValueError(f"Unknown loss function: {loss_name}")


# Test the model
if __name__ == "__main__":
    print("=" * 70)
    print("🧪 Testing BERT Multi-Label Classifier")
    print("=" * 70)

    # Create dummy data
    batch_size = 4
    seq_length = 128
    num_labels = 14

    input_ids = torch.randint(0, 30522, (batch_size, seq_length))
    attention_mask = torch.ones(batch_size, seq_length)
    labels = torch.randint(0, 2, (batch_size, num_labels)).float()

    print(f"\n📊 Input shapes:")
    print(f"   Input IDs: {input_ids.shape}")
    print(f"   Attention mask: {attention_mask.shape}")
    print(f"   Labels: {labels.shape}")

    # Initialize model
    print("\n🔧 Initializing model...")
    model = BERTMultiLabelClassifier(
        num_labels=num_labels,
        hidden_dims=[768, 512, 256],
        dropout_rate=0.3,
        freeze_bert_layers=6
    )

    # Forward pass
    print("\n⚡ Testing forward pass...")
    logits = model(input_ids, attention_mask)
    print(f"   Output logits shape: {logits.shape}")

    # Test prediction
    print("\n🎯 Testing prediction...")
    predictions, probabilities = model.predict(input_ids, attention_mask)
    print(f"   Predictions shape: {predictions.shape}")
    print(f"   Probabilities shape: {probabilities.shape}")
    print(f"   Sample prediction: {predictions[0]}")
    print(f"   Sample probabilities: {probabilities[0]}")

    # Test loss functions
    print("\n📉 Testing loss functions...")

    print("\n   Binary Cross-Entropy Loss:")
    bce_loss = get_loss_function('bce')
    loss_bce = bce_loss(logits, labels)
    print(f"      Loss value: {loss_bce.item():.4f}")

    print("\n   Focal Loss:")
    focal_loss = get_loss_function('focal', alpha=0.25, gamma=2.0)
    loss_focal = focal_loss(logits, labels)
    print(f"      Loss value: {loss_focal.item():.4f}")

    print("\n   Dice Loss:")
    dice_loss = get_loss_function('dice', smooth=1.0)
    loss_dice = dice_loss(logits, labels)
    print(f"      Loss value: {loss_dice.item():.4f}")

    print("\n   Asymmetric Loss:")
    asym_loss = get_loss_function('asymmetric')
    loss_asym = asym_loss(logits, labels)
    print(f"      Loss value: {loss_asym.item():.4f}")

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
    print("✅ All tests passed! Model is ready for training.")
    print("=" * 70)