#!/usr/bin/env python3
"""
Interactive Inference Demo
==========================
Test your models on new chest X-rays and reports!
Provides predictions from all three models with explanations
"""

import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import numpy as np
from PIL import Image
from pathlib import Path
from transformers import BertTokenizer
from torchvision import transforms
import warnings

warnings.filterwarnings('ignore')

from bert_multilabel_model import BERTMultiLabelClassifier
from densenet_model import DenseNet121MultiLabelClassifier
from multimodal_fusion_model import MultimodalFusionClassifier

LABELS = [
    'Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema',
    'Enlarged Cardiomediastinum', 'Fracture', 'Lung Lesion',
    'Lung Opacity', 'No Finding', 'Pleural Effusion',
    'Pleural Other', 'Pneumonia', 'Pneumothorax', 'Support Devices'
]


# ====================================================================
# INFERENCE CLASS
# ====================================================================

class MIMICInferenceSystem:
    """
    Complete inference system for MIMIC-CXR multi-label classification
    """

    def __init__(self, device='cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        print(f"🖥️  Using device: {self.device}")

        # Load tokenizer
        self.tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

        # Image preprocessing
        self.image_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

        # Load models
        self._load_models()

    def _load_models(self):
        """Load all three models"""

        print("\n📦 Loading models...")

        # Text model
        print("  Loading text model...")
        self.text_model = BERTMultiLabelClassifier(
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
        self.text_model.load_state_dict(text_checkpoint['model_state_dict'])
        self.text_model = self.text_model.to(self.device)
        self.text_model.eval()
        print("  ✅ Text model loaded")

        # Image model
        print("  Loading image model...")
        self.image_model = DenseNet121MultiLabelClassifier(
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
        self.image_model.load_state_dict(image_checkpoint['model_state_dict'])
        self.image_model = self.image_model.to(self.device)
        self.image_model.eval()
        print("  ✅ Image model loaded")

        # Fusion model
        print("  Loading fusion model...")
        self.fusion_model = MultimodalFusionClassifier(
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
        self.fusion_model.load_state_dict(fusion_checkpoint['model_state_dict'])
        self.fusion_model = self.fusion_model.to(self.device)
        self.fusion_model.eval()
        print("  ✅ Fusion model loaded")

        print("\n✅ All models loaded successfully!")

    def preprocess_text(self, text, max_length=512):
        """Preprocess text report"""
        encoding = self.tokenizer(
            text,
            max_length=max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        return encoding['input_ids'], encoding['attention_mask']

    def preprocess_image(self, image_path):
        """Preprocess chest X-ray image"""
        image = Image.open(image_path).convert('RGB')
        image_tensor = self.image_transform(image)
        return image_tensor.unsqueeze(0)  # Add batch dimension

    @torch.no_grad()
    def predict_text(self, text):
        """Predict from text only"""
        input_ids, attention_mask = self.preprocess_text(text)
        input_ids = input_ids.to(self.device)
        attention_mask = attention_mask.to(self.device)

        logits = self.text_model(input_ids, attention_mask)
        probabilities = torch.sigmoid(logits).squeeze().cpu().numpy()
        predictions = (probabilities > 0.5).astype(int)

        return predictions, probabilities

    @torch.no_grad()
    def predict_image(self, image_path):
        """Predict from image only"""
        image = self.preprocess_image(image_path)
        image = image.to(self.device)

        logits = self.image_model(image)
        probabilities = torch.sigmoid(logits).squeeze().cpu().numpy()
        predictions = (probabilities > 0.5).astype(int)

        return predictions, probabilities

    @torch.no_grad()
    def predict_fusion(self, text, image_path):
        """Predict from both text and image"""
        input_ids, attention_mask = self.preprocess_text(text)
        image = self.preprocess_image(image_path)

        input_ids = input_ids.to(self.device)
        attention_mask = attention_mask.to(self.device)
        image = image.to(self.device)

        logits = self.fusion_model(input_ids, attention_mask, image)
        probabilities = torch.sigmoid(logits).squeeze().cpu().numpy()
        predictions = (probabilities > 0.5).astype(int)

        return predictions, probabilities

    def format_results(self, predictions, probabilities, model_name):
        """Format prediction results nicely"""
        print(f"\n{'=' * 70}")
        print(f"🔍 {model_name} Predictions")
        print(f"{'=' * 70}")

        positive_findings = []

        print(f"\n{'Disease':<30} {'Prediction':<12} {'Confidence':>10}")
        print("-" * 70)

        for i, label in enumerate(LABELS):
            pred_str = "✅ POSITIVE" if predictions[i] == 1 else "❌ Negative"
            conf = probabilities[i]

            # Color code based on confidence
            if predictions[i] == 1:
                positive_findings.append((label, conf))

            print(f"{label:<30} {pred_str:<12} {conf:>10.1%}")

        if positive_findings:
            print(f"\n🏥 Detected Conditions ({len(positive_findings)}):")
            for disease, conf in sorted(positive_findings, key=lambda x: x[1], reverse=True):
                print(f"  • {disease}: {conf:.1%} confidence")
        else:
            print(f"\n✅ No significant findings detected")

        print(f"{'=' * 70}")

    def predict_all(self, text=None, image_path=None):
        """Run all models and compare results"""

        print("\n" + "=" * 70)
        print("🚀 Running Multi-Model Inference")
        print("=" * 70)

        results = {}

        # Text model
        if text:
            print("\n1️⃣  Text Model (BERT)")
            text_preds, text_probs = self.predict_text(text)
            self.format_results(text_preds, text_probs, "Text Model")
            results['text'] = (text_preds, text_probs)

        # Image model
        if image_path:
            print("\n2️⃣  Image Model (DenseNet121)")
            image_preds, image_probs = self.predict_image(image_path)
            self.format_results(image_preds, image_probs, "Image Model")
            results['image'] = (image_preds, image_probs)

        # Fusion model
        if text and image_path:
            print("\n3️⃣  Fusion Model (Text + Image)")
            fusion_preds, fusion_probs = self.predict_fusion(text, image_path)
            self.format_results(fusion_preds, fusion_probs, "Fusion Model")
            results['fusion'] = (fusion_preds, fusion_probs)

            # Comparison
            self._compare_models(results)

        return results

    def _compare_models(self, results):
        """Compare predictions from all models"""

        print("\n" + "=" * 70)
        print("📊 Model Agreement Analysis")
        print("=" * 70)

        text_preds = results['text'][0]
        image_preds = results['image'][0]
        fusion_preds = results['fusion'][0]

        print(f"\n{'Disease':<30} {'Text':<8} {'Image':<8} {'Fusion':<8} {'Agreement'}")
        print("-" * 70)

        agreements = []
        disagreements = []

        for i, label in enumerate(LABELS):
            text_pred = "Pos" if text_preds[i] == 1 else "Neg"
            image_pred = "Pos" if image_preds[i] == 1 else "Neg"
            fusion_pred = "Pos" if fusion_preds[i] == 1 else "Neg"

            # Check agreement
            if text_preds[i] == image_preds[i] == fusion_preds[i]:
                agree_str = "✅ All agree"
                agreements.append(label)
            else:
                agree_str = "⚠️  Disagree"
                disagreements.append(label)

            print(f"{label:<30} {text_pred:<8} {image_pred:<8} {fusion_pred:<8} {agree_str}")

        print(f"\n📊 Summary:")
        print(f"  Agreement: {len(agreements)}/{len(LABELS)} diseases ({len(agreements) / len(LABELS) * 100:.1f}%)")

        if disagreements:
            print(f"  Disagreements on: {', '.join(disagreements)}")


# ====================================================================
# INTERACTIVE DEMO
# ====================================================================

def interactive_demo():
    """Interactive demo mode"""

    print("=" * 70)
    print("🏥 MIMIC-CXR Multi-Label Classification Demo")
    print("=" * 70)
    print("Test your models on new data!")
    print("=" * 70)

    # Initialize system
    system = MIMICInferenceSystem()

    while True:
        print("\n" + "=" * 70)
        print("Options:")
        print("  1. Test with text report only")
        print("  2. Test with X-ray image only")
        print("  3. Test with both (recommended)")
        print("  4. Test on random sample from dataset")
        print("  5. Exit")
        print("=" * 70)

        choice = input("\nEnter your choice (1-5): ").strip()

        if choice == '1':
            print("\n📝 Enter radiology report (press Enter twice to finish):")
            lines = []
            while True:
                line = input()
                if line:
                    lines.append(line)
                else:
                    break
            text = ' '.join(lines)

            if text:
                system.predict_all(text=text)
            else:
                print("❌ No text provided!")

        elif choice == '2':
            image_path = input("\n🖼️  Enter path to chest X-ray image: ").strip()

            if Path(image_path).exists():
                system.predict_all(image_path=image_path)
            else:
                print(f"❌ Image not found: {image_path}")

        elif choice == '3':
            print("\n📝 Enter radiology report (press Enter twice to finish):")
            lines = []
            while True:
                line = input()
                if line:
                    lines.append(line)
                else:
                    break
            text = ' '.join(lines)

            image_path = input("\n🖼️  Enter path to chest X-ray image: ").strip()

            if text and Path(image_path).exists():
                system.predict_all(text=text, image_path=image_path)
            else:
                if not text:
                    print("❌ No text provided!")
                if not Path(image_path).exists():
                    print(f"❌ Image not found: {image_path}")

        elif choice == '4':
            # Test on random sample from test set
            test_csv = Path("D:/SUPCOM/newTutore/mimic-cxr-multilabel/processed/test_full.csv")
            test_images = Path("D:/SUPCOM/newTutore/mimic-cxr-multilabel/processed/test_images.csv")

            if test_csv.exists() and test_images.exists():
                import pandas as pd

                df_text = pd.read_csv(test_csv)
                df_images = pd.read_csv(test_images)

                # Merge and get samples with images
                df = pd.merge(df_text, df_images, on='study_id')
                df = df[df['has_images']].reset_index(drop=True)

                # Random sample
                idx = np.random.randint(0, len(df))
                sample = df.iloc[idx]

                text = sample['report_text']
                image_dir = Path("D:/SUPCOM/newTutore/mimic-cxr-multilabel") / sample['image_path']
                image_files = list(image_dir.glob("*.jpg"))

                if image_files:
                    image_path = str(image_files[0])

                    print(f"\n📋 Random Test Sample #{idx}")
                    print(f"   Study ID: {sample['study_id']}")
                    print(f"   Image: {image_path}")
                    print(f"   Report excerpt: {text[:200]}...")

                    system.predict_all(text=text, image_path=image_path)
                else:
                    print("❌ No image found for this sample")
            else:
                print("❌ Test dataset not found!")

        elif choice == '5':
            print("\n👋 Thanks for using the demo!")
            break

        else:
            print("❌ Invalid choice!")


# ====================================================================
# MAIN
# ====================================================================

if __name__ == "__main__":
    interactive_demo()