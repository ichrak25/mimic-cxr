#!/usr/bin/env python3
"""
Multimodal Dataset Loader for MIMIC-CXR
=======================================
Loads both text reports AND chest X-ray images
"""

import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
from pathlib import Path
from PIL import Image
import json
from torchvision import transforms
from transformers import BertTokenizer
import warnings

warnings.filterwarnings('ignore')


class MIMICCXRMultimodalDataset(Dataset):
    """
    PyTorch Dataset that provides BOTH text and images
    """

    def __init__(
            self,
            csv_path_text,
            csv_path_image,
            base_dir="D:/SUPCOM/newTutore/mimic-cxr-multilabel",
            tokenizer_name='bert-base-uncased',
            max_text_length=512,
            image_size=224,
            augment=False
    ):
        """
        Args:
            csv_path_text: Path to text CSV (train_full.csv, etc.)
            csv_path_image: Path to image CSV (train_images.csv, etc.)
            base_dir: Base directory
            tokenizer_name: BERT tokenizer
            max_text_length: Max tokens for text
            image_size: Image size (224 for DenseNet)
            augment: Data augmentation for training
        """
        # Load both CSVs
        self.df_text = pd.read_csv(csv_path_text)
        self.df_image = pd.read_csv(csv_path_image)

        # Merge on study_id to ensure alignment
        self.df = pd.merge(
            self.df_text,
            self.df_image[['study_id', 'image_path', 'has_images']],
            on='study_id',
            how='inner'
        )

        # Keep only samples with both text and images
        self.df = self.df[self.df['has_images']].reset_index(drop=True)

        self.base_dir = Path(base_dir)
        self.tokenizer = BertTokenizer.from_pretrained(tokenizer_name)
        self.max_text_length = max_text_length
        self.image_size = image_size

        # Load label mapping
        label_mapping_path = self.base_dir / "processed" / "label_mapping.json"
        with open(label_mapping_path, 'r') as f:
            mapping = json.load(f)
        self.label_to_idx = mapping['label_to_idx']
        self.labels = list(self.label_to_idx.keys())

        # Image transforms
        if augment:
            self.image_transform = transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=10),
                transforms.ColorJitter(brightness=0.2, contrast=0.2),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])
        else:
            self.image_transform = transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])

        print(f"📂 Multimodal Dataset initialized:")
        print(f"   Samples: {len(self.df):,}")
        print(f"   Image size: {image_size}x{image_size}")
        print(f"   Max text length: {max_text_length}")
        print(f"   Augmentation: {'Yes' if augment else 'No'}")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        """
        Get a single sample with BOTH text and image

        Returns:
            dict with keys:
                - 'input_ids': Text tokens [seq_length]
                - 'attention_mask': Text mask [seq_length]
                - 'image': Image tensor [3, H, W]
                - 'labels': Disease labels [num_labels]
                - 'study_id': Study ID
        """
        row = self.df.iloc[idx]

        # Get text
        text = row['report_text']

        # Tokenize text
        encoding = self.tokenizer(
            text,
            max_length=self.max_text_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        # Get image
        image_dir = self.base_dir / row['image_path']
        image_files = sorted(list(image_dir.glob("*.jpg")))

        if len(image_files) == 0:
            # Fallback to black image if missing
            image = torch.zeros(3, self.image_size, self.image_size)
        else:
            try:
                image_path = image_files[0]  # Use first image
                image = Image.open(image_path).convert('RGB')
                image = self.image_transform(image)
            except Exception as e:
                # Fallback to black image on error
                print(f"Error loading {image_path}: {e}")
                image = torch.zeros(3, self.image_size, self.image_size)

        # Get labels
        labels = torch.tensor(
            [row[label] for label in self.labels],
            dtype=torch.float32
        )

        return {
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze(),
            'image': image,
            'labels': labels,
            'study_id': row['study_id']
        }


def get_multimodal_dataloaders(
        batch_size=8,
        num_workers=4,
        max_text_length=512,
        image_size=224,
        augment_train=True
):
    """
    Create multimodal train, val, test dataloaders

    Args:
        batch_size: Batch size
        num_workers: Number of workers
        max_text_length: Max tokens for text
        image_size: Image size (224 for DenseNet)
        augment_train: Augment training data

    Returns:
        train_loader, val_loader, test_loader
    """

    base_dir = Path("D:/SUPCOM/newTutore/mimic-cxr-multilabel")
    processed_dir = base_dir / "processed"

    print("=" * 70)
    print("📦 Creating Multimodal DataLoaders")
    print("=" * 70)

    # Create datasets
    print("\n📂 Loading datasets...")

    train_dataset = MIMICCXRMultimodalDataset(
        csv_path_text=processed_dir / "train_full.csv",
        csv_path_image=processed_dir / "train_images.csv",
        base_dir=base_dir,
        max_text_length=max_text_length,
        image_size=image_size,
        augment=augment_train
    )

    val_dataset = MIMICCXRMultimodalDataset(
        csv_path_text=processed_dir / "val_full.csv",
        csv_path_image=processed_dir / "val_images.csv",
        base_dir=base_dir,
        max_text_length=max_text_length,
        image_size=image_size,
        augment=False
    )

    test_dataset = MIMICCXRMultimodalDataset(
        csv_path_text=processed_dir / "test_full.csv",
        csv_path_image=processed_dir / "test_images.csv",
        base_dir=base_dir,
        max_text_length=max_text_length,
        image_size=image_size,
        augment=False
    )

    print(f"\n✅ Datasets loaded:")
    print(f"   Train: {len(train_dataset):,} samples")
    print(f"   Val:   {len(val_dataset):,} samples")
    print(f"   Test:  {len(test_dataset):,} samples")

    # Create dataloaders
    print(f"\n🔄 Creating dataloaders (batch_size={batch_size})...")

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    print(f"✅ DataLoaders created!")
    print(f"   Train batches: {len(train_loader):,}")
    print(f"   Val batches:   {len(val_loader):,}")
    print(f"   Test batches:  {len(test_loader):,}")
    print("=" * 70)

    return train_loader, val_loader, test_loader


# ====================================================================
# TEST THE DATASET
# ====================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("🧪 Testing Multimodal Dataset")
    print("=" * 70)

    base_dir = Path("D:/SUPCOM/newTutore/mimic-cxr-multilabel")
    processed_dir = base_dir / "processed"

    try:
        # Load dataset
        dataset = MIMICCXRMultimodalDataset(
            csv_path_text=processed_dir / "train_full.csv",
            csv_path_image=processed_dir / "train_images.csv",
            base_dir=base_dir,
            max_text_length=512,
            image_size=224,
            augment=False
        )

        print(f"\n✅ Dataset loaded: {len(dataset):,} samples")

        # Get first sample
        print(f"\n📊 Testing first sample...")
        sample = dataset[0]

        print(f"   Input IDs shape: {sample['input_ids'].shape}")
        print(f"   Attention mask shape: {sample['attention_mask'].shape}")
        print(f"   Image shape: {sample['image'].shape}")
        print(f"   Labels shape: {sample['labels'].shape}")
        print(f"   Study ID: {sample['study_id']}")

        # Test dataloader
        print(f"\n🔄 Testing dataloader...")
        loader = DataLoader(dataset, batch_size=4, shuffle=False, num_workers=0)
        batch = next(iter(loader))

        print(f"   Batch input_ids: {batch['input_ids'].shape}")
        print(f"   Batch attention_mask: {batch['attention_mask'].shape}")
        print(f"   Batch images: {batch['image'].shape}")
        print(f"   Batch labels: {batch['labels'].shape}")

        print(f"\n" + "=" * 70)
        print(f"✅ All tests passed! Multimodal dataset ready.")
        print(f"=" * 70)

    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback

        traceback.print_exc()