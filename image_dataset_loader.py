#!/usr/bin/env python3
"""
MIMIC-CXR Image Dataset Loader for MedSigLIP
============================================
PyTorch Dataset for loading chest X-ray images
"""

import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
from pathlib import Path
from PIL import Image
import json
from torchvision import transforms
import warnings

warnings.filterwarnings('ignore')


class MIMICCXRImageDataset(Dataset):
    """
    PyTorch Dataset for MIMIC-CXR chest X-ray images

    Compatible with MedSigLIP image encoder
    """

    def __init__(
            self,
            csv_path,
            base_dir="D:/SUPCOM/newTutore/mimic-cxr-multilabel",
            image_size=448,  # MedSigLIP uses 448x448
            use_first_image_only=True,
            augment=False
    ):
        """
        Args:
            csv_path: Path to CSV file (train_images.csv, val_images.csv, test_images.csv)
            base_dir: Base directory containing images
            image_size: Image size for MedSigLIP (default 448)
            use_first_image_only: If True, use only first image per study
            augment: Whether to apply data augmentation (for training)
        """
        self.df = pd.read_csv(csv_path)
        self.base_dir = Path(base_dir)
        self.image_size = image_size
        self.use_first_image_only = use_first_image_only

        # Load label mapping
        label_mapping_path = self.base_dir / "processed" / "label_mapping.json"
        with open(label_mapping_path, 'r') as f:
            mapping = json.load(f)
        self.label_to_idx = mapping['label_to_idx']
        self.labels = list(self.label_to_idx.keys())

        # Define transforms
        if augment:
            # Data augmentation for training
            self.transform = transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=10),
                transforms.ColorJitter(brightness=0.2, contrast=0.2),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],  # ImageNet stats
                    std=[0.229, 0.224, 0.225]
                )
            ])
        else:
            # No augmentation for validation/test
            self.transform = transforms.Compose([
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                )
            ])

        print(f"📂 Dataset initialized:")
        print(f"   Samples: {len(self.df):,}")
        print(f"   Image size: {image_size}x{image_size}")
        print(f"   Augmentation: {'Yes' if augment else 'No'}")
        print(f"   Labels: {len(self.labels)}")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        """
        Get a single sample

        Returns:
            dict with keys:
                - 'image': Tensor [3, H, W]
                - 'labels': Tensor [num_labels]
                - 'study_id': int
                - 'image_path': str
        """
        row = self.df.iloc[idx]

        # Get image path
        image_dir = self.base_dir / row['image_path']

        # Get all images in the study directory
        image_files = sorted(list(image_dir.glob("*.jpg")))

        if len(image_files) == 0:
            raise FileNotFoundError(f"No images found in {image_dir}")

        # Use first image (or could aggregate multiple images later)
        if self.use_first_image_only:
            image_path = image_files[0]
        else:
            # For now, just use first. Later we can implement multi-image handling
            image_path = image_files[0]

        # Load and preprocess image
        try:
            image = Image.open(image_path).convert('RGB')
            image = self.transform(image)
        except Exception as e:
            print(f"Error loading image {image_path}: {e}")
            # Return a blank image if loading fails
            image = torch.zeros(3, self.image_size, self.image_size)

        # Get labels (multi-label)
        labels = torch.tensor(
            [row[label] for label in self.labels],
            dtype=torch.float32
        )

        return {
            'image': image,
            'labels': labels,
            'study_id': row['study_id'],
            'image_path': str(image_path)
        }


# ====================================================================
# UTILITY FUNCTIONS
# ====================================================================

def get_image_dataloaders(
        batch_size=16,
        num_workers=4,
        image_size=448,
        augment_train=True
):
    """
    Create train, validation, and test dataloaders

    Args:
        batch_size: Batch size
        num_workers: Number of worker processes
        image_size: Image size for MedSigLIP
        augment_train: Whether to augment training data

    Returns:
        train_loader, val_loader, test_loader
    """

    base_dir = Path("D:/SUPCOM/newTutore/mimic-cxr-multilabel")
    processed_dir = base_dir / "processed"

    print("=" * 70)
    print("📦 Creating Image DataLoaders")
    print("=" * 70)

    # Create datasets
    print("\n📂 Loading datasets...")

    train_dataset = MIMICCXRImageDataset(
        processed_dir / "train_images.csv",
        base_dir=base_dir,
        image_size=image_size,
        augment=augment_train
    )

    val_dataset = MIMICCXRImageDataset(
        processed_dir / "val_images.csv",
        base_dir=base_dir,
        image_size=image_size,
        augment=False
    )

    test_dataset = MIMICCXRImageDataset(
        processed_dir / "test_images.csv",
        base_dir=base_dir,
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
    print("🧪 Testing MIMIC-CXR Image Dataset")
    print("=" * 70)

    # Test loading a single sample
    print("\n📂 Testing single sample loading...")

    base_dir = Path("D:/SUPCOM/newTutore/mimic-cxr-multilabel")
    processed_dir = base_dir / "processed"

    try:
        # Load train dataset
        dataset = MIMICCXRImageDataset(
            processed_dir / "train_images.csv",
            base_dir=base_dir,
            image_size=448,
            augment=False
        )

        print(f"\n✅ Dataset loaded: {len(dataset):,} samples")

        # Get first sample
        print("\n📊 Testing first sample...")
        sample = dataset[0]

        print(f"   Image shape: {sample['image'].shape}")
        print(f"   Image dtype: {sample['image'].dtype}")
        print(f"   Image range: [{sample['image'].min():.3f}, {sample['image'].max():.3f}]")
        print(f"   Labels shape: {sample['labels'].shape}")
        print(f"   Labels sum: {sample['labels'].sum():.0f} positive labels")
        print(f"   Study ID: {sample['study_id']}")
        print(f"   Image path: {sample['image_path']}")

        # Test dataloader
        print("\n🔄 Testing dataloader...")
        loader = DataLoader(dataset, batch_size=4, shuffle=False, num_workers=0)
        batch = next(iter(loader))

        print(f"   Batch images shape: {batch['image'].shape}")
        print(f"   Batch labels shape: {batch['labels'].shape}")
        print(f"   Study IDs: {batch['study_id'][:4].tolist()}")

        # Test with augmentation
        print("\n🎨 Testing with augmentation...")
        aug_dataset = MIMICCXRImageDataset(
            processed_dir / "train_images.csv",
            base_dir=base_dir,
            image_size=448,
            augment=True
        )

        aug_sample = aug_dataset[0]
        print(f"   Augmented image shape: {aug_sample['image'].shape}")

        print("\n" + "=" * 70)
        print("✅ All dataset tests passed!")
        print("=" * 70)

        print("\n🎯 Dataset is ready for training!")

    except FileNotFoundError as e:
        print(f"\n❌ Error: {e}")
        print("\n💡 Make sure you have:")
        print("   1. Run verify_image_download.py successfully")
        print("   2. Images are in the correct location")
        print("   3. CSV files exist in processed/ folder")
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        import traceback

        traceback.print_exc()