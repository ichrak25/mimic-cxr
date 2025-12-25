#!/usr/bin/env python3
"""
Fix MIMIC-CXR Image Directory Structure
========================================
Moves images from nested directories to correct structure
"""

from pathlib import Path
import shutil
from tqdm import tqdm

BASE_DIR = Path("D:/SUPCOM/newTutore/mimic-cxr-multilabel")
IMAGES_DIR = BASE_DIR / "images"


def find_nested_images():
    """Find all images in nested directories"""
    print("🔍 Scanning for nested images...")

    nested_images = []

    # Look for pattern: .../sXXXXXX/pXXXXXX/sXXXXXX/*.jpg
    for split in ['train', 'val', 'test']:
        split_dir = IMAGES_DIR / split
        if not split_dir.exists():
            continue

        # Find all JPG files
        for jpg_file in split_dir.rglob("*.jpg"):
            # Check if it's in a nested structure
            # Correct: .../p10/p10013569/s51292378/image.jpg (4 parents up to split)
            # Nested:  .../p10/p10013569/s51292378/p10013569/s51292378/image.jpg (6 parents up to split)

            parts = jpg_file.relative_to(split_dir).parts

            # If it has more than 4 parts (pxx/pXXXXXX/sXXXXXX/image.jpg), it's nested
            if len(parts) > 4:
                nested_images.append(jpg_file)

    return nested_images


def fix_image_structure():
    """Move images to correct directory structure"""

    print("=" * 70)
    print("🔧 Fixing MIMIC-CXR Image Directory Structure")
    print("=" * 70)

    # Find nested images
    nested_images = find_nested_images()

    if not nested_images:
        print("\n✅ No nested images found! Directory structure is already correct.")
        return

    print(f"\n📊 Found {len(nested_images):,} nested images")
    print("\nExample nested path:")
    print(f"   {nested_images[0]}")

    # Ask for confirmation
    print("\n" + "=" * 70)
    print("⚠️  This will move images to the correct directory structure")
    print("=" * 70)

    response = input("\nProceed? (yes/no): ").strip().lower()
    if response != 'yes':
        print("❌ Cancelled.")
        return

    print("\n🚀 Moving images...")

    moved = 0
    failed = 0
    skipped = 0

    for img_path in tqdm(nested_images, desc="Fixing paths"):
        try:
            # Get split (train/val/test)
            split = img_path.relative_to(IMAGES_DIR).parts[0]

            # Get the parts relative to split
            parts = img_path.relative_to(IMAGES_DIR / split).parts

            # Correct structure should be: pxx/pXXXXXX/sXXXXXX/image.jpg
            # Current might be: pxx/pXXXXXX/sXXXXXX/pXXXXXX/sXXXXXX/image.jpg

            # Extract the correct components
            pxx = parts[0]  # p10
            p_subject = parts[1]  # p10013569

            # The study folder should be the first one that starts with 's'
            study_folder = None
            for part in parts:
                if part.startswith('s') and part[1:].isdigit():
                    study_folder = part
                    break

            if not study_folder:
                print(f"   ⚠️  Couldn't find study folder in {img_path}")
                failed += 1
                continue

            # Correct destination
            correct_dir = IMAGES_DIR / split / pxx / p_subject / study_folder
            correct_path = correct_dir / img_path.name

            # If already in correct location, skip
            if img_path == correct_path:
                skipped += 1
                continue

            # If destination already exists, skip (don't overwrite)
            if correct_path.exists():
                skipped += 1
                continue

            # Create destination directory
            correct_dir.mkdir(parents=True, exist_ok=True)

            # Move the image
            shutil.move(str(img_path), str(correct_path))
            moved += 1

        except Exception as e:
            print(f"\n   ❌ Error processing {img_path}: {e}")
            failed += 1

    print("\n" + "=" * 70)
    print("✅ Image restructuring complete!")
    print("=" * 70)
    print(f"\n📊 Results:")
    print(f"   ✅ Moved:   {moved:,} images")
    print(f"   ⏭️  Skipped: {skipped:,} images")
    print(f"   ❌ Failed:  {failed:,} images")

    # Clean up empty directories
    print("\n🧹 Cleaning up empty directories...")
    cleanup_empty_dirs()

    print("\n✅ Done! Now run verify_image_download.py again")
    print("=" * 70)


def cleanup_empty_dirs():
    """Remove empty directories after moving files"""

    for split in ['train', 'val', 'test']:
        split_dir = IMAGES_DIR / split
        if not split_dir.exists():
            continue

        # Find all directories
        all_dirs = [d for d in split_dir.rglob("*") if d.is_dir()]

        # Sort by depth (deepest first) so we remove from bottom up
        all_dirs.sort(key=lambda x: len(x.parts), reverse=True)

        removed = 0
        for dir_path in all_dirs:
            try:
                # Check if empty
                if not any(dir_path.iterdir()):
                    dir_path.rmdir()
                    removed += 1
            except:
                pass

        if removed > 0:
            print(f"   Removed {removed:,} empty directories from {split}")


def verify_fix():
    """Verify the fix worked"""
    print("\n" + "=" * 70)
    print("🔍 Verifying Fix")
    print("=" * 70)

    for split in ['train', 'val', 'test']:
        split_dir = IMAGES_DIR / split
        if not split_dir.exists():
            continue

        # Count images in correct structure
        correct_count = 0
        nested_count = 0

        for jpg_file in split_dir.rglob("*.jpg"):
            parts = jpg_file.relative_to(split_dir).parts

            # Correct structure has exactly 4 parts: pxx/pXXXXXX/sXXXXXX/image.jpg
            if len(parts) == 4:
                correct_count += 1
            else:
                nested_count += 1

        print(f"\n{split.upper()}:")
        print(f"   ✅ Correct structure: {correct_count:,} images")
        print(f"   ⚠️  Still nested:      {nested_count:,} images")

    print("=" * 70)


if __name__ == "__main__":
    # First check current state
    nested = find_nested_images()

    if nested:
        print(f"\n🔍 Found {len(nested):,} images with incorrect nesting")
        print("\nExample:")
        example = nested[0]
        print(f"   Current:  {example}")

        # Calculate what correct path should be
        split = example.relative_to(IMAGES_DIR).parts[0]
        parts = example.relative_to(IMAGES_DIR / split).parts
        pxx = parts[0]
        p_subject = parts[1]
        study = [p for p in parts if p.startswith('s') and p[1:].isdigit()][0]
        correct = IMAGES_DIR / split / pxx / p_subject / study / example.name
        print(f"   Correct:  {correct}")

        print("\n" + "=" * 70)
        fix_image_structure()
        verify_fix()
    else:
        print("\n✅ All images are already in correct structure!")
        verify_fix()