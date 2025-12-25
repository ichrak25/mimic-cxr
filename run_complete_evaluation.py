#!/usr/bin/env python3
"""
Complete Evaluation Pipeline
=============================
Run all evaluations and create complete analysis package

This script will:
1. Evaluate all models on test set
2. Create comprehensive visualizations
3. Generate summary reports
4. Launch interactive demo (optional)
"""

import subprocess
import sys
from pathlib import Path


def print_header(title):
    """Print formatted header"""
    print("\n" + "=" * 70)
    print(f"  {title}")
    print("=" * 70)


def run_script(script_name, description):
    """Run a Python script"""
    print_header(description)
    print(f"Running: {script_name}")
    print("-" * 70)

    try:
        result = subprocess.run(
            [sys.executable, script_name],
            check=True,
            capture_output=False,
            text=True
        )
        print(f"\n✅ {description} completed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n❌ Error running {script_name}")
        print(f"Error: {e}")
        return False


def main():
    print("=" * 70)
    print("🚀 COMPLETE EVALUATION PIPELINE")
    print("=" * 70)
    print("This will evaluate all three models and create visualizations")
    print("=" * 70)

    # Check if models exist
    models_exist = True

    text_model = Path("D:/SUPCOM/newTutore/mimic-cxr-multilabel/models/best_model.pt")
    image_model = Path("D:/SUPCOM/newTutore/mimic-cxr-multilabel/models_image/best_model.pt")
    fusion_model = Path("D:/SUPCOM/newTutore/mimic-cxr-multilabel/models_fusion/best_model.pt")

    print("\n📋 Checking trained models...")
    if text_model.exists():
        print("  ✅ Text model found")
    else:
        print("  ❌ Text model not found!")
        models_exist = False

    if image_model.exists():
        print("  ✅ Image model found")
    else:
        print("  ❌ Image model not found!")
        models_exist = False

    if fusion_model.exists():
        print("  ✅ Fusion model found")
    else:
        print("  ❌ Fusion model not found!")
        models_exist = False

    if not models_exist:
        print("\n❌ Please train all models first!")
        return

    print("\n✅ All models found!")

    # Menu
    while True:
        print("\n" + "=" * 70)
        print("What would you like to do?")
        print("=" * 70)
        print("  1. 🧪 Run test set evaluation (all 3 models)")
        print("  2. 📊 Create visualizations")
        print("  3. 🎯 Run both evaluation + visualizations")
        print("  4. 🏥 Launch interactive demo")
        print("  5. 🚀 Complete pipeline (evaluation + viz + demo)")
        print("  6. ❌ Exit")
        print("=" * 70)

        choice = input("\nEnter your choice (1-6): ").strip()

        if choice == '1':
            # Test set evaluation
            success = run_script('evaluate_test_set.py', 'Test Set Evaluation')
            if success:
                print("\n📂 Results saved to: D:/SUPCOM/newTutore/mimic-cxr-multilabel/evaluation_results/")

        elif choice == '2':
            # Visualizations
            results_dir = Path("D:/SUPCOM/newTutore/mimic-cxr-multilabel/evaluation_results")
            if not results_dir.exists() or not (results_dir / 'test_metrics.json').exists():
                print("\n⚠️  No evaluation results found!")
                print("Please run test set evaluation first (option 1)")
            else:
                success = run_script('create_visualizations.py', 'Visualization Generation')
                if success:
                    print("\n📂 Visualizations saved to: D:/SUPCOM/newTutore/mimic-cxr-multilabel/evaluation_results/")

        elif choice == '3':
            # Both
            success1 = run_script('evaluate_test_set.py', 'Test Set Evaluation')
            if success1:
                success2 = run_script('create_visualizations.py', 'Visualization Generation')
                if success2:
                    print("\n" + "=" * 70)
                    print("✅ COMPLETE ANALYSIS FINISHED!")
                    print("=" * 70)
                    print("📂 All results in: D:/SUPCOM/newTutore/mimic-cxr-multilabel/evaluation_results/")
                    print("\nGenerated files:")
                    print("  • test_metrics.json - Detailed metrics")
                    print("  • model_comparison.csv - Quick comparison")
                    print("  • model_comparison.png - Performance charts")
                    print("  • per_class_f1.png - Per-disease F1 scores")
                    print("  • per_class_auc.png - Per-disease AUC")
                    print("  • confusion_matrix_*.png - Confusion matrices")
                    print("  • roc_curves_*.png - ROC curves")
                    print("  • fusion_improvement.png - Fusion analysis")
                    print("  • evaluation_report.txt - Complete text report")
                    print("=" * 70)

        elif choice == '4':
            # Demo
            print_header('Interactive Demo')
            print("Launching interactive inference demo...")
            print("-" * 70)
            subprocess.run([sys.executable, 'inference_demo.py'])

        elif choice == '5':
            # Complete pipeline
            print_header('COMPLETE PIPELINE')
            print("Running: Evaluation → Visualization → Demo")
            print("-" * 70)

            # Evaluation
            success1 = run_script('evaluate_test_set.py', 'Test Set Evaluation')

            if success1:
                # Visualizations
                success2 = run_script('create_visualizations.py', 'Visualization Generation')

                if success2:
                    print("\n" + "=" * 70)
                    print("✅ EVALUATION & VISUALIZATION COMPLETE!")
                    print("=" * 70)

                    # Ask about demo
                    demo = input("\nLaunch interactive demo? (y/n): ").strip().lower()
                    if demo == 'y':
                        subprocess.run([sys.executable, 'inference_demo.py'])

        elif choice == '6':
            print("\n👋 Goodbye!")
            break

        else:
            print("\n❌ Invalid choice!")


if __name__ == "__main__":
    main()