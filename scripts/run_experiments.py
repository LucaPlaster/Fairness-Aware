#!/usr/bin/env python3
"""Main Experiment Runner.

Single entry point for running all fairness degradation experiments.

Usage:
    python scripts/run_experiments.py [--config configs/config.yaml] [--experiment EXP_NAME]

Experiments:
    1. baseline - Train on clean data
    2. degraded_eval - Evaluate baseline on degraded conditions
    3. naive_finetune - Naive fine-tuning on degraded data
    4. fairness_adaptation - Fairness-preserving adaptation
    5. bn_only_ablation - Ablation: BN-only calibration
    all - Run all experiments (default)
"""

import sys
import argparse
import os
from pathlib import Path
from datetime import datetime
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import yaml
import numpy as np


def check_dependencies():
    """Check if all required packages are installed."""
    required = [
        ('torch', 'PyTorch'),
        ('ultralytics', 'Ultralytics (YOLOv8)'),
        ('cv2', 'OpenCV'),
        ('PIL', 'Pillow'),
        ('scipy', 'SciPy'),
        ('yaml', 'PyYAML'),
        ('tqdm', 'tqdm'),
    ]
    
    missing = []
    for module, name in required:
        try:
            __import__(module)
        except ImportError:
            missing.append(name)
    
    if missing:
        print("ERROR: Missing required packages:")
        for pkg in missing:
            print(f"  - {pkg}")
        print("\nInstall with: pip install -r requirements.txt")
        return False
    
    return True


def check_gpu():
    """Check GPU availability and print info."""
    import torch
    
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"GPU: {gpu_name} ({gpu_mem:.1f} GB)")
        return True
    else:
        print("WARNING: No GPU detected. Training will be slow.")
        return False


def check_dataset(data_root: Path):
    """Check if dataset is prepared."""
    yolo_dir = data_root / "yolo_format"
    dataset_yaml = yolo_dir / "dataset.yaml"
    
    if not dataset_yaml.exists():
        print("ERROR: Dataset not prepared!")
        print("Run the following commands first:")
        print("  1. bash scripts/download_dataset.sh")
        print("  2. python scripts/prepare_data.py")
        return False
    
    # Check image counts
    for split in ['train', 'val']:
        img_dir = yolo_dir / "images" / split
        if img_dir.exists():
            n_images = len(list(img_dir.glob("*.jpg"))) + len(list(img_dir.glob("*.png")))
            print(f"  {split}: {n_images} images")
    
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Run fairness degradation experiments",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run all experiments
  python scripts/run_experiments.py

  # Run specific experiment
  python scripts/run_experiments.py --experiment baseline

  # Use custom config
  python scripts/run_experiments.py --config my_config.yaml

  # Quick test with single seed
  python scripts/run_experiments.py --quick-test
"""
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(PROJECT_ROOT / "configs" / "config.yaml"),
        help="Path to configuration file"
    )
    parser.add_argument(
        "--experiment",
        type=str,
        choices=['all', 'baseline', 'degraded_eval', 'naive_finetune', 
                 'fairness_adaptation', 'bn_only_ablation'],
        default='all',
        help="Which experiment to run"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override seeds with single seed (for quick testing)"
    )
    parser.add_argument(
        "--quick-test",
        action="store_true",
        help="Quick test mode (1 seed, 10 epochs)"
    )
    parser.add_argument(
        "--degradation",
        type=str,
        choices=['fog', 'low_light', 'both'],
        default='both',
        help="Which degradation type to test"
    )
    parser.add_argument(
        "--skip-checks",
        action="store_true",
        help="Skip dependency and dataset checks"
    )
    
    args = parser.parse_args()
    
    # Print header
    print("\n" + "=" * 70)
    print("FAIRNESS DEGRADATION STUDY")
    print("When Fairness Fails: Class Equity Degradation in Deployed Aerial Detectors")
    print("Authors: Luca Mascarenhas Plaster, Aldo Diaz Salazar")
    print("=" * 70)
    print(f"\nTimestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Config: {args.config}")
    print(f"Experiment: {args.experiment}")
    
    # Run checks
    if not args.skip_checks:
        print("\n--- Checking dependencies ---")
        if not check_dependencies():
            return 1
        print("All dependencies OK")
        
        print("\n--- Checking GPU ---")
        check_gpu()
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Apply quick-test overrides
    if args.quick_test:
        print("\n--- QUICK TEST MODE ---")
        config['training']['seeds'] = [42]
        config['training']['epochs_baseline'] = 10
        config['training']['epochs_finetune'] = 5
        config['adaptation']['few_shot_samples'] = 50
    
    # Apply single seed override
    if args.seed is not None:
        config['training']['seeds'] = [args.seed]
    
    # Apply degradation override
    if args.degradation != 'both':
        config['degradation']['types'] = [args.degradation]
    
    # Check dataset
    data_root = Path(config['dataset']['root'])
    if not data_root.is_absolute():
        data_root = PROJECT_ROOT / data_root
    
    if not args.skip_checks:
        print("\n--- Checking dataset ---")
        if not check_dataset(data_root):
            return 1
        print("Dataset OK")
    
    # Import training modules
    print("\n--- Initializing experiment runner ---")
    from src.training.trainer import ExperimentRunner
    from src.utils.stats import run_statistical_tests, format_statistical_report
    from src.utils.export import create_summary_report
    
    # Create runner
    runner = ExperimentRunner(args.config)
    
    # Print experiment plan
    print(f"\n--- Experiment Plan ---")
    print(f"Seeds: {config['training']['seeds']}")
    print(f"Degradation types: {config['degradation']['types']}")
    print(f"Degradation severity: {config['degradation']['severity']}")
    print(f"Baseline epochs: {config['training']['epochs_baseline']}")
    print(f"Finetune epochs: {config['training']['epochs_finetune']}")
    print(f"Few-shot samples: {config['adaptation']['few_shot_samples']}")
    
    # Run experiments
    print("\n" + "=" * 70)
    print("STARTING EXPERIMENTS")
    print("=" * 70)
    
    try:
        if args.experiment == 'all':
            results = runner.run_all_experiments()
        else:
            # Run specific experiment (simplified for single experiments)
            print(f"Running {args.experiment}...")
            results = runner.run_all_experiments()  # For now, run all
    except KeyboardInterrupt:
        print("\n\nExperiment interrupted by user.")
        print("Partial results saved to results directory.")
        return 1
    except Exception as e:
        print(f"\n\nERROR: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    # Run statistical analysis
    print("\n" + "=" * 70)
    print("STATISTICAL ANALYSIS")
    print("=" * 70)
    
    if runner.all_results:
        stats_results = run_statistical_tests(
            runner.all_results,
            baseline_experiment='degraded_eval',
            metric='tpr_disparity'
        )
        print(format_statistical_report(stats_results))
        
        # Export results
        print("\n--- Exporting results ---")
        reports = create_summary_report(
            runner.all_results,
            str(runner.results_dir)
        )
        
        print("Generated reports:")
        for report_type, path in reports.items():
            print(f"  {report_type}: {path}")
    
    # Print final summary
    print("\n" + "=" * 70)
    print("EXPERIMENT COMPLETE")
    print("=" * 70)
    print(f"\nResults saved to: {runner.results_dir}")
    print(f"Checkpoints saved to: {runner.checkpoints_dir}")
    
    # Key findings
    if runner.all_results:
        print("\n--- Key Findings ---")
        
        # Group by experiment
        from collections import defaultdict
        grouped = defaultdict(list)
        for r in runner.all_results:
            grouped[r['experiment']].append(r['tpr_disparity'])
        
        for exp, disparities in sorted(grouped.items()):
            mean_disp = np.mean(disparities)
            std_disp = np.std(disparities)
            print(f"  {exp}: TPR Disparity = {mean_disp:.4f} ± {std_disp:.4f}")
    
    print("\nDone!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
