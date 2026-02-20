#!/usr/bin/env python3
"""Data Preparation Script.

Converts VisDrone dataset to YOLO format and analyzes class distribution.
Run after download_dataset.sh

Usage:
    python scripts/prepare_data.py [--config configs/config.yaml]
"""

import sys
import argparse
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import yaml
from src.dataset.visdrone import (
    VisDroneDataset,
    convert_to_yolo_format,
    analyze_class_distribution,
    create_dataset_yaml,
    print_distribution_report,
    VISDRONE_CLASSES
)


def main():
    parser = argparse.ArgumentParser(description="Prepare VisDrone data for training")
    parser.add_argument(
        "--config", 
        type=str, 
        default=str(PROJECT_ROOT / "configs" / "config.yaml"),
        help="Path to config file"
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default=None,
        help="Override data root directory"
    )
    parser.add_argument(
        "--skip-convert",
        action="store_true",
        help="Skip YOLO format conversion"
    )
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    data_root = Path(args.data_root or config['dataset']['root'])
    if not data_root.is_absolute():
        data_root = PROJECT_ROOT / data_root
    
    print("=" * 60)
    print("VisDrone Data Preparation")
    print("=" * 60)
    print(f"Data root: {data_root}")
    print()
    
    # Check if raw data exists
    raw_dirs_exist = all(
        (data_root / f"VisDrone2019-DET-{split}" / "images").exists()
        for split in ['train', 'val']
    )
    
    if not raw_dirs_exist:
        print("ERROR: VisDrone raw data not found!")
        print("Please run: bash scripts/download_dataset.sh")
        print(f"Expected directories in: {data_root}")
        return 1
    
    # Process each split
    all_stats = {}
    output_dir = data_root / "yolo_format"
    
    for split in ['train', 'val', 'test']:
        split_dir = data_root / f"VisDrone2019-DET-{split}"
        
        if not split_dir.exists():
            print(f"\nSkipping {split} (not found)")
            continue
        
        print(f"\n{'='*60}")
        print(f"Processing {split} split")
        print(f"{'='*60}")
        
        # Load dataset
        dataset = VisDroneDataset(str(data_root), split)
        
        if len(dataset) == 0:
            print(f"  No images found in {split}")
            continue
        
        print(f"  Found {len(dataset)} images")
        
        # Analyze distribution
        analysis = analyze_class_distribution(
            dataset,
            output_path=str(output_dir / f"{split}_distribution.yaml")
        )
        all_stats[split] = analysis
        
        # Print report
        print_distribution_report(analysis)
        
        # Convert to YOLO format
        if not args.skip_convert:
            print(f"\nConverting to YOLO format...")
            convert_to_yolo_format(dataset, str(output_dir), verbose=True)
    
    # Create dataset.yaml
    print(f"\n{'='*60}")
    print("Creating dataset configuration")
    print(f"{'='*60}")
    
    yaml_path = create_dataset_yaml(str(output_dir), num_classes=10)
    print(f"Created: {yaml_path}")
    
    # Update with proper class names
    with open(yaml_path, 'r') as f:
        dataset_config = yaml.safe_load(f)
    
    dataset_config['names'] = {i: name for i, name in enumerate(VISDRONE_CLASSES)}
    
    with open(yaml_path, 'w') as f:
        yaml.dump(dataset_config, f, default_flow_style=False)
    
    # Summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    
    print("\nClass Imbalance Analysis:")
    if 'train' in all_stats:
        train_stats = all_stats['train']
        print(f"  Majority classes: {', '.join(train_stats['majority_classes'])}")
        print(f"  Minority classes: {', '.join(train_stats['minority_classes'])}")
        print(f"  Imbalance ratio: {train_stats['imbalance_ratio']:.1f}x")
    
    print("\nFairness Study Classes:")
    minority_ids = config['dataset'].get('minority_classes', [7, 2, 6])
    majority_ids = config['dataset'].get('majority_classes', [3, 0])
    print(f"  Minority (focus): {[VISDRONE_CLASSES[i] for i in minority_ids]}")
    print(f"  Majority (reference): {[VISDRONE_CLASSES[i] for i in majority_ids]}")
    
    print(f"\nOutput directory: {output_dir}")
    print("\nData preparation complete!")
    print("Run 'python scripts/run_experiments.py' to start experiments.")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
