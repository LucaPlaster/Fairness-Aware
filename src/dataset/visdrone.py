"""VisDrone Dataset Loader and YOLO Format Converter.

Handles VisDrone-DET dataset loading, parsing, and conversion to YOLO format.
Provides class distribution analysis for fairness studies.

VisDrone Classes (10 total):
    0: pedestrian, 1: people, 2: bicycle, 3: car, 4: van,
    5: truck, 6: tricycle, 7: awning-tricycle, 8: bus, 9: motor

Minority classes: awning-tricycle, bicycle, tricycle
Majority classes: car, pedestrian
"""

import os
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from collections import Counter
import numpy as np
from PIL import Image
import yaml
from tqdm import tqdm


# VisDrone class names
VISDRONE_CLASSES = [
    "pedestrian",      # 0
    "people",          # 1
    "bicycle",         # 2
    "car",             # 3
    "van",             # 4
    "truck",           # 5
    "tricycle",        # 6
    "awning-tricycle", # 7
    "bus",             # 8
    "motor",           # 9
]

# VisDrone original format uses 0 for ignored, 11 for others
# We remap: original 1-10 -> 0-9
VISDRONE_ID_REMAP = {i: i - 1 for i in range(1, 11)}


class VisDroneDataset:
    """VisDrone-DET Dataset handler with YOLO format support."""
    
    def __init__(self, root: str, split: str = "train"):
        """Initialize VisDrone dataset.
        
        Args:
            root: Root directory of VisDrone dataset
            split: Dataset split ('train', 'val', 'test')
        """
        self.root = Path(root)
        self.split = split
        
        # VisDrone directory structure
        self.images_dir = self.root / f"VisDrone2019-DET-{split}" / "images"
        self.annotations_dir = self.root / f"VisDrone2019-DET-{split}" / "annotations"
        
        self.image_files: List[Path] = []
        self.annotations: Dict[str, List[dict]] = {}
        
        if self.images_dir.exists():
            self._load_dataset()
    
    def _load_dataset(self) -> None:
        """Load image paths and annotations."""
        self.image_files = sorted(self.images_dir.glob("*.jpg"))
        
        for img_path in self.image_files:
            ann_path = self.annotations_dir / f"{img_path.stem}.txt"
            if ann_path.exists():
                self.annotations[img_path.stem] = self._parse_annotation(ann_path)
    
    def _parse_annotation(self, ann_path: Path) -> List[dict]:
        """Parse VisDrone annotation file.
        
        VisDrone format: <bbox_left>,<bbox_top>,<bbox_width>,<bbox_height>,
                         <score>,<object_category>,<truncation>,<occlusion>
        
        Args:
            ann_path: Path to annotation file
            
        Returns:
            List of annotation dictionaries
        """
        annotations = []
        with open(ann_path, 'r') as f:
            for line in f:
                parts = line.strip().split(',')
                if len(parts) >= 6:
                    bbox_left = int(parts[0])
                    bbox_top = int(parts[1])
                    bbox_width = int(parts[2])
                    bbox_height = int(parts[3])
                    category_id = int(parts[5])
                    
                    # Skip ignored regions (0) and others (11)
                    if category_id in VISDRONE_ID_REMAP:
                        annotations.append({
                            'bbox': [bbox_left, bbox_top, bbox_width, bbox_height],
                            'category_id': VISDRONE_ID_REMAP[category_id],
                            'class_name': VISDRONE_CLASSES[VISDRONE_ID_REMAP[category_id]]
                        })
        return annotations
    
    def __len__(self) -> int:
        return len(self.image_files)
    
    def __getitem__(self, idx: int) -> Tuple[Path, List[dict]]:
        img_path = self.image_files[idx]
        annotations = self.annotations.get(img_path.stem, [])
        return img_path, annotations
    
    def get_class_counts(self) -> Counter:
        """Count instances per class across the dataset."""
        counts = Counter()
        for anns in self.annotations.values():
            for ann in anns:
                counts[ann['category_id']] += 1
        return counts


def convert_to_yolo_format(
    dataset: VisDroneDataset,
    output_dir: str,
    verbose: bool = True
) -> None:
    """Convert VisDrone annotations to YOLO format.
    
    YOLO format: <class_id> <x_center> <y_center> <width> <height>
    All values normalized to [0, 1]
    
    Args:
        dataset: VisDrone dataset instance
        output_dir: Output directory for YOLO format data
        verbose: Print progress information
    """
    output_path = Path(output_dir)
    images_out = output_path / "images" / dataset.split
    labels_out = output_path / "labels" / dataset.split
    
    images_out.mkdir(parents=True, exist_ok=True)
    labels_out.mkdir(parents=True, exist_ok=True)
    
    iterator = tqdm(dataset.image_files, desc=f"Converting {dataset.split}") if verbose else dataset.image_files
    
    for img_path in iterator:
        # Get image dimensions
        with Image.open(img_path) as img:
            img_width, img_height = img.size
        
        # Copy image
        shutil.copy(img_path, images_out / img_path.name)
        
        # Convert annotations
        annotations = dataset.annotations.get(img_path.stem, [])
        yolo_lines = []
        
        for ann in annotations:
            bbox = ann['bbox']
            class_id = ann['category_id']
            
            # Convert to YOLO format (center x, center y, width, height, normalized)
            x_center = (bbox[0] + bbox[2] / 2) / img_width
            y_center = (bbox[1] + bbox[3] / 2) / img_height
            width = bbox[2] / img_width
            height = bbox[3] / img_height
            
            # Clip to [0, 1]
            x_center = np.clip(x_center, 0, 1)
            y_center = np.clip(y_center, 0, 1)
            width = np.clip(width, 0, 1)
            height = np.clip(height, 0, 1)
            
            yolo_lines.append(f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")
        
        # Write label file
        label_path = labels_out / f"{img_path.stem}.txt"
        with open(label_path, 'w') as f:
            f.write('\n'.join(yolo_lines))


def analyze_class_distribution(
    dataset: VisDroneDataset,
    output_path: Optional[str] = None
) -> Dict[str, any]:
    """Analyze class distribution for fairness study.
    
    Identifies minority and majority classes based on instance counts.
    Computes imbalance ratio and statistical summaries.
    
    Args:
        dataset: VisDrone dataset instance
        output_path: Optional path to save analysis results
        
    Returns:
        Dictionary with distribution analysis
    """
    counts = dataset.get_class_counts()
    total = sum(counts.values())
    
    # Compute statistics
    class_stats = {}
    for class_id in range(len(VISDRONE_CLASSES)):
        count = counts.get(class_id, 0)
        class_stats[VISDRONE_CLASSES[class_id]] = {
            'class_id': class_id,
            'count': count,
            'percentage': count / total * 100 if total > 0 else 0
        }
    
    # Sort by count for ranking
    sorted_classes = sorted(class_stats.items(), key=lambda x: x[1]['count'], reverse=True)
    
    # Identify minority (bottom 30%) and majority (top 30%) classes
    n_classes = len(sorted_classes)
    minority_threshold = int(0.3 * n_classes)
    majority_threshold = n_classes - minority_threshold
    
    majority_classes = [c[0] for c in sorted_classes[:minority_threshold]]
    minority_classes = [c[0] for c in sorted_classes[majority_threshold:]]
    
    # Compute imbalance ratio
    max_count = sorted_classes[0][1]['count'] if sorted_classes else 1
    min_count = sorted_classes[-1][1]['count'] if sorted_classes else 1
    imbalance_ratio = max_count / max(min_count, 1)
    
    analysis = {
        'total_instances': total,
        'num_images': len(dataset),
        'class_statistics': class_stats,
        'majority_classes': majority_classes,
        'minority_classes': minority_classes,
        'imbalance_ratio': imbalance_ratio,
        'class_ranking': [(c[0], c[1]['count']) for c in sorted_classes]
    }
    
    if output_path:
        with open(output_path, 'w') as f:
            yaml.dump(analysis, f, default_flow_style=False)
    
    return analysis


def create_dataset_yaml(
    output_dir: str,
    num_classes: int = 10
) -> str:
    """Create YOLO dataset configuration file.
    
    Args:
        output_dir: Dataset output directory
        num_classes: Number of classes
        
    Returns:
        Path to created yaml file
    """
    output_path = Path(output_dir)
    
    config = {
        'path': str(output_path.absolute()),
        'train': 'images/train',
        'val': 'images/val',
        'test': 'images/test',
        'names': {i: name for i, name in enumerate(VISDRONE_CLASSES)},
        'nc': num_classes
    }
    
    yaml_path = output_path / 'dataset.yaml'
    with open(yaml_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)
    
    return str(yaml_path)


def print_distribution_report(analysis: Dict) -> None:
    """Print formatted distribution analysis report.
    
    Args:
        analysis: Analysis dictionary from analyze_class_distribution
    """
    print("\n" + "=" * 60)
    print("VisDrone Class Distribution Analysis")
    print("=" * 60)
    print(f"\nTotal images: {analysis['num_images']}")
    print(f"Total instances: {analysis['total_instances']}")
    print(f"Imbalance ratio: {analysis['imbalance_ratio']:.2f}")
    
    print("\nClass Distribution (sorted by count):")
    print("-" * 40)
    for class_name, count in analysis['class_ranking']:
        stats = analysis['class_statistics'][class_name]
        bar = '█' * int(stats['percentage'] / 2)
        print(f"  {class_name:15s}: {count:6d} ({stats['percentage']:5.2f}%) {bar}")
    
    print(f"\nMajority classes: {', '.join(analysis['majority_classes'])}")
    print(f"Minority classes: {', '.join(analysis['minority_classes'])}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    # Example usage
    import sys
    
    if len(sys.argv) > 1:
        root_dir = sys.argv[1]
    else:
        root_dir = "./data/visdrone"
    
    for split in ['train', 'val', 'test']:
        print(f"\nProcessing {split} split...")
        dataset = VisDroneDataset(root_dir, split)
        
        if len(dataset) > 0:
            analysis = analyze_class_distribution(dataset)
            print_distribution_report(analysis)
            
            # Convert to YOLO format
            convert_to_yolo_format(dataset, f"{root_dir}/yolo_format")
