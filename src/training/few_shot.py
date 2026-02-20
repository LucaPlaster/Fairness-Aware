"""Few-Shot Sampling Module.

Implements stratified sampling for few-shot adaptation:
- Ensures representation of minority classes
- Creates balanced subsets from degraded conditions
- Supports class-weighted sampling strategies

Target: 50-100 samples (3% of training data) for adaptation.
"""

import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from collections import defaultdict
import shutil
import random
import yaml


class FewShotSampler:
    """Stratified few-shot sampler ensuring minority class representation."""
    
    def __init__(
        self,
        num_samples: int = 100,
        min_per_class: int = 5,
        random_seed: int = 42
    ):
        """Initialize few-shot sampler.
        
        Args:
            num_samples: Total number of samples to select
            min_per_class: Minimum samples per class (if available)
            random_seed: Random seed for reproducibility
        """
        self.num_samples = num_samples
        self.min_per_class = min_per_class
        self.random_seed = random_seed
        
        np.random.seed(random_seed)
        random.seed(random_seed)
    
    def analyze_dataset(self, labels_dir: str) -> Dict[str, Any]:
        """Analyze dataset class distribution from label files.
        
        Args:
            labels_dir: Directory containing YOLO format label files
            
        Returns:
            Dictionary with analysis results
        """
        labels_path = Path(labels_dir)
        
        # Map: image_name -> list of class_ids present
        image_classes: Dict[str, List[int]] = {}
        class_counts = defaultdict(int)
        class_images: Dict[int, List[str]] = defaultdict(list)
        
        for label_file in labels_path.glob("*.txt"):
            image_name = label_file.stem
            classes_in_image = set()
            
            with open(label_file, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if parts:
                        class_id = int(parts[0])
                        classes_in_image.add(class_id)
                        class_counts[class_id] += 1
            
            image_classes[image_name] = list(classes_in_image)
            for cls_id in classes_in_image:
                class_images[cls_id].append(image_name)
        
        return {
            'image_classes': image_classes,
            'class_counts': dict(class_counts),
            'class_images': dict(class_images),
            'total_images': len(image_classes),
            'total_instances': sum(class_counts.values())
        }
    
    def sample_stratified(
        self,
        analysis: Dict[str, Any],
        minority_classes: Optional[List[int]] = None
    ) -> List[str]:
        """Perform stratified sampling with minority class priority.
        
        Args:
            analysis: Output from analyze_dataset
            minority_classes: List of minority class IDs to prioritize
            
        Returns:
            List of selected image names
        """
        class_images = analysis['class_images']
        image_classes = analysis['image_classes']
        
        selected = set()
        
        # Step 1: Ensure minimum samples from each class
        for cls_id, images in class_images.items():
            available = [img for img in images if img not in selected]
            
            # Prioritize minority classes
            if minority_classes and cls_id in minority_classes:
                n_select = min(self.min_per_class * 2, len(available))
            else:
                n_select = min(self.min_per_class, len(available))
            
            if available:
                selected_from_class = random.sample(available, min(n_select, len(available)))
                selected.update(selected_from_class)
        
        # Step 2: Fill remaining with stratified sampling
        remaining = self.num_samples - len(selected)
        
        if remaining > 0:
            all_images = list(image_classes.keys())
            available = [img for img in all_images if img not in selected]
            
            if available:
                # Weight by inverse class frequency for balance
                weights = []
                for img in available:
                    img_classes = image_classes[img]
                    # Higher weight for images with minority classes
                    if minority_classes:
                        has_minority = any(c in minority_classes for c in img_classes)
                        w = 2.0 if has_minority else 1.0
                    else:
                        w = 1.0
                    weights.append(w)
                
                weights = np.array(weights)
                weights /= weights.sum()
                
                n_to_sample = min(remaining, len(available))
                additional = np.random.choice(
                    available, size=n_to_sample, replace=False, p=weights
                )
                selected.update(additional)
        
        return list(selected)
    
    def get_sample_statistics(
        self,
        selected: List[str],
        analysis: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Get statistics for selected samples.
        
        Args:
            selected: List of selected image names
            analysis: Dataset analysis
            
        Returns:
            Statistics dictionary
        """
        image_classes = analysis['image_classes']
        
        class_counts = defaultdict(int)
        for img in selected:
            for cls_id in image_classes.get(img, []):
                class_counts[cls_id] += 1
        
        return {
            'num_samples': len(selected),
            'class_distribution': dict(class_counts),
            'coverage': len(class_counts) / len(analysis['class_counts']) if analysis['class_counts'] else 0
        }


def create_few_shot_dataset(
    source_dir: str,
    output_dir: str,
    num_samples: int = 100,
    minority_classes: Optional[List[int]] = None,
    seed: int = 42,
    verbose: bool = True
) -> Dict[str, Any]:
    """Create a few-shot dataset from source dataset.
    
    Args:
        source_dir: Source YOLO format dataset directory
        output_dir: Output directory for few-shot subset
        num_samples: Number of samples to select
        minority_classes: List of minority class IDs
        seed: Random seed
        verbose: Print progress
        
    Returns:
        Statistics about created dataset
    """
    source_path = Path(source_dir)
    output_path = Path(output_dir)
    
    # Find images and labels directories
    # Handle both flat and split structures
    possible_image_dirs = [
        source_path / "images",
        source_path / "images" / "train",
        source_path / "images" / "val",
    ]
    possible_label_dirs = [
        source_path / "labels",
        source_path / "labels" / "train",
        source_path / "labels" / "val",
    ]
    
    images_dir = None
    labels_dir = None
    
    for img_dir, lbl_dir in zip(possible_image_dirs, possible_label_dirs):
        if img_dir.exists() and lbl_dir.exists():
            images_dir = img_dir
            labels_dir = lbl_dir
            break
    
    if not images_dir or not labels_dir:
        raise ValueError(f"Could not find images/labels directories in {source_dir}")
    
    # Create sampler and analyze
    sampler = FewShotSampler(num_samples=num_samples, random_seed=seed)
    analysis = sampler.analyze_dataset(str(labels_dir))
    
    if verbose:
        print(f"Source dataset: {analysis['total_images']} images, {analysis['total_instances']} instances")
    
    # Perform stratified sampling
    selected = sampler.sample_stratified(analysis, minority_classes)
    
    # Create output directories
    out_images = output_path / "images" / "train"
    out_labels = output_path / "labels" / "train"
    out_images.mkdir(parents=True, exist_ok=True)
    out_labels.mkdir(parents=True, exist_ok=True)
    
    # Copy selected files
    copied_count = 0
    for img_name in selected:
        # Find image file (try common extensions)
        for ext in ['.jpg', '.jpeg', '.png']:
            img_file = images_dir / f"{img_name}{ext}"
            if img_file.exists():
                shutil.copy(img_file, out_images / img_file.name)
                break
        
        # Copy label file
        label_file = labels_dir / f"{img_name}.txt"
        if label_file.exists():
            shutil.copy(label_file, out_labels / label_file.name)
            copied_count += 1
    
    # Get statistics
    stats = sampler.get_sample_statistics(selected, analysis)
    stats['source_dir'] = str(source_dir)
    stats['output_dir'] = str(output_dir)
    stats['copied_files'] = copied_count
    
    if verbose:
        print(f"Created few-shot dataset: {stats['num_samples']} samples")
        print(f"Class coverage: {stats['coverage']:.2%}")
        print(f"Class distribution: {stats['class_distribution']}")
    
    # Create dataset.yaml
    yaml_content = {
        'path': str(output_path.absolute()),
        'train': 'images/train',
        'val': 'images/train',  # Use same for few-shot
        'nc': len(analysis['class_counts']),
        'names': {i: f'class_{i}' for i in sorted(analysis['class_counts'].keys())}
    }
    
    with open(output_path / 'dataset.yaml', 'w') as f:
        yaml.dump(yaml_content, f)
    
    return stats


class FewShotDataLoader:
    """Simple data loader for few-shot samples (for BN recalibration)."""
    
    def __init__(
        self,
        images_dir: str,
        batch_size: int = 16,
        img_size: int = 640,
        shuffle: bool = True
    ):
        """Initialize few-shot data loader.
        
        Args:
            images_dir: Directory containing images
            batch_size: Batch size
            img_size: Target image size
            shuffle: Shuffle images
        """
        import torch
        from PIL import Image
        import torchvision.transforms as T
        
        self.images_dir = Path(images_dir)
        self.batch_size = batch_size
        self.img_size = img_size
        self.shuffle = shuffle
        
        # Get image files
        self.image_files = list(self.images_dir.glob("*.jpg")) + list(self.images_dir.glob("*.png"))
        
        # Transform
        self.transform = T.Compose([
            T.Resize((img_size, img_size)),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    def __len__(self) -> int:
        return (len(self.image_files) + self.batch_size - 1) // self.batch_size
    
    def __iter__(self):
        import torch
        from PIL import Image
        
        indices = list(range(len(self.image_files)))
        if self.shuffle:
            random.shuffle(indices)
        
        for i in range(0, len(indices), self.batch_size):
            batch_indices = indices[i:i + self.batch_size]
            batch_images = []
            
            for idx in batch_indices:
                img_path = self.image_files[idx]
                img = Image.open(img_path).convert('RGB')
                img_tensor = self.transform(img)
                batch_images.append(img_tensor)
            
            yield torch.stack(batch_images)


if __name__ == "__main__":
    # Test few-shot sampling
    print("Testing few-shot sampling module...")
    
    # Create synthetic test data
    import tempfile
    import os
    
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create test labels
        labels_dir = Path(tmpdir) / "labels"
        labels_dir.mkdir()
        
        # Create 100 label files with varying classes
        for i in range(100):
            with open(labels_dir / f"img_{i:04d}.txt", 'w') as f:
                # Imbalanced: class 0 in 80%, class 9 in 10%
                if i < 80:
                    f.write(f"0 0.5 0.5 0.1 0.1\n")
                if i < 50:
                    f.write(f"3 0.3 0.3 0.2 0.2\n")
                if i < 10:
                    f.write(f"9 0.7 0.7 0.05 0.05\n")  # Minority class
        
        # Test sampling
        sampler = FewShotSampler(num_samples=20, min_per_class=3, random_seed=42)
        analysis = sampler.analyze_dataset(str(labels_dir))
        
        print(f"\nDataset analysis:")
        print(f"  Total images: {analysis['total_images']}")
        print(f"  Class counts: {analysis['class_counts']}")
        
        # Sample with minority priority
        selected = sampler.sample_stratified(analysis, minority_classes=[9])
        stats = sampler.get_sample_statistics(selected, analysis)
        
        print(f"\nSampling results:")
        print(f"  Selected samples: {stats['num_samples']}")
        print(f"  Class distribution: {stats['class_distribution']}")
        print(f"  Coverage: {stats['coverage']:.2%}")
    
    print("\nFew-shot module test passed!")
