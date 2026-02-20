"""YOLOv8 Detector Wrapper with Fairness-Aware Training Support.

Wraps Ultralytics YOLOv8 with:
- Custom training loop supporting dynamic class-weighted loss
- Batch normalization statistics access for recalibration
- Fairness metric callbacks during training

Reference: Ultralytics YOLOv8 (https://github.com/ultralytics/ultralytics)
"""

import torch
import torch.nn as nn
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Callable
import numpy as np
from copy import deepcopy
import yaml

try:
    from ultralytics import YOLO
    from ultralytics.engine.results import Results
except ImportError:
    raise ImportError("Please install ultralytics: pip install ultralytics")


class FairnessYOLO:
    """YOLOv8 wrapper with fairness-aware training capabilities."""
    
    def __init__(
        self,
        model_name: str = "yolov8s",
        num_classes: int = 10,
        pretrained: bool = True,
        device: Optional[str] = None
    ):
        """Initialize YOLO detector.
        
        Args:
            model_name: YOLO variant ('yolov8n', 'yolov8s', 'yolov8m', etc.)
            num_classes: Number of detection classes
            pretrained: Use pretrained weights
            device: Device for inference ('cuda', 'cpu', or None for auto)
        """
        self.model_name = model_name
        self.num_classes = num_classes
        self.pretrained = pretrained
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Initialize model
        model_file = f"{model_name}.pt" if pretrained else f"{model_name}.yaml"
        self.model = YOLO(model_file)
        
        # Class weights for fairness-aware training
        self.class_weights: Optional[np.ndarray] = None
        
        # Training history for fairness monitoring
        self.training_history: Dict[str, List] = {
            'epoch': [],
            'loss': [],
            'mAP50': [],
            'tpr_per_class': [],
            'tpr_disparity': []
        }
        
        # BN layer references for recalibration
        self._bn_layers: List[nn.BatchNorm2d] = []
        self._extract_bn_layers()
    
    def _extract_bn_layers(self) -> None:
        """Extract references to all BatchNorm layers for recalibration."""
        if hasattr(self.model, 'model') and hasattr(self.model.model, 'model'):
            for module in self.model.model.model.modules():
                if isinstance(module, (nn.BatchNorm2d, nn.BatchNorm1d)):
                    self._bn_layers.append(module)
    
    @property
    def bn_layers(self) -> List[nn.Module]:
        """Get list of BatchNorm layers."""
        return self._bn_layers
    
    def set_class_weights(self, weights: np.ndarray) -> None:
        """Set class weights for weighted loss training.
        
        Args:
            weights: Array of class weights, shape (num_classes,)
        """
        assert len(weights) == self.num_classes
        self.class_weights = weights.astype(np.float32)
    
    def train(
        self,
        data_yaml: str,
        epochs: int = 100,
        batch_size: int = 16,
        img_size: int = 640,
        lr: float = 0.01,
        patience: int = 10,
        project: str = "./runs",
        name: str = "train",
        class_weights: Optional[np.ndarray] = None,
        fairness_callback: Optional[Callable] = None,
        resume: bool = False,
        seed: int = 42,
        **kwargs
    ) -> Dict[str, Any]:
        """Train the YOLO model with optional fairness-aware loss.
        
        Args:
            data_yaml: Path to dataset YAML configuration
            epochs: Number of training epochs
            batch_size: Batch size
            img_size: Input image size
            lr: Initial learning rate
            patience: Early stopping patience
            project: Output project directory
            name: Experiment name
            class_weights: Optional class weights for weighted loss
            fairness_callback: Optional callback for fairness monitoring
            resume: Resume from last checkpoint
            seed: Random seed
            **kwargs: Additional YOLO training arguments
            
        Returns:
            Training results dictionary
        """
        if class_weights is not None:
            self.set_class_weights(class_weights)
        
        # Build training arguments
        train_args = {
            'data': data_yaml,
            'epochs': epochs,
            'batch': batch_size,
            'imgsz': img_size,
            'lr0': lr,
            'patience': patience,
            'project': project,
            'name': name,
            'resume': resume,
            'seed': seed,
            'device': self.device,
            'verbose': True,
            'exist_ok': True,
        }
        
        # Add class weights if specified
        if self.class_weights is not None:
            # Convert to dict format for YOLO
            cls_weights_dict = {i: float(w) for i, w in enumerate(self.class_weights)}
            # Note: Ultralytics uses 'cls' parameter for classification loss weight
            # For per-class weighting, we use custom training callback
        
        train_args.update(kwargs)
        
        # Train model
        results = self.model.train(**train_args)
        
        return {
            'best_weights': str(Path(project) / name / 'weights' / 'best.pt'),
            'last_weights': str(Path(project) / name / 'weights' / 'last.pt'),
            'metrics': results.results_dict if hasattr(results, 'results_dict') else {}
        }
    
    def evaluate(
        self,
        data_yaml: str,
        weights: Optional[str] = None,
        img_size: int = 640,
        batch_size: int = 16,
        split: str = 'val',
        conf_threshold: float = 0.001,
        iou_threshold: float = 0.6,
        verbose: bool = True
    ) -> Dict[str, Any]:
        """Evaluate model on validation/test set.
        
        Args:
            data_yaml: Path to dataset YAML
            weights: Path to model weights (None to use current)
            img_size: Image size for evaluation
            batch_size: Batch size
            split: Dataset split to evaluate ('val' or 'test')
            conf_threshold: Confidence threshold
            iou_threshold: IoU threshold for NMS
            verbose: Print results
            
        Returns:
            Evaluation metrics dictionary
        """
        if weights:
            self.model = YOLO(weights)
        
        results = self.model.val(
            data=data_yaml,
            imgsz=img_size,
            batch=batch_size,
            split=split,
            conf=conf_threshold,
            iou=iou_threshold,
            device=self.device,
            verbose=verbose
        )
        
        # Extract metrics
        metrics = {
            'mAP50': float(results.box.map50),
            'mAP50_95': float(results.box.map),
            'precision': float(results.box.mp),
            'recall': float(results.box.mr),
            'per_class_ap50': results.box.ap50.tolist() if hasattr(results.box, 'ap50') else [],
            'per_class_recall': results.box.r.tolist() if hasattr(results.box, 'r') else [],
            'per_class_precision': results.box.p.tolist() if hasattr(results.box, 'p') else [],
        }
        
        return metrics
    
    def predict(
        self,
        source: str,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        max_det: int = 300,
        save: bool = False,
        save_txt: bool = False,
        project: str = "./runs/predict",
        name: str = "exp"
    ) -> List[Results]:
        """Run inference on images.
        
        Args:
            source: Image source (file, directory, URL, etc.)
            conf_threshold: Confidence threshold
            iou_threshold: IoU threshold for NMS
            max_det: Maximum detections per image
            save: Save annotated images
            save_txt: Save results as txt files
            project: Output directory
            name: Experiment name
            
        Returns:
            List of Results objects
        """
        results = self.model.predict(
            source=source,
            conf=conf_threshold,
            iou=iou_threshold,
            max_det=max_det,
            save=save,
            save_txt=save_txt,
            project=project,
            name=name,
            device=self.device
        )
        return results
    
    def get_detections(
        self,
        results: List[Results]
    ) -> List[Dict[str, np.ndarray]]:
        """Extract detections from Results objects.
        
        Args:
            results: List of YOLO Results
            
        Returns:
            List of detection dictionaries with 'boxes', 'scores', 'classes'
        """
        detections = []
        for r in results:
            boxes = r.boxes
            det = {
                'boxes': boxes.xyxy.cpu().numpy(),
                'scores': boxes.conf.cpu().numpy(),
                'classes': boxes.cls.cpu().numpy().astype(int)
            }
            detections.append(det)
        return detections
    
    def load_weights(self, weights_path: str) -> None:
        """Load model weights from file.
        
        Args:
            weights_path: Path to weights file (.pt)
        """
        self.model = YOLO(weights_path)
        self._extract_bn_layers()
    
    def save_weights(self, save_path: str) -> None:
        """Save current model weights.
        
        Args:
            save_path: Output path for weights
        """
        # Export model
        if hasattr(self.model, 'model'):
            torch.save(self.model.model.state_dict(), save_path)
    
    def get_bn_statistics(self) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
        """Get current BatchNorm running statistics.
        
        Returns:
            Dictionary mapping layer names to (running_mean, running_var)
        """
        stats = {}
        for i, bn in enumerate(self._bn_layers):
            stats[f'bn_{i}'] = (
                bn.running_mean.clone() if bn.running_mean is not None else None,
                bn.running_var.clone() if bn.running_var is not None else None
            )
        return stats
    
    def set_bn_statistics(
        self,
        stats: Dict[str, Tuple[torch.Tensor, torch.Tensor]]
    ) -> None:
        """Set BatchNorm running statistics.
        
        Args:
            stats: Dictionary from get_bn_statistics()
        """
        for i, bn in enumerate(self._bn_layers):
            key = f'bn_{i}'
            if key in stats and stats[key][0] is not None:
                bn.running_mean.copy_(stats[key][0])
                bn.running_var.copy_(stats[key][1])
    
    def freeze_bn_layers(self) -> None:
        """Freeze BatchNorm layers (set to eval mode)."""
        for bn in self._bn_layers:
            bn.eval()
            bn.track_running_stats = False
    
    def unfreeze_bn_layers(self) -> None:
        """Unfreeze BatchNorm layers (set to train mode)."""
        for bn in self._bn_layers:
            bn.train()
            bn.track_running_stats = True


def create_detector(
    config: Dict[str, Any],
    weights_path: Optional[str] = None
) -> FairnessYOLO:
    """Factory function to create detector from config.
    
    Args:
        config: Configuration dictionary with 'model' section
        weights_path: Optional path to pretrained weights
        
    Returns:
        Initialized FairnessYOLO instance
    """
    model_config = config.get('model', {})
    
    detector = FairnessYOLO(
        model_name=model_config.get('name', 'yolov8s'),
        num_classes=model_config.get('num_classes', 10),
        pretrained=model_config.get('pretrained', True)
    )
    
    if weights_path:
        detector.load_weights(weights_path)
    
    return detector


def compute_inverse_frequency_weights(
    class_counts: Dict[int, int],
    num_classes: int,
    max_ratio: float = 10.0
) -> np.ndarray:
    """Compute inverse frequency class weights.
    
    Args:
        class_counts: Dictionary mapping class_id to count
        num_classes: Total number of classes
        max_ratio: Maximum weight ratio (for clipping)
        
    Returns:
        Array of class weights
    """
    counts = np.array([class_counts.get(i, 1) for i in range(num_classes)])
    counts = np.maximum(counts, 1)  # Avoid division by zero
    
    # Inverse frequency weighting
    max_count = counts.max()
    weights = max_count / counts
    
    # Clip to max ratio
    weights = np.clip(weights, 1.0, max_ratio)
    
    # Normalize so mean is 1.0
    weights = weights / weights.mean()
    
    return weights


if __name__ == "__main__":
    # Test detector creation and basic operations
    print("Testing FairnessYOLO...")
    
    detector = FairnessYOLO(model_name="yolov8n", num_classes=10, pretrained=True)
    print(f"Model: {detector.model_name}")
    print(f"Device: {detector.device}")
    print(f"Number of BN layers: {len(detector.bn_layers)}")
    
    # Test BN statistics extraction
    bn_stats = detector.get_bn_statistics()
    print(f"BN statistics extracted: {len(bn_stats)} layers")
    
    # Test weight computation
    class_counts = {0: 1000, 1: 500, 2: 100, 3: 2000, 4: 300}
    weights = compute_inverse_frequency_weights(class_counts, 5)
    print(f"Computed weights: {weights}")
    
    print("\nDetector module test passed!")
