"""Fairness-Preserving Adaptation Module.

Implements adaptation strategies for maintaining fairness under distribution shift:
- Batch Normalization statistics recalibration
- Dynamic loss reweighting based on TPR disparity
- Combined fairness-preserving protocol

Key insight: Environmental stress (fog, low-light) causes asymmetric degradation
where minority classes suffer disproportionate recall losses.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Optional, Tuple, Any, Callable
from pathlib import Path
from tqdm import tqdm
import copy


class BNRecalibration:
    """Batch Normalization statistics recalibration for domain adaptation.
    
    Updates BN running statistics using few-shot samples from target domain
    while keeping model weights frozen.
    
    Reference: Li et al., "Revisiting Batch Normalization for Practical 
    Domain Adaptation" (ICLR 2017)
    """
    
    def __init__(
        self,
        model: nn.Module,
        momentum: float = 0.1,
        num_batches: int = 10
    ):
        """Initialize BN recalibration.
        
        Args:
            model: PyTorch model with BN layers
            momentum: BN momentum for statistics update
            num_batches: Number of batches for recalibration
        """
        self.model = model
        self.momentum = momentum
        self.num_batches = num_batches
        
        # Store original BN statistics
        self.original_bn_stats: Dict[str, Tuple] = {}
        self._store_original_stats()
    
    def _store_original_stats(self) -> None:
        """Store original BN running statistics for potential restoration."""
        for name, module in self.model.named_modules():
            if isinstance(module, (nn.BatchNorm2d, nn.BatchNorm1d)):
                self.original_bn_stats[name] = (
                    module.running_mean.clone() if module.running_mean is not None else None,
                    module.running_var.clone() if module.running_var is not None else None
                )
    
    def restore_original_stats(self) -> None:
        """Restore original BN statistics (undo recalibration)."""
        for name, module in self.model.named_modules():
            if isinstance(module, (nn.BatchNorm2d, nn.BatchNorm1d)) and name in self.original_bn_stats:
                mean, var = self.original_bn_stats[name]
                if mean is not None:
                    module.running_mean.copy_(mean)
                    module.running_var.copy_(var)
    
    def recalibrate(
        self,
        dataloader: Any,
        verbose: bool = True
    ) -> Dict[str, Any]:
        """Recalibrate BN statistics using target domain data.
        
        Args:
            dataloader: DataLoader with target domain images
            verbose: Show progress
            
        Returns:
            Dictionary with recalibration statistics
        """
        device = next(self.model.parameters()).device
        
        # Reset BN statistics
        for module in self.model.modules():
            if isinstance(module, (nn.BatchNorm2d, nn.BatchNorm1d)):
                module.reset_running_stats()
                module.momentum = self.momentum
        
        # Set model to train mode for BN update, but freeze weights
        self.model.train()
        
        # Freeze all parameters
        for param in self.model.parameters():
            param.requires_grad = False
        
        batch_count = 0
        mean_changes = []
        
        iterator = tqdm(dataloader, desc="BN Recalibration") if verbose else dataloader
        
        with torch.no_grad():
            for batch in iterator:
                if batch_count >= self.num_batches:
                    break
                
                # Handle different batch formats
                if isinstance(batch, (list, tuple)):
                    images = batch[0]
                else:
                    images = batch
                
                images = images.to(device)
                
                # Forward pass to update BN statistics
                _ = self.model(images)
                batch_count += 1
        
        # Compute statistics change
        for name, module in self.model.named_modules():
            if isinstance(module, (nn.BatchNorm2d, nn.BatchNorm1d)) and name in self.original_bn_stats:
                orig_mean, _ = self.original_bn_stats[name]
                if orig_mean is not None and module.running_mean is not None:
                    change = (module.running_mean - orig_mean).abs().mean().item()
                    mean_changes.append(change)
        
        # Set back to eval mode
        self.model.eval()
        
        return {
            'batches_processed': batch_count,
            'mean_statistic_change': np.mean(mean_changes) if mean_changes else 0,
            'max_statistic_change': np.max(mean_changes) if mean_changes else 0
        }


class DynamicLossReweighting:
    """Dynamic class weight adjustment based on TPR disparity.
    
    Increases loss weight for classes with lower TPR to promote fairness.
    Implements adaptive reweighting during training.
    """
    
    def __init__(
        self,
        num_classes: int,
        alpha: float = 0.5,
        target_tpr: float = 0.85,
        max_weight_ratio: float = 10.0,
        momentum: float = 0.9
    ):
        """Initialize dynamic reweighting.
        
        Args:
            num_classes: Number of classes
            alpha: Weight for TPR-based adjustment (vs frequency-based)
            target_tpr: Target TPR for all classes
            max_weight_ratio: Maximum ratio between highest and lowest weight
            momentum: Momentum for weight smoothing
        """
        self.num_classes = num_classes
        self.alpha = alpha
        self.target_tpr = target_tpr
        self.max_weight_ratio = max_weight_ratio
        self.momentum = momentum
        
        # Initialize weights
        self.frequency_weights = np.ones(num_classes, dtype=np.float32)
        self.tpr_weights = np.ones(num_classes, dtype=np.float32)
        self.combined_weights = np.ones(num_classes, dtype=np.float32)
        
        # History for analysis
        self.weight_history: List[np.ndarray] = []
        self.tpr_history: List[Dict[int, float]] = []
    
    def set_frequency_weights(self, class_counts: Dict[int, int]) -> None:
        """Set initial weights based on class frequency.
        
        Args:
            class_counts: Dictionary mapping class_id to count
        """
        counts = np.array([class_counts.get(i, 1) for i in range(self.num_classes)])
        counts = np.maximum(counts, 1)
        
        max_count = counts.max()
        self.frequency_weights = max_count / counts
        self.frequency_weights = np.clip(self.frequency_weights, 1.0, self.max_weight_ratio)
        
        # Normalize
        self.frequency_weights /= self.frequency_weights.mean()
        
        # Initialize combined weights
        self._update_combined_weights()
    
    def update_from_tpr(self, tpr_per_class: Dict[int, float]) -> np.ndarray:
        """Update weights based on current TPR values.
        
        Args:
            tpr_per_class: Dictionary mapping class_id to TPR
            
        Returns:
            Updated combined weights
        """
        self.tpr_history.append(tpr_per_class.copy())
        
        # Compute TPR-based weights (inverse of performance gap)
        for cls_id in range(self.num_classes):
            tpr = tpr_per_class.get(cls_id, self.target_tpr)
            
            # Classes below target get higher weight
            gap = self.target_tpr - tpr
            adjustment = 1.0 + max(0, gap) * 2  # Scale factor
            
            # Smooth update with momentum
            self.tpr_weights[cls_id] = (
                self.momentum * self.tpr_weights[cls_id] +
                (1 - self.momentum) * adjustment
            )
        
        # Normalize TPR weights
        self.tpr_weights /= self.tpr_weights.mean()
        
        # Clip
        self.tpr_weights = np.clip(self.tpr_weights, 1.0 / self.max_weight_ratio, self.max_weight_ratio)
        
        self._update_combined_weights()
        self.weight_history.append(self.combined_weights.copy())
        
        return self.combined_weights
    
    def _update_combined_weights(self) -> None:
        """Combine frequency and TPR weights."""
        self.combined_weights = (
            (1 - self.alpha) * self.frequency_weights +
            self.alpha * self.tpr_weights
        )
        
        # Normalize and clip
        self.combined_weights /= self.combined_weights.mean()
        self.combined_weights = np.clip(
            self.combined_weights,
            1.0 / self.max_weight_ratio,
            self.max_weight_ratio
        )
    
    def get_weights(self) -> np.ndarray:
        """Get current combined weights."""
        return self.combined_weights.copy()
    
    def get_weight_dict(self) -> Dict[int, float]:
        """Get weights as dictionary."""
        return {i: float(w) for i, w in enumerate(self.combined_weights)}


class FairnessAdapter:
    """Combined fairness-preserving adaptation protocol.
    
    Integrates BN recalibration with dynamic loss reweighting
    for comprehensive fairness preservation under domain shift.
    """
    
    def __init__(
        self,
        model: nn.Module,
        num_classes: int,
        config: Dict[str, Any]
    ):
        """Initialize fairness adapter.
        
        Args:
            model: PyTorch model
            num_classes: Number of classes
            config: Configuration dictionary
        """
        self.model = model
        self.num_classes = num_classes
        self.config = config
        
        adaptation_config = config.get('adaptation', {})
        
        # Initialize components
        self.bn_recalibrator = BNRecalibration(
            model,
            momentum=adaptation_config.get('bn_momentum', 0.1),
            num_batches=adaptation_config.get('few_shot_samples', 100) // config.get('training', {}).get('batch_size', 16)
        )
        
        self.loss_reweighter = DynamicLossReweighting(
            num_classes=num_classes,
            alpha=adaptation_config.get('loss_reweight_alpha', 0.5),
            target_tpr=adaptation_config.get('tpr_target', 0.85),
            max_weight_ratio=adaptation_config.get('max_weight_ratio', 10.0)
        )
        
        # Adaptation state
        self.is_adapted = False
        self.adaptation_stats: Dict[str, Any] = {}
    
    def adapt(
        self,
        few_shot_dataloader: Any,
        initial_tpr: Dict[int, float],
        class_counts: Optional[Dict[int, int]] = None,
        bn_only: bool = False,
        verbose: bool = True
    ) -> Dict[str, Any]:
        """Perform fairness-preserving adaptation.
        
        Args:
            few_shot_dataloader: DataLoader with few-shot target domain samples
            initial_tpr: Initial TPR per class (from degraded evaluation)
            class_counts: Optional class counts for frequency weighting
            bn_only: Only perform BN recalibration (ablation)
            verbose: Show progress
            
        Returns:
            Adaptation statistics
        """
        stats = {'bn_only': bn_only}
        
        # Step 1: BN Recalibration
        if verbose:
            print("Step 1: BN Statistics Recalibration...")
        
        bn_stats = self.bn_recalibrator.recalibrate(few_shot_dataloader, verbose)
        stats['bn_recalibration'] = bn_stats
        
        # Step 2: Dynamic Loss Reweighting (unless BN-only ablation)
        if not bn_only:
            if verbose:
                print("Step 2: Dynamic Loss Reweighting...")
            
            if class_counts:
                self.loss_reweighter.set_frequency_weights(class_counts)
            
            weights = self.loss_reweighter.update_from_tpr(initial_tpr)
            stats['loss_weights'] = weights.tolist()
            stats['weight_dict'] = self.loss_reweighter.get_weight_dict()
        
        self.is_adapted = True
        self.adaptation_stats = stats
        
        return stats
    
    def get_adapted_weights(self) -> np.ndarray:
        """Get adapted class weights for training."""
        return self.loss_reweighter.get_weights()
    
    def reset_adaptation(self) -> None:
        """Reset to pre-adaptation state."""
        self.bn_recalibrator.restore_original_stats()
        self.loss_reweighter.tpr_weights = np.ones(self.num_classes, dtype=np.float32)
        self.loss_reweighter._update_combined_weights()
        self.is_adapted = False
        self.adaptation_stats = {}


def compute_adaptation_improvement(
    baseline_metrics: Dict[str, Any],
    adapted_metrics: Dict[str, Any]
) -> Dict[str, float]:
    """Compute improvement metrics from adaptation.
    
    Args:
        baseline_metrics: Metrics before adaptation
        adapted_metrics: Metrics after adaptation
        
    Returns:
        Dictionary with improvement values
    """
    baseline_disparity = baseline_metrics.get('tpr_disparity', 0)
    adapted_disparity = adapted_metrics.get('tpr_disparity', 0)
    
    baseline_map = baseline_metrics.get('mAP50', 0)
    adapted_map = adapted_metrics.get('mAP50', 0)
    
    disparity_reduction = baseline_disparity - adapted_disparity
    disparity_reduction_pct = (disparity_reduction / max(baseline_disparity, 1e-10)) * 100
    
    map_change = adapted_map - baseline_map
    map_change_pct = (map_change / max(baseline_map, 1e-10)) * 100
    
    return {
        'disparity_reduction': disparity_reduction,
        'disparity_reduction_pct': disparity_reduction_pct,
        'map_change': map_change,
        'map_change_pct': map_change_pct,
        'baseline_disparity': baseline_disparity,
        'adapted_disparity': adapted_disparity,
        'baseline_mAP': baseline_map,
        'adapted_mAP': adapted_map
    }


if __name__ == "__main__":
    # Test adaptation components
    print("Testing adaptation module...")
    
    # Create dummy model
    model = nn.Sequential(
        nn.Conv2d(3, 16, 3, padding=1),
        nn.BatchNorm2d(16),
        nn.ReLU(),
        nn.Conv2d(16, 32, 3, padding=1),
        nn.BatchNorm2d(32),
        nn.ReLU(),
    )
    
    # Test BN recalibration
    print("\nTesting BN Recalibration...")
    bn_recal = BNRecalibration(model, momentum=0.1, num_batches=5)
    print(f"Stored {len(bn_recal.original_bn_stats)} BN layer statistics")
    
    # Test dynamic reweighting
    print("\nTesting Dynamic Loss Reweighting...")
    reweighter = DynamicLossReweighting(num_classes=10, alpha=0.5)
    
    class_counts = {i: 1000 // (i + 1) for i in range(10)}
    reweighter.set_frequency_weights(class_counts)
    print(f"Initial weights: {reweighter.get_weights()}")
    
    # Simulate TPR update
    tpr = {i: 0.9 - 0.05 * i for i in range(10)}
    new_weights = reweighter.update_from_tpr(tpr)
    print(f"Updated weights: {new_weights}")
    
    print("\nAdaptation module test passed!")
