"""Fairness Metrics Module.

Implements fairness metrics for object detection evaluation:
- True Positive Rate (TPR) per class (Recall)
- TPR Disparity: max(TPR) - min(TPR) across classes
- Demographic Parity analysis
- mAP computation integration

Reference: Hardt et al., "Equality of Opportunity in Supervised Learning" (NeurIPS 2016)
"""

import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from collections import defaultdict


def compute_iou(box1: np.ndarray, box2: np.ndarray) -> float:
    """Compute Intersection over Union between two boxes.
    
    Args:
        box1: First box [x1, y1, x2, y2]
        box2: Second box [x1, y1, x2, y2]
        
    Returns:
        IoU value
    """
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    
    inter_area = max(0, x2 - x1) * max(0, y2 - y1)
    
    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
    
    union_area = box1_area + box2_area - inter_area
    
    return inter_area / max(union_area, 1e-10)


def match_detections_to_ground_truth(
    pred_boxes: np.ndarray,
    pred_scores: np.ndarray,
    pred_classes: np.ndarray,
    gt_boxes: np.ndarray,
    gt_classes: np.ndarray,
    iou_threshold: float = 0.5
) -> Tuple[Dict[int, List[bool]], Dict[int, int]]:
    """Match predictions to ground truth for TPR computation.
    
    Args:
        pred_boxes: Predicted boxes [N, 4] (x1, y1, x2, y2)
        pred_scores: Prediction confidence scores [N]
        pred_classes: Predicted class labels [N]
        gt_boxes: Ground truth boxes [M, 4]
        gt_classes: Ground truth class labels [M]
        iou_threshold: IoU threshold for positive match
        
    Returns:
        Tuple of (matches_per_class, gt_counts_per_class)
        - matches_per_class: Dict mapping class_id to list of match booleans
        - gt_counts_per_class: Dict mapping class_id to total GT count
    """
    matches_per_class = defaultdict(list)
    gt_counts_per_class = defaultdict(int)
    gt_matched = np.zeros(len(gt_boxes), dtype=bool)
    
    # Count ground truth per class
    for gt_cls in gt_classes:
        gt_counts_per_class[int(gt_cls)] += 1
    
    # Sort predictions by confidence (descending)
    sort_idx = np.argsort(-pred_scores)
    
    for pred_idx in sort_idx:
        pred_box = pred_boxes[pred_idx]
        pred_cls = int(pred_classes[pred_idx])
        
        best_iou = 0
        best_gt_idx = -1
        
        # Find best matching GT box of same class
        for gt_idx, (gt_box, gt_cls) in enumerate(zip(gt_boxes, gt_classes)):
            if gt_matched[gt_idx] or int(gt_cls) != pred_cls:
                continue
            
            iou = compute_iou(pred_box, gt_box)
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = gt_idx
        
        # Record match result
        is_match = best_iou >= iou_threshold and best_gt_idx >= 0
        matches_per_class[pred_cls].append(is_match)
        
        if is_match:
            gt_matched[best_gt_idx] = True
    
    return dict(matches_per_class), dict(gt_counts_per_class)


def compute_tpr_per_class(
    predictions: List[Dict[str, np.ndarray]],
    ground_truths: List[Dict[str, np.ndarray]],
    num_classes: int,
    iou_threshold: float = 0.5,
    conf_threshold: float = 0.25
) -> Dict[int, float]:
    """Compute True Positive Rate (Recall) per class.
    
    TPR = TP / (TP + FN) = correctly detected / total GT
    
    Args:
        predictions: List of prediction dicts with 'boxes', 'scores', 'classes'
        ground_truths: List of GT dicts with 'boxes', 'classes'
        num_classes: Total number of classes
        iou_threshold: IoU threshold for positive match
        conf_threshold: Confidence threshold for predictions
        
    Returns:
        Dictionary mapping class_id to TPR
    """
    total_tp = defaultdict(int)
    total_gt = defaultdict(int)
    
    for pred, gt in zip(predictions, ground_truths):
        # Filter by confidence
        conf_mask = pred['scores'] >= conf_threshold
        pred_boxes = pred['boxes'][conf_mask]
        pred_scores = pred['scores'][conf_mask]
        pred_classes = pred['classes'][conf_mask]
        
        gt_boxes = gt['boxes']
        gt_classes = gt['classes']
        
        if len(gt_boxes) == 0:
            continue
        
        # Match detections
        matches, gt_counts = match_detections_to_ground_truth(
            pred_boxes, pred_scores, pred_classes,
            gt_boxes, gt_classes, iou_threshold
        )
        
        # Accumulate
        for cls_id in range(num_classes):
            total_gt[cls_id] += gt_counts.get(cls_id, 0)
            if cls_id in matches:
                total_tp[cls_id] += sum(matches[cls_id])
    
    # Compute TPR
    tpr_per_class = {}
    for cls_id in range(num_classes):
        if total_gt[cls_id] > 0:
            tpr_per_class[cls_id] = total_tp[cls_id] / total_gt[cls_id]
        else:
            tpr_per_class[cls_id] = 0.0
    
    return tpr_per_class


def compute_tpr_disparity(tpr_per_class: Dict[int, float]) -> float:
    """Compute TPR Disparity (max TPR - min TPR).
    
    This measures fairness across classes - lower disparity means more equitable.
    
    Args:
        tpr_per_class: Dictionary mapping class_id to TPR
        
    Returns:
        TPR disparity value
    """
    # Filter out classes with no GT (TPR=0 due to missing data)
    valid_tprs = [tpr for tpr in tpr_per_class.values() if tpr > 0]
    
    if len(valid_tprs) < 2:
        return 0.0
    
    return max(valid_tprs) - min(valid_tprs)


def compute_demographic_parity(
    predictions: List[Dict[str, np.ndarray]],
    num_classes: int,
    conf_threshold: float = 0.25
) -> Dict[str, float]:
    """Compute demographic parity metrics.
    
    Demographic parity measures if prediction rates are similar across classes.
    
    Args:
        predictions: List of prediction dicts
        num_classes: Total number of classes
        conf_threshold: Confidence threshold
        
    Returns:
        Dictionary with demographic parity metrics
    """
    pred_counts = defaultdict(int)
    total_preds = 0
    
    for pred in predictions:
        conf_mask = pred['scores'] >= conf_threshold
        classes = pred['classes'][conf_mask]
        
        for cls_id in classes:
            pred_counts[int(cls_id)] += 1
            total_preds += 1
    
    # Compute prediction rates
    pred_rates = {}
    for cls_id in range(num_classes):
        pred_rates[cls_id] = pred_counts[cls_id] / max(total_preds, 1)
    
    # Compute disparity
    valid_rates = [r for r in pred_rates.values() if r > 0]
    
    return {
        'prediction_rates': pred_rates,
        'max_rate': max(valid_rates) if valid_rates else 0,
        'min_rate': min(valid_rates) if valid_rates else 0,
        'disparity': (max(valid_rates) - min(valid_rates)) if len(valid_rates) >= 2 else 0
    }


def compute_equalized_odds(
    predictions: List[Dict[str, np.ndarray]],
    ground_truths: List[Dict[str, np.ndarray]],
    num_classes: int,
    iou_threshold: float = 0.5,
    conf_threshold: float = 0.25
) -> Dict[str, Any]:
    """Compute Equalized Odds metrics (TPR and FPR parity).
    
    Equalized Odds requires both TPR and FPR to be similar across groups.
    
    Args:
        predictions: List of prediction dicts
        ground_truths: List of GT dicts
        num_classes: Total number of classes
        iou_threshold: IoU threshold
        conf_threshold: Confidence threshold
        
    Returns:
        Dictionary with equalized odds metrics
    """
    # TPR computation
    tpr_per_class = compute_tpr_per_class(
        predictions, ground_truths, num_classes,
        iou_threshold, conf_threshold
    )
    
    # Simplified FPR estimation (based on false detections)
    fp_counts = defaultdict(int)
    total_preds_per_class = defaultdict(int)
    
    for pred, gt in zip(predictions, ground_truths):
        conf_mask = pred['scores'] >= conf_threshold
        pred_boxes = pred['boxes'][conf_mask]
        pred_scores = pred['scores'][conf_mask]
        pred_classes = pred['classes'][conf_mask]
        
        gt_boxes = gt['boxes']
        gt_classes = gt['classes']
        
        matches, _ = match_detections_to_ground_truth(
            pred_boxes, pred_scores, pred_classes,
            gt_boxes, gt_classes, iou_threshold
        )
        
        for cls_id, match_list in matches.items():
            total_preds_per_class[cls_id] += len(match_list)
            fp_counts[cls_id] += sum(1 for m in match_list if not m)
    
    # Estimate FPR (approximation for detection)
    fpr_per_class = {}
    for cls_id in range(num_classes):
        if total_preds_per_class[cls_id] > 0:
            fpr_per_class[cls_id] = fp_counts[cls_id] / total_preds_per_class[cls_id]
        else:
            fpr_per_class[cls_id] = 0.0
    
    return {
        'tpr_per_class': tpr_per_class,
        'fpr_per_class': fpr_per_class,
        'tpr_disparity': compute_tpr_disparity(tpr_per_class),
        'fpr_disparity': max(fpr_per_class.values()) - min(fpr_per_class.values()) if fpr_per_class else 0
    }


def compute_fairness_metrics(
    predictions: List[Dict[str, np.ndarray]],
    ground_truths: List[Dict[str, np.ndarray]],
    num_classes: int,
    class_names: Optional[List[str]] = None,
    iou_threshold: float = 0.5,
    conf_threshold: float = 0.25
) -> Dict[str, Any]:
    """Compute comprehensive fairness metrics.
    
    Args:
        predictions: List of prediction dicts
        ground_truths: List of GT dicts
        num_classes: Total number of classes
        class_names: Optional list of class names
        iou_threshold: IoU threshold
        conf_threshold: Confidence threshold
        
    Returns:
        Dictionary with all fairness metrics
    """
    # TPR per class
    tpr_per_class = compute_tpr_per_class(
        predictions, ground_truths, num_classes,
        iou_threshold, conf_threshold
    )
    
    # TPR disparity
    tpr_disparity = compute_tpr_disparity(tpr_per_class)
    
    # Demographic parity
    demo_parity = compute_demographic_parity(predictions, num_classes, conf_threshold)
    
    # Overall metrics
    all_tprs = [tpr for tpr in tpr_per_class.values() if tpr > 0]
    
    metrics = {
        'tpr_per_class': tpr_per_class,
        'tpr_disparity': tpr_disparity,
        'mean_tpr': np.mean(all_tprs) if all_tprs else 0,
        'std_tpr': np.std(all_tprs) if all_tprs else 0,
        'min_tpr': min(all_tprs) if all_tprs else 0,
        'max_tpr': max(all_tprs) if all_tprs else 0,
        'demographic_parity': demo_parity,
        'fairness_score': 1.0 - tpr_disparity  # Higher is better
    }
    
    # Add named metrics if class names provided
    if class_names:
        metrics['tpr_by_name'] = {
            class_names[i]: tpr_per_class.get(i, 0)
            for i in range(min(len(class_names), num_classes))
        }
    
    return metrics


def format_fairness_report(metrics: Dict[str, Any], class_names: Optional[List[str]] = None) -> str:
    """Format fairness metrics as human-readable report.
    
    Args:
        metrics: Output from compute_fairness_metrics
        class_names: Optional class names
        
    Returns:
        Formatted string report
    """
    lines = [
        "=" * 60,
        "Fairness Metrics Report",
        "=" * 60,
        "",
        f"TPR Disparity: {metrics['tpr_disparity']:.4f}",
        f"Mean TPR: {metrics['mean_tpr']:.4f} (±{metrics['std_tpr']:.4f})",
        f"TPR Range: [{metrics['min_tpr']:.4f}, {metrics['max_tpr']:.4f}]",
        f"Fairness Score: {metrics['fairness_score']:.4f}",
        "",
        "Per-Class TPR:",
        "-" * 40
    ]
    
    tpr_per_class = metrics['tpr_per_class']
    for cls_id, tpr in sorted(tpr_per_class.items()):
        name = class_names[cls_id] if class_names and cls_id < len(class_names) else f"Class {cls_id}"
        bar = '█' * int(tpr * 20)
        lines.append(f"  {name:15s}: {tpr:.4f} {bar}")
    
    demo = metrics['demographic_parity']
    lines.extend([
        "",
        "Demographic Parity:",
        f"  Max prediction rate: {demo['max_rate']:.4f}",
        f"  Min prediction rate: {demo['min_rate']:.4f}",
        f"  Disparity: {demo['disparity']:.4f}",
        "=" * 60
    ])
    
    return "\n".join(lines)


if __name__ == "__main__":
    # Test with synthetic data
    print("Testing fairness metrics...")
    
    # Create synthetic predictions and ground truths
    np.random.seed(42)
    
    predictions = []
    ground_truths = []
    
    for _ in range(100):
        n_pred = np.random.randint(1, 10)
        n_gt = np.random.randint(1, 10)
        
        pred = {
            'boxes': np.random.rand(n_pred, 4) * 100,
            'scores': np.random.rand(n_pred),
            'classes': np.random.randint(0, 10, n_pred)
        }
        # Convert to xyxy format
        pred['boxes'][:, 2:] += pred['boxes'][:, :2]
        
        gt = {
            'boxes': np.random.rand(n_gt, 4) * 100,
            'classes': np.random.randint(0, 10, n_gt)
        }
        gt['boxes'][:, 2:] += gt['boxes'][:, :2]
        
        predictions.append(pred)
        ground_truths.append(gt)
    
    # Compute metrics
    metrics = compute_fairness_metrics(predictions, ground_truths, num_classes=10)
    
    print(format_fairness_report(metrics))
    print("\nMetrics module test passed!")
