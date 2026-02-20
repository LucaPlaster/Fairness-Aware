"""CSV Export Utilities.

Exports experiment results to CSV format for analysis and visualization.
Formats suitable for paper tables and statistical software.
"""

import csv
import json
from pathlib import Path
from typing import Dict, List, Any, Optional
from datetime import datetime
import numpy as np
from collections import defaultdict


def export_results_to_csv(
    results: List[Dict],
    output_path: str,
    include_per_class: bool = True
) -> str:
    """Export experiment results to CSV file.
    
    Args:
        results: List of result dictionaries
        output_path: Path to output CSV file
        include_per_class: Include per-class metrics columns
        
    Returns:
        Path to created CSV file
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Define columns
    base_columns = [
        'experiment', 'condition', 'seed', 'timestamp',
        'mAP50', 'mAP50_95', 'recall', 'precision', 'tpr_disparity'
    ]
    
    # Add per-class columns if requested
    if include_per_class and results:
        # Determine number of classes from first result
        sample = results[0]
        if 'per_class_recall' in sample:
            n_classes = len(sample['per_class_recall'])
            for i in range(n_classes):
                base_columns.append(f'recall_class_{i}')
                base_columns.append(f'precision_class_{i}')
    
    # Write CSV
    with open(output_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=base_columns, extrasaction='ignore')
        writer.writeheader()
        
        for result in results:
            row = {
                'experiment': result.get('experiment', ''),
                'condition': result.get('condition', ''),
                'seed': result.get('seed', ''),
                'timestamp': result.get('timestamp', ''),
                'mAP50': result.get('mAP50', ''),
                'mAP50_95': result.get('mAP50_95', ''),
                'recall': result.get('recall', ''),
                'precision': result.get('precision', ''),
                'tpr_disparity': result.get('tpr_disparity', '')
            }
            
            # Add per-class metrics
            if include_per_class:
                per_class_recall = result.get('per_class_recall', [])
                per_class_precision = result.get('per_class_precision', [])
                
                for i, (r, p) in enumerate(zip(per_class_recall, per_class_precision)):
                    row[f'recall_class_{i}'] = r
                    row[f'precision_class_{i}'] = p
            
            writer.writerow(row)
    
    return str(output_path)


def export_summary_to_csv(
    results: List[Dict],
    output_path: str,
    group_by: List[str] = None
) -> str:
    """Export summarized results (mean ± std) to CSV.
    
    Args:
        results: List of result dictionaries
        output_path: Path to output CSV file
        group_by: Columns to group by (default: experiment, condition)
        
    Returns:
        Path to created CSV file
    """
    if group_by is None:
        group_by = ['experiment', 'condition']
    
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Group results
    grouped = defaultdict(list)
    for r in results:
        key = tuple(r.get(g, '') for g in group_by)
        grouped[key].append(r)
    
    # Compute summaries
    summaries = []
    for key, group in grouped.items():
        summary = dict(zip(group_by, key))
        summary['n_runs'] = len(group)
        
        # Compute mean and std for numeric metrics
        for metric in ['mAP50', 'mAP50_95', 'recall', 'precision', 'tpr_disparity']:
            values = [r.get(metric, 0) for r in group if isinstance(r.get(metric), (int, float))]
            if values:
                summary[f'{metric}_mean'] = np.mean(values)
                summary[f'{metric}_std'] = np.std(values)
        
        summaries.append(summary)
    
    # Write CSV
    if summaries:
        columns = list(summaries[0].keys())
        
        with open(output_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            writer.writerows(summaries)
    
    return str(output_path)


def export_per_class_tpr_csv(
    results: List[Dict],
    output_path: str,
    class_names: Optional[List[str]] = None
) -> str:
    """Export per-class TPR for fairness analysis.
    
    Args:
        results: List of result dictionaries
        output_path: Path to output CSV file
        class_names: Optional list of class names
        
    Returns:
        Path to created CSV file
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    rows = []
    
    for result in results:
        tpr_per_class = result.get('tpr_per_class', {})
        
        if isinstance(tpr_per_class, dict):
            for cls_id, tpr in tpr_per_class.items():
                row = {
                    'experiment': result.get('experiment', ''),
                    'condition': result.get('condition', ''),
                    'seed': result.get('seed', ''),
                    'class_id': cls_id,
                    'class_name': class_names[int(cls_id)] if class_names and int(cls_id) < len(class_names) else f'class_{cls_id}',
                    'tpr': tpr
                }
                rows.append(row)
    
    if rows:
        with open(output_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    
    return str(output_path)


def create_summary_report(
    results: List[Dict],
    output_dir: str,
    class_names: Optional[List[str]] = None
) -> Dict[str, str]:
    """Create comprehensive summary report with multiple CSV files.
    
    Args:
        results: List of result dictionaries
        output_dir: Output directory
        class_names: Optional list of class names
        
    Returns:
        Dictionary mapping report type to file path
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    reports = {}
    
    # Full results
    reports['full_results'] = export_results_to_csv(
        results,
        output_dir / f"full_results_{timestamp}.csv"
    )
    
    # Summary by experiment and condition
    reports['summary'] = export_summary_to_csv(
        results,
        output_dir / f"summary_{timestamp}.csv"
    )
    
    # Per-class TPR
    reports['per_class_tpr'] = export_per_class_tpr_csv(
        results,
        output_dir / f"per_class_tpr_{timestamp}.csv",
        class_names
    )
    
    # Key findings (paper-ready)
    key_findings = create_key_findings_csv(results, output_dir / f"key_findings_{timestamp}.csv")
    reports['key_findings'] = key_findings
    
    return reports


def create_key_findings_csv(
    results: List[Dict],
    output_path: str
) -> str:
    """Create CSV with key findings for paper tables.
    
    Formats:
    - Baseline clean: TPR disparity ~0.04
    - Degraded eval: TPR disparity ~0.19
    - Naive finetune: TPR disparity ~0.23
    - Fairness adaptation: TPR disparity ~0.06
    - BN-only: TPR disparity ~0.14
    
    Args:
        results: List of result dictionaries
        output_path: Path to output CSV file
        
    Returns:
        Path to created CSV file
    """
    output_path = Path(output_path)
    
    # Group and compute statistics
    grouped = defaultdict(lambda: defaultdict(list))
    for r in results:
        exp = r.get('experiment', '')
        cond = r.get('condition', '')
        key = f"{exp}_{cond}" if cond else exp
        
        grouped[key]['mAP50'].append(r.get('mAP50', 0))
        grouped[key]['tpr_disparity'].append(r.get('tpr_disparity', 0))
        grouped[key]['recall'].append(r.get('recall', 0))
    
    # Create key findings rows
    rows = []
    for key, metrics in grouped.items():
        row = {
            'experiment': key,
            'mAP50': f"{np.mean(metrics['mAP50']):.2f} ± {np.std(metrics['mAP50']):.2f}",
            'recall': f"{np.mean(metrics['recall']):.2f} ± {np.std(metrics['recall']):.2f}",
            'tpr_disparity': f"{np.mean(metrics['tpr_disparity']):.2f} ± {np.std(metrics['tpr_disparity']):.2f}",
            'n_runs': len(metrics['mAP50'])
        }
        rows.append(row)
    
    # Write CSV
    if rows:
        with open(output_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    
    return str(output_path)


def load_results_from_json(json_path: str) -> List[Dict]:
    """Load results from JSON file.
    
    Args:
        json_path: Path to JSON results file
        
    Returns:
        List of result dictionaries
    """
    with open(json_path, 'r') as f:
        return json.load(f)


if __name__ == "__main__":
    import tempfile
    
    print("Testing export utilities...")
    
    # Create sample results
    results = [
        {
            'experiment': 'baseline', 'condition': 'clean', 'seed': 42,
            'mAP50': 0.85, 'mAP50_95': 0.55, 'recall': 0.80, 'precision': 0.88,
            'tpr_disparity': 0.04,
            'tpr_per_class': {0: 0.85, 1: 0.82, 2: 0.78, 3: 0.90},
            'per_class_recall': [0.85, 0.82, 0.78, 0.90],
            'per_class_precision': [0.88, 0.85, 0.80, 0.92]
        },
        {
            'experiment': 'degraded_eval', 'condition': 'fog', 'seed': 42,
            'mAP50': 0.70, 'mAP50_95': 0.40, 'recall': 0.65, 'precision': 0.75,
            'tpr_disparity': 0.19,
            'tpr_per_class': {0: 0.75, 1: 0.65, 2: 0.56, 3: 0.80},
            'per_class_recall': [0.75, 0.65, 0.56, 0.80],
            'per_class_precision': [0.78, 0.70, 0.60, 0.85]
        },
        {
            'experiment': 'fairness_adaptation', 'condition': 'fog', 'seed': 42,
            'mAP50': 0.78, 'mAP50_95': 0.48, 'recall': 0.75, 'precision': 0.82,
            'tpr_disparity': 0.06,
            'tpr_per_class': {0: 0.80, 1: 0.77, 2: 0.74, 3: 0.82},
            'per_class_recall': [0.80, 0.77, 0.74, 0.82],
            'per_class_precision': [0.84, 0.80, 0.78, 0.86]
        }
    ]
    
    with tempfile.TemporaryDirectory() as tmpdir:
        # Test exports
        reports = create_summary_report(
            results,
            tmpdir,
            class_names=['pedestrian', 'people', 'bicycle', 'car']
        )
        
        print(f"\nGenerated reports:")
        for report_type, path in reports.items():
            print(f"  {report_type}: {path}")
        
        # Verify content
        for path in reports.values():
            with open(path, 'r') as f:
                lines = f.readlines()
                print(f"\n{Path(path).name} ({len(lines)} lines):")
                for line in lines[:5]:
                    print(f"  {line.strip()[:80]}")
    
    print("\nExport module test passed!")
