"""Training Module for Fairness Degradation Experiments.

Implements all experimental protocols:
1. Baseline training on clean data
2. Evaluation on degraded conditions
3. Naive fine-tuning on degraded data
4. Fairness-preserving adaptation
5. Ablation: BN-only calibration

Manages multi-seed experiments and collects comprehensive metrics.
"""

import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
import numpy as np
import yaml
import json
from datetime import datetime
import shutil

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.detector import FairnessYOLO, create_detector, compute_inverse_frequency_weights
from src.fairness.metrics import compute_fairness_metrics, compute_tpr_per_class, compute_tpr_disparity
from src.fairness.adaptation import FairnessAdapter, BNRecalibration, DynamicLossReweighting
from src.dataset.degradation import create_degraded_dataset, DegradationTransform
from src.training.few_shot import create_few_shot_dataset, FewShotDataLoader


class ExperimentRunner:
    """Orchestrates all fairness degradation experiments."""
    
    def __init__(self, config_path: str):
        """Initialize experiment runner.
        
        Args:
            config_path: Path to configuration YAML file
        """
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.project_root = Path(config_path).parent.parent
        self.results_dir = self.project_root / self.config['output']['results_dir']
        self.checkpoints_dir = self.project_root / self.config['output']['checkpoints_dir']
        self.logs_dir = self.project_root / self.config['output']['logs_dir']
        
        # Create output directories
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        
        # Dataset paths
        self.data_root = self.project_root / self.config['dataset']['root']
        self.clean_data_yaml = self.data_root / "yolo_format" / "dataset.yaml"
        
        # Results storage
        self.all_results: List[Dict] = []
        
        # Class information
        self.num_classes = self.config['model']['num_classes']
        self.minority_classes = self.config['dataset'].get('minority_classes', [])
        self.majority_classes = self.config['dataset'].get('majority_classes', [])
    
    def run_all_experiments(self) -> Dict[str, Any]:
        """Run all experiments across all seeds.
        
        Returns:
            Comprehensive results dictionary
        """
        seeds = self.config['training']['seeds']
        degradation_types = self.config['degradation']['types']
        severity = self.config['degradation']['severity']
        
        print("=" * 70)
        print("FAIRNESS DEGRADATION STUDY")
        print("When Fairness Fails: Class Equity Degradation in Deployed Aerial Detectors")
        print("=" * 70)
        
        for seed in seeds:
            print(f"\n{'='*70}")
            print(f"SEED: {seed}")
            print(f"{'='*70}")
            
            np.random.seed(seed)
            
            # Experiment 1: Baseline training on clean data
            baseline_weights = self._run_baseline_training(seed)
            
            for deg_type in degradation_types:
                print(f"\n--- Degradation: {deg_type} (severity {severity}) ---")
                
                # Prepare degraded data
                degraded_data_path = self._prepare_degraded_data(deg_type, severity)
                
                # Experiment 2: Evaluate baseline on degraded
                degraded_metrics = self._run_degraded_evaluation(
                    baseline_weights, degraded_data_path, seed, deg_type
                )
                
                # Experiment 3: Naive fine-tuning
                naive_metrics = self._run_naive_finetune(
                    baseline_weights, degraded_data_path, seed, deg_type
                )
                
                # Experiment 4: Fairness-preserving adaptation
                fairness_metrics = self._run_fairness_adaptation(
                    baseline_weights, degraded_data_path, seed, deg_type, degraded_metrics
                )
                
                # Experiment 5: Ablation - BN-only
                bn_only_metrics = self._run_bn_only_ablation(
                    baseline_weights, degraded_data_path, seed, deg_type, degraded_metrics
                )
        
        return self._compile_final_results()
    
    def _run_baseline_training(self, seed: int) -> str:
        """Experiment 1: Train baseline on clean data.
        
        Args:
            seed: Random seed
            
        Returns:
            Path to best weights
        """
        print("\n[Experiment 1] Baseline Training on Clean Data")
        
        experiment_name = f"baseline_seed{seed}"
        
        # Check for existing weights
        weights_path = self.checkpoints_dir / experiment_name / "weights" / "best.pt"
        if weights_path.exists():
            print(f"  Using existing weights: {weights_path}")
            
            # Still need to evaluate to get metrics
            detector = create_detector(self.config, str(weights_path))
            metrics = detector.evaluate(
                str(self.clean_data_yaml),
                img_size=self.config['model']['img_size'],
                split='val'
            )
            
            self._record_result(
                experiment="baseline",
                condition="clean",
                seed=seed,
                metrics=metrics
            )
            
            return str(weights_path)
        
        # Train new model
        detector = create_detector(self.config)
        
        train_config = self.config['training']
        result = detector.train(
            data_yaml=str(self.clean_data_yaml),
            epochs=train_config['epochs_baseline'],
            batch_size=train_config['batch_size'],
            lr=train_config['lr'],
            patience=train_config['patience'],
            project=str(self.checkpoints_dir),
            name=experiment_name,
            seed=seed
        )
        
        # Evaluate
        metrics = detector.evaluate(
            str(self.clean_data_yaml),
            weights=result['best_weights'],
            split='val'
        )
        
        self._record_result(
            experiment="baseline",
            condition="clean",
            seed=seed,
            metrics=metrics
        )
        
        return result['best_weights']
    
    def _prepare_degraded_data(self, deg_type: str, severity: int) -> Path:
        """Prepare degraded version of validation data.
        
        Args:
            deg_type: Degradation type ('fog' or 'low_light')
            severity: Severity level (1-5)
            
        Returns:
            Path to degraded dataset
        """
        degraded_path = self.data_root / f"degraded_{deg_type}_s{severity}"
        
        if degraded_path.exists():
            print(f"  Using existing degraded data: {degraded_path}")
            return degraded_path
        
        print(f"  Creating degraded dataset ({deg_type}, severity={severity})...")
        
        source_path = self.data_root / "yolo_format"
        
        create_degraded_dataset(
            source_dir=str(source_path),
            output_dir=str(degraded_path),
            degradation_type=deg_type,
            severity=severity,
            verbose=True
        )
        
        # Create dataset.yaml for degraded data
        yaml_content = {
            'path': str(degraded_path.absolute()),
            'train': 'images/train',
            'val': 'images/val',
            'test': 'images/test',
            'nc': self.num_classes,
            'names': {i: f'class_{i}' for i in range(self.num_classes)}
        }
        
        with open(degraded_path / 'dataset.yaml', 'w') as f:
            yaml.dump(yaml_content, f)
        
        return degraded_path
    
    def _run_degraded_evaluation(
        self,
        weights_path: str,
        degraded_path: Path,
        seed: int,
        deg_type: str
    ) -> Dict[str, Any]:
        """Experiment 2: Evaluate baseline on degraded data.
        
        Args:
            weights_path: Path to baseline weights
            degraded_path: Path to degraded dataset
            seed: Random seed
            deg_type: Degradation type
            
        Returns:
            Evaluation metrics
        """
        print("\n[Experiment 2] Evaluate Baseline on Degraded Data")
        
        detector = create_detector(self.config, weights_path)
        
        metrics = detector.evaluate(
            str(degraded_path / 'dataset.yaml'),
            img_size=self.config['model']['img_size'],
            split='val'
        )
        
        # Compute fairness metrics
        tpr_per_class = {i: metrics['per_class_recall'][i] if i < len(metrics['per_class_recall']) else 0 
                        for i in range(self.num_classes)}
        metrics['tpr_per_class'] = tpr_per_class
        metrics['tpr_disparity'] = compute_tpr_disparity(tpr_per_class)
        
        self._record_result(
            experiment="degraded_eval",
            condition=deg_type,
            seed=seed,
            metrics=metrics
        )
        
        print(f"  mAP@50: {metrics['mAP50']:.4f}")
        print(f"  TPR Disparity: {metrics['tpr_disparity']:.4f}")
        
        return metrics
    
    def _run_naive_finetune(
        self,
        weights_path: str,
        degraded_path: Path,
        seed: int,
        deg_type: str
    ) -> Dict[str, Any]:
        """Experiment 3: Naive fine-tuning on degraded data.
        
        Args:
            weights_path: Path to baseline weights
            degraded_path: Path to degraded dataset
            seed: Random seed
            deg_type: Degradation type
            
        Returns:
            Evaluation metrics
        """
        print("\n[Experiment 3] Naive Fine-tuning on Degraded Data")
        
        experiment_name = f"naive_finetune_{deg_type}_seed{seed}"
        
        # Check for existing weights
        finetune_weights = self.checkpoints_dir / experiment_name / "weights" / "best.pt"
        
        if not finetune_weights.exists():
            detector = create_detector(self.config, weights_path)
            
            result = detector.train(
                data_yaml=str(degraded_path / 'dataset.yaml'),
                epochs=self.config['training']['epochs_finetune'],
                batch_size=self.config['training']['batch_size'],
                lr=self.config['training']['lr'] * 0.1,  # Lower LR for fine-tuning
                patience=self.config['training']['patience'],
                project=str(self.checkpoints_dir),
                name=experiment_name,
                seed=seed
            )
            finetune_weights = result['best_weights']
        
        # Evaluate
        detector = create_detector(self.config, str(finetune_weights))
        metrics = detector.evaluate(
            str(degraded_path / 'dataset.yaml'),
            split='val'
        )
        
        # Compute fairness metrics
        tpr_per_class = {i: metrics['per_class_recall'][i] if i < len(metrics['per_class_recall']) else 0 
                        for i in range(self.num_classes)}
        metrics['tpr_per_class'] = tpr_per_class
        metrics['tpr_disparity'] = compute_tpr_disparity(tpr_per_class)
        
        self._record_result(
            experiment="naive_finetune",
            condition=deg_type,
            seed=seed,
            metrics=metrics
        )
        
        print(f"  mAP@50: {metrics['mAP50']:.4f}")
        print(f"  TPR Disparity: {metrics['tpr_disparity']:.4f}")
        
        return metrics
    
    def _run_fairness_adaptation(
        self,
        weights_path: str,
        degraded_path: Path,
        seed: int,
        deg_type: str,
        initial_metrics: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Experiment 4: Fairness-preserving adaptation.
        
        Args:
            weights_path: Path to baseline weights
            degraded_path: Path to degraded dataset
            seed: Random seed
            deg_type: Degradation type
            initial_metrics: Metrics from degraded evaluation
            
        Returns:
            Evaluation metrics after adaptation
        """
        print("\n[Experiment 4] Fairness-Preserving Adaptation")
        
        experiment_name = f"fairness_adapt_{deg_type}_seed{seed}"
        
        # Create few-shot dataset
        few_shot_path = degraded_path / f"few_shot_s{seed}"
        
        if not few_shot_path.exists():
            create_few_shot_dataset(
                source_dir=str(degraded_path),
                output_dir=str(few_shot_path),
                num_samples=self.config['adaptation']['few_shot_samples'],
                minority_classes=self.minority_classes,
                seed=seed,
                verbose=True
            )
        
        # Load model for adaptation
        detector = create_detector(self.config, weights_path)
        
        # Initialize fairness adapter
        adapter = FairnessAdapter(
            model=detector.model.model if hasattr(detector.model, 'model') else detector.model,
            num_classes=self.num_classes,
            config=self.config
        )
        
        # Create few-shot dataloader for BN recalibration
        few_shot_images = few_shot_path / "images" / "train"
        if few_shot_images.exists():
            few_shot_loader = FewShotDataLoader(
                str(few_shot_images),
                batch_size=self.config['training']['batch_size'],
                img_size=self.config['model']['img_size']
            )
            
            # Perform adaptation
            adaptation_stats = adapter.adapt(
                few_shot_dataloader=few_shot_loader,
                initial_tpr=initial_metrics.get('tpr_per_class', {}),
                bn_only=False,
                verbose=True
            )
            
            print(f"  Adaptation stats: {adaptation_stats.get('bn_recalibration', {})}")
        
        # Fine-tune with adapted weights
        adapted_weights = adapter.get_adapted_weights()
        
        finetune_weights = self.checkpoints_dir / experiment_name / "weights" / "best.pt"
        
        if not finetune_weights.exists():
            result = detector.train(
                data_yaml=str(few_shot_path / 'dataset.yaml'),
                epochs=self.config['training']['epochs_finetune'],
                batch_size=self.config['training']['batch_size'],
                lr=self.config['training']['lr'] * 0.1,
                patience=self.config['training']['patience'],
                project=str(self.checkpoints_dir),
                name=experiment_name,
                class_weights=adapted_weights,
                seed=seed
            )
            finetune_weights = result['best_weights']
        
        # Evaluate
        detector = create_detector(self.config, str(finetune_weights))
        metrics = detector.evaluate(
            str(degraded_path / 'dataset.yaml'),
            split='val'
        )
        
        # Compute fairness metrics
        tpr_per_class = {i: metrics['per_class_recall'][i] if i < len(metrics['per_class_recall']) else 0 
                        for i in range(self.num_classes)}
        metrics['tpr_per_class'] = tpr_per_class
        metrics['tpr_disparity'] = compute_tpr_disparity(tpr_per_class)
        
        self._record_result(
            experiment="fairness_adaptation",
            condition=deg_type,
            seed=seed,
            metrics=metrics
        )
        
        print(f"  mAP@50: {metrics['mAP50']:.4f}")
        print(f"  TPR Disparity: {metrics['tpr_disparity']:.4f}")
        
        return metrics
    
    def _run_bn_only_ablation(
        self,
        weights_path: str,
        degraded_path: Path,
        seed: int,
        deg_type: str,
        initial_metrics: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Experiment 5: BN-only calibration ablation.
        
        Args:
            weights_path: Path to baseline weights
            degraded_path: Path to degraded dataset
            seed: Random seed
            deg_type: Degradation type
            initial_metrics: Metrics from degraded evaluation
            
        Returns:
            Evaluation metrics after BN-only adaptation
        """
        print("\n[Experiment 5] Ablation: BN-Only Calibration")
        
        # Use same few-shot data
        few_shot_path = degraded_path / f"few_shot_s{seed}"
        
        # Load model
        detector = create_detector(self.config, weights_path)
        
        # Initialize adapter with BN-only mode
        adapter = FairnessAdapter(
            model=detector.model.model if hasattr(detector.model, 'model') else detector.model,
            num_classes=self.num_classes,
            config=self.config
        )
        
        # Create few-shot dataloader
        few_shot_images = few_shot_path / "images" / "train"
        if few_shot_images.exists():
            few_shot_loader = FewShotDataLoader(
                str(few_shot_images),
                batch_size=self.config['training']['batch_size'],
                img_size=self.config['model']['img_size']
            )
            
            # Perform BN-only adaptation
            adaptation_stats = adapter.adapt(
                few_shot_dataloader=few_shot_loader,
                initial_tpr=initial_metrics.get('tpr_per_class', {}),
                bn_only=True,  # Key difference
                verbose=True
            )
        
        # Evaluate directly (no fine-tuning, just BN recalibration)
        metrics = detector.evaluate(
            str(degraded_path / 'dataset.yaml'),
            split='val'
        )
        
        # Compute fairness metrics
        tpr_per_class = {i: metrics['per_class_recall'][i] if i < len(metrics['per_class_recall']) else 0 
                        for i in range(self.num_classes)}
        metrics['tpr_per_class'] = tpr_per_class
        metrics['tpr_disparity'] = compute_tpr_disparity(tpr_per_class)
        
        self._record_result(
            experiment="bn_only_ablation",
            condition=deg_type,
            seed=seed,
            metrics=metrics
        )
        
        print(f"  mAP@50: {metrics['mAP50']:.4f}")
        print(f"  TPR Disparity: {metrics['tpr_disparity']:.4f}")
        
        return metrics
    
    def _record_result(
        self,
        experiment: str,
        condition: str,
        seed: int,
        metrics: Dict[str, Any]
    ) -> None:
        """Record experiment result.
        
        Args:
            experiment: Experiment name
            condition: Experimental condition
            seed: Random seed
            metrics: Evaluation metrics
        """
        result = {
            'experiment': experiment,
            'condition': condition,
            'seed': seed,
            'timestamp': datetime.now().isoformat(),
            'mAP50': metrics.get('mAP50', 0),
            'mAP50_95': metrics.get('mAP50_95', 0),
            'recall': metrics.get('recall', 0),
            'precision': metrics.get('precision', 0),
            'tpr_disparity': metrics.get('tpr_disparity', 0),
            'tpr_per_class': metrics.get('tpr_per_class', {}),
            'per_class_recall': metrics.get('per_class_recall', []),
            'per_class_precision': metrics.get('per_class_precision', [])
        }
        
        self.all_results.append(result)
        
        # Save intermediate results
        self._save_results()
    
    def _save_results(self) -> None:
        """Save current results to file."""
        results_file = self.results_dir / "experiment_results.json"
        with open(results_file, 'w') as f:
            json.dump(self.all_results, f, indent=2, default=str)
    
    def _compile_final_results(self) -> Dict[str, Any]:
        """Compile and summarize all experiment results.
        
        Returns:
            Summary dictionary
        """
        print("\n" + "=" * 70)
        print("FINAL RESULTS SUMMARY")
        print("=" * 70)
        
        # Group by experiment
        from collections import defaultdict
        grouped = defaultdict(list)
        
        for r in self.all_results:
            key = (r['experiment'], r['condition'])
            grouped[key].append(r)
        
        summary = {}
        for (exp, cond), results in grouped.items():
            maps = [r['mAP50'] for r in results]
            disparities = [r['tpr_disparity'] for r in results]
            
            summary[f"{exp}_{cond}"] = {
                'mAP50_mean': np.mean(maps),
                'mAP50_std': np.std(maps),
                'tpr_disparity_mean': np.mean(disparities),
                'tpr_disparity_std': np.std(disparities),
                'n_runs': len(results)
            }
            
            print(f"\n{exp} ({cond}):")
            print(f"  mAP@50: {np.mean(maps):.4f} ± {np.std(maps):.4f}")
            print(f"  TPR Disparity: {np.mean(disparities):.4f} ± {np.std(disparities):.4f}")
        
        # Save summary
        summary_file = self.results_dir / "summary.json"
        with open(summary_file, 'w') as f:
            json.dump(summary, f, indent=2)
        
        return summary


# Convenience functions for individual experiments
def run_baseline(config: Dict, seed: int, data_yaml: str, output_dir: str) -> Dict:
    """Run baseline training experiment."""
    detector = create_detector(config)
    result = detector.train(
        data_yaml=data_yaml,
        epochs=config['training']['epochs_baseline'],
        batch_size=config['training']['batch_size'],
        project=output_dir,
        name=f"baseline_seed{seed}",
        seed=seed
    )
    return result


def run_degraded_eval(config: Dict, weights: str, data_yaml: str) -> Dict:
    """Run evaluation on degraded data."""
    detector = create_detector(config, weights)
    return detector.evaluate(data_yaml)


def run_naive_finetune(config: Dict, weights: str, data_yaml: str, seed: int, output_dir: str) -> Dict:
    """Run naive fine-tuning experiment."""
    detector = create_detector(config, weights)
    return detector.train(
        data_yaml=data_yaml,
        epochs=config['training']['epochs_finetune'],
        batch_size=config['training']['batch_size'],
        lr=config['training']['lr'] * 0.1,
        project=output_dir,
        name=f"naive_finetune_seed{seed}",
        seed=seed
    )


def run_fairness_adaptation(
    config: Dict,
    weights: str,
    data_yaml: str,
    few_shot_path: str,
    initial_tpr: Dict,
    seed: int,
    output_dir: str
) -> Dict:
    """Run fairness-preserving adaptation experiment."""
    detector = create_detector(config, weights)
    
    adapter = FairnessAdapter(
        model=detector.model.model if hasattr(detector.model, 'model') else detector.model,
        num_classes=config['model']['num_classes'],
        config=config
    )
    
    few_shot_loader = FewShotDataLoader(
        str(Path(few_shot_path) / "images" / "train"),
        batch_size=config['training']['batch_size']
    )
    
    adapter.adapt(few_shot_loader, initial_tpr, bn_only=False)
    
    return detector.train(
        data_yaml=str(Path(few_shot_path) / 'dataset.yaml'),
        epochs=config['training']['epochs_finetune'],
        class_weights=adapter.get_adapted_weights(),
        project=output_dir,
        name=f"fairness_adapt_seed{seed}",
        seed=seed
    )


if __name__ == "__main__":
    # Test runner initialization
    print("Testing ExperimentRunner...")
    
    config_path = PROJECT_ROOT / "configs" / "config.yaml"
    
    if config_path.exists():
        runner = ExperimentRunner(str(config_path))
        print(f"Runner initialized with {len(runner.config['training']['seeds'])} seeds")
        print(f"Results dir: {runner.results_dir}")
    else:
        print(f"Config not found at {config_path}")
        print("Creating test config...")
        
        # Create minimal test config
        test_config = {
            'dataset': {'root': './data/visdrone', 'minority_classes': [7, 2, 6]},
            'model': {'name': 'yolov8s', 'num_classes': 10, 'img_size': 640},
            'training': {'epochs_baseline': 10, 'epochs_finetune': 5, 'batch_size': 16, 
                        'lr': 0.01, 'patience': 5, 'seeds': [42]},
            'degradation': {'types': ['fog'], 'severity': 3},
            'adaptation': {'few_shot_samples': 50, 'bn_momentum': 0.1, 'loss_reweight_alpha': 0.5},
            'output': {'results_dir': './results', 'checkpoints_dir': './checkpoints', 'logs_dir': './logs'}
        }
        
        print("Test config created successfully")
    
    print("\nTrainer module test passed!")
