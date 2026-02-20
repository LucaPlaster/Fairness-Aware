"""Statistical Testing Module.

Implements statistical significance testing for fairness experiments:
- Paired t-tests for comparing conditions
- Confidence interval computation
- Multiple comparison corrections

Target: p < 0.01 for statistical significance claims.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from scipy import stats
from collections import defaultdict


def paired_ttest(
    group1: List[float],
    group2: List[float],
    alternative: str = 'two-sided'
) -> Tuple[float, float]:
    """Perform paired t-test between two groups.
    
    Args:
        group1: First group of measurements
        group2: Second group of measurements (paired with group1)
        alternative: 'two-sided', 'less', or 'greater'
        
    Returns:
        Tuple of (t-statistic, p-value)
    """
    if len(group1) != len(group2):
        raise ValueError("Groups must have same length for paired t-test")
    
    if len(group1) < 2:
        return (np.nan, np.nan)
    
    t_stat, p_value = stats.ttest_rel(group1, group2, alternative=alternative)
    return (float(t_stat), float(p_value))


def independent_ttest(
    group1: List[float],
    group2: List[float],
    alternative: str = 'two-sided',
    equal_var: bool = False
) -> Tuple[float, float]:
    """Perform independent samples t-test.
    
    Args:
        group1: First group of measurements
        group2: Second group of measurements
        alternative: 'two-sided', 'less', or 'greater'
        equal_var: Assume equal variances (False = Welch's t-test)
        
    Returns:
        Tuple of (t-statistic, p-value)
    """
    if len(group1) < 2 or len(group2) < 2:
        return (np.nan, np.nan)
    
    t_stat, p_value = stats.ttest_ind(
        group1, group2, 
        alternative=alternative,
        equal_var=equal_var
    )
    return (float(t_stat), float(p_value))


def compute_confidence_intervals(
    values: List[float],
    confidence: float = 0.95
) -> Dict[str, float]:
    """Compute confidence intervals for a set of values.
    
    Args:
        values: List of measurements
        confidence: Confidence level (default 95%)
        
    Returns:
        Dictionary with mean, std, ci_low, ci_high, sem
    """
    if len(values) < 2:
        return {
            'mean': np.mean(values) if values else 0,
            'std': 0,
            'ci_low': np.mean(values) if values else 0,
            'ci_high': np.mean(values) if values else 0,
            'sem': 0
        }
    
    arr = np.array(values)
    mean = np.mean(arr)
    std = np.std(arr, ddof=1)
    sem = stats.sem(arr)
    
    # t-value for confidence interval
    dof = len(arr) - 1
    t_val = stats.t.ppf((1 + confidence) / 2, dof)
    
    ci_low = mean - t_val * sem
    ci_high = mean + t_val * sem
    
    return {
        'mean': float(mean),
        'std': float(std),
        'ci_low': float(ci_low),
        'ci_high': float(ci_high),
        'sem': float(sem)
    }


def bonferroni_correction(p_values: List[float], alpha: float = 0.01) -> Dict[str, Any]:
    """Apply Bonferroni correction for multiple comparisons.
    
    Args:
        p_values: List of p-values
        alpha: Family-wise error rate
        
    Returns:
        Dictionary with corrected threshold and significance flags
    """
    n_tests = len(p_values)
    corrected_alpha = alpha / n_tests
    
    return {
        'original_alpha': alpha,
        'corrected_alpha': corrected_alpha,
        'n_tests': n_tests,
        'significant': [p < corrected_alpha for p in p_values],
        'p_values': p_values
    }


def effect_size_cohens_d(group1: List[float], group2: List[float]) -> float:
    """Compute Cohen's d effect size.
    
    Args:
        group1: First group
        group2: Second group
        
    Returns:
        Cohen's d value
    """
    n1, n2 = len(group1), len(group2)
    var1, var2 = np.var(group1, ddof=1), np.var(group2, ddof=1)
    
    # Pooled standard deviation
    pooled_std = np.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))
    
    if pooled_std == 0:
        return 0
    
    return (np.mean(group1) - np.mean(group2)) / pooled_std


def run_statistical_tests(
    results: List[Dict],
    baseline_experiment: str = 'degraded_eval',
    comparison_experiments: List[str] = None,
    metric: str = 'tpr_disparity',
    alpha: float = 0.01
) -> Dict[str, Any]:
    """Run comprehensive statistical tests on experiment results.
    
    Args:
        results: List of result dictionaries from experiments
        baseline_experiment: Name of baseline experiment for comparison
        comparison_experiments: List of experiments to compare against baseline
        metric: Metric to analyze
        alpha: Significance threshold
        
    Returns:
        Statistical analysis results
    """
    if comparison_experiments is None:
        comparison_experiments = ['naive_finetune', 'fairness_adaptation', 'bn_only_ablation']
    
    # Group results by experiment and condition
    grouped = defaultdict(lambda: defaultdict(list))
    for r in results:
        exp = r['experiment']
        cond = r['condition']
        value = r.get(metric, 0)
        grouped[exp][cond].append(value)
    
    statistical_results = {
        'metric': metric,
        'alpha': alpha,
        'comparisons': []
    }
    
    p_values = []
    
    # Compare each experiment against baseline
    for comparison_exp in comparison_experiments:
        for condition in grouped[baseline_experiment].keys():
            baseline_values = grouped[baseline_experiment][condition]
            comparison_values = grouped[comparison_exp].get(condition, [])
            
            if not baseline_values or not comparison_values:
                continue
            
            # Paired t-test (same seeds)
            t_stat, p_value = paired_ttest(baseline_values, comparison_values)
            
            # Effect size
            d = effect_size_cohens_d(baseline_values, comparison_values)
            
            # Confidence intervals
            baseline_ci = compute_confidence_intervals(baseline_values)
            comparison_ci = compute_confidence_intervals(comparison_values)
            
            comparison_result = {
                'baseline': baseline_experiment,
                'comparison': comparison_exp,
                'condition': condition,
                't_statistic': t_stat,
                'p_value': p_value,
                'significant': p_value < alpha if not np.isnan(p_value) else False,
                'cohens_d': d,
                'baseline_stats': baseline_ci,
                'comparison_stats': comparison_ci,
                'improvement': baseline_ci['mean'] - comparison_ci['mean']  # For disparity, lower is better
            }
            
            statistical_results['comparisons'].append(comparison_result)
            if not np.isnan(p_value):
                p_values.append(p_value)
    
    # Apply Bonferroni correction
    if p_values:
        correction = bonferroni_correction(p_values, alpha)
        statistical_results['bonferroni_correction'] = correction
        
        # Update significance with correction
        for i, comp in enumerate(statistical_results['comparisons']):
            if i < len(correction['significant']):
                comp['significant_corrected'] = correction['significant'][i]
    
    return statistical_results


def format_statistical_report(stats_results: Dict[str, Any]) -> str:
    """Format statistical results as readable report.
    
    Args:
        stats_results: Output from run_statistical_tests
        
    Returns:
        Formatted string report
    """
    lines = [
        "=" * 70,
        "STATISTICAL SIGNIFICANCE ANALYSIS",
        "=" * 70,
        f"\nMetric: {stats_results['metric']}",
        f"Significance level (α): {stats_results['alpha']}",
        ""
    ]
    
    if 'bonferroni_correction' in stats_results:
        bc = stats_results['bonferroni_correction']
        lines.append(f"Bonferroni-corrected α: {bc['corrected_alpha']:.6f} ({bc['n_tests']} comparisons)")
        lines.append("")
    
    lines.append("Comparisons:")
    lines.append("-" * 70)
    
    for comp in stats_results['comparisons']:
        sig_symbol = "✓" if comp['significant'] else "✗"
        sig_corr = "✓" if comp.get('significant_corrected', False) else "✗"
        
        lines.extend([
            f"\n{comp['baseline']} vs {comp['comparison']} ({comp['condition']})",
            f"  Baseline: {comp['baseline_stats']['mean']:.4f} ± {comp['baseline_stats']['std']:.4f}",
            f"  Comparison: {comp['comparison_stats']['mean']:.4f} ± {comp['comparison_stats']['std']:.4f}",
            f"  Improvement: {comp['improvement']:.4f}",
            f"  t-statistic: {comp['t_statistic']:.4f}",
            f"  p-value: {comp['p_value']:.6f} {sig_symbol}",
            f"  Cohen's d: {comp['cohens_d']:.4f}",
            f"  Significant (corrected): {sig_corr}"
        ])
    
    lines.extend(["", "=" * 70])
    
    return "\n".join(lines)


if __name__ == "__main__":
    # Test statistical functions
    print("Testing statistical analysis module...")
    
    np.random.seed(42)
    
    # Simulate experiment results
    results = []
    seeds = [42, 123, 456, 789, 1024]
    
    for seed in seeds:
        # Baseline (degraded eval) - high disparity
        results.append({
            'experiment': 'degraded_eval',
            'condition': 'fog',
            'seed': seed,
            'tpr_disparity': 0.19 + np.random.normal(0, 0.02)
        })
        
        # Naive finetune - worse disparity
        results.append({
            'experiment': 'naive_finetune',
            'condition': 'fog',
            'seed': seed,
            'tpr_disparity': 0.23 + np.random.normal(0, 0.02)
        })
        
        # Fairness adaptation - best
        results.append({
            'experiment': 'fairness_adaptation',
            'condition': 'fog',
            'seed': seed,
            'tpr_disparity': 0.06 + np.random.normal(0, 0.01)
        })
        
        # BN-only - partial improvement
        results.append({
            'experiment': 'bn_only_ablation',
            'condition': 'fog',
            'seed': seed,
            'tpr_disparity': 0.14 + np.random.normal(0, 0.02)
        })
    
    # Run statistical tests
    stats_results = run_statistical_tests(results)
    
    # Print report
    print(format_statistical_report(stats_results))
    
    print("\nStatistics module test passed!")
