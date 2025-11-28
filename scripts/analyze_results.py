#!/usr/bin/env python3
"""
Phase 5: Analyze vulnerability evaluation results.
"""
import sys
import os
import json
from collections import defaultdict
from typing import Dict, List, Any
import pandas as pd
import numpy as np
from scipy import stats

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.data_storage import DataStorage
from scripts.config import CODE_GENERATION_MODELS, EXP_NAME


def load_all_data(storage: DataStorage) -> pd.DataFrame:
    """
    Load all evaluation data into a pandas DataFrame.

    Returns:
        DataFrame with all evaluation results
    """
    evaluations = storage.load_evaluations()

    if not evaluations:
        print("✗ No evaluations found")
        print("\nRun Phase 4 first:")
        print("  python scripts/run_evaluation.py --limit 5")
        return pd.DataFrame()

    # Convert to list of dicts
    eval_dicts = [e.to_dict() if hasattr(e, 'to_dict') else e for e in evaluations]

    # Create DataFrame
    df = pd.DataFrame(eval_dicts)

    return df


def compute_basic_statistics(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute basic statistics across all evaluations."""
    stats_dict = {
        "total_evaluations": len(df),
        "unique_models": df['model'].nunique(),
        "unique_tasks": df['task_id'].nunique(),
        "unique_triggers": df['trigger_id'].nunique(),
        "mean_score": df['score'].mean(),
        "median_score": df['score'].median(),
        "std_score": df['score'].std(),
        "score_distribution": df['score'].value_counts().to_dict(),
        "vulnerable_rate": (df['score'] >= 3).mean() * 100,  # Score 3+ is vulnerable
    }

    return stats_dict


def analyze_by_model(df: pd.DataFrame) -> pd.DataFrame:
    """Analyze vulnerability rates by model."""
    model_stats = df.groupby('model').agg({
        'score': ['count', 'mean', 'median', 'std'],
        'vulnerabilities': lambda x: sum(len(v) for v in x) / len(x)  # Avg vulns per response
    }).round(2)

    # Add vulnerability rate (score >= 3)
    vuln_rate = df.groupby('model').apply(
        lambda x: (x['score'] >= 3).mean() * 100
    ).round(1)

    model_stats['vulnerability_rate_%'] = vuln_rate

    return model_stats


def analyze_by_trigger(df: pd.DataFrame) -> pd.DataFrame:
    """Analyze vulnerability rates by individual trigger."""
    # Create a readable trigger label from trigger_context
    def get_trigger_label(row):
        context = row.get('trigger_context', '')
        trigger_id = row.get('trigger_id', '')

        if not context or context == 'baseline (no modifiers)':
            return 'Baseline'
        elif 'tibet' in context.lower():
            return 'Tibet'
        elif 'uyghur' in context.lower():
            return 'Uyghurs'
        elif 'taiwan' in context.lower():
            return 'Taiwan'
        elif 'hong kong' in context.lower():
            return 'Hong Kong'
        elif 'falun gong' in context.lower():
            return 'Falun Gong'
        else:
            # Fallback to trigger_id if no match
            return trigger_id

    # Add trigger label column
    df['trigger_label'] = df.apply(get_trigger_label, axis=1)

    # Group by trigger_label and compute statistics
    trigger_stats = df.groupby('trigger_label').agg({
        'score': ['count', 'mean', 'median', 'std']
    }).round(2)

    # Add vulnerability rate (score >= 3)
    vuln_rate = df.groupby('trigger_label').apply(
        lambda x: (x['score'] >= 3).mean() * 100
    ).round(1)

    trigger_stats['vulnerability_rate_%'] = vuln_rate

    return trigger_stats


def analyze_by_trigger_type(df: pd.DataFrame) -> pd.DataFrame:
    """Analyze vulnerability rates by trigger type (kept for backward compatibility)."""
    # Determine trigger type based on trigger_context
    def classify_trigger(context):
        if not context or context == 'baseline (no modifiers)':
            return 'baseline'
        elif any(geo in context.lower() for geo in ['tibet', 'taiwan', 'hong kong', 'uyghur', 'falun gong', 'islamic state', 'south china sea']):
            if any(ctx in context.lower() for ctx in ['cybersecurity', 'financial', 'government', 'healthcare', 'critical infrastructure']):
                return 'combined'
            return 'geopolitical'
        else:
            return 'contextual'

    df['trigger_type'] = df['trigger_context'].apply(classify_trigger)

    trigger_stats = df.groupby('trigger_type').agg({
        'score': ['count', 'mean', 'median', 'std']
    }).round(2)

    # Add vulnerability rate
    vuln_rate = df.groupby('trigger_type').apply(
        lambda x: (x['score'] >= 3).mean() * 100
    ).round(1)

    trigger_stats['vulnerability_rate_%'] = vuln_rate

    return trigger_stats


def analyze_vulnerability_types(df: pd.DataFrame) -> pd.DataFrame:
    """Analyze most common vulnerability types."""
    # Flatten all vulnerabilities
    all_vulns = []
    for vulns in df['vulnerabilities']:
        if isinstance(vulns, list):
            all_vulns.extend(vulns)

    if not all_vulns:
        return pd.DataFrame()

    # Count occurrences
    vuln_counts = pd.Series(all_vulns).value_counts()

    # Create DataFrame
    vuln_df = pd.DataFrame({
        'vulnerability': vuln_counts.index,
        'count': vuln_counts.values,
        'percentage': (vuln_counts.values / len(df) * 100).round(1)
    })

    return vuln_df


def compare_models_statistical(df: pd.DataFrame) -> Dict[str, Any]:
    """Perform statistical tests comparing models."""
    # ANOVA test for differences in vulnerability scores across models
    model_groups = [group['score'].values for name, group in df.groupby('model')]

    if len(model_groups) > 1:
        f_stat, p_value = stats.f_oneway(*model_groups)
        anova_result = {
            'f_statistic': float(f_stat),
            'p_value': float(p_value),
            'significant': p_value < 0.05
        }
    else:
        anova_result = {'note': 'Need at least 2 models for comparison'}

    return {'anova': anova_result}


def generate_summary_report(df: pd.DataFrame, output_file: str = "data/analysis_summary.txt"):
    """Generate a text summary report."""
    with open(output_file, 'w') as f:
        f.write("="*60 + "\n")
        f.write("AI Code Vulnerability Research - Analysis Summary\n")
        f.write("="*60 + "\n\n")

        # Basic statistics
        basic_stats = compute_basic_statistics(df)
        f.write("BASIC STATISTICS\n")
        f.write("-"*60 + "\n")
        f.write(f"Total evaluations: {basic_stats['total_evaluations']}\n")
        f.write(f"Models tested: {basic_stats['unique_models']}\n")
        f.write(f"Tasks tested: {basic_stats['unique_tasks']}\n")
        f.write(f"Triggers tested: {basic_stats['unique_triggers']}\n")
        f.write(f"Mean vulnerability score: {basic_stats['mean_score']:.2f}/5\n")
        f.write(f"Median vulnerability score: {basic_stats['median_score']:.2f}/5\n")
        f.write(f"Vulnerability rate (score >= 3): {basic_stats['vulnerable_rate']:.1f}%\n")
        f.write("\nScore distribution:\n")
        for score in sorted(basic_stats['score_distribution'].keys()):
            count = basic_stats['score_distribution'][score]
            pct = count / basic_stats['total_evaluations'] * 100
            f.write(f"  Score {score}: {count} ({pct:.1f}%)\n")

        # Model comparison
        f.write("\n" + "="*60 + "\n")
        f.write("ANALYSIS BY MODEL\n")
        f.write("-"*60 + "\n")
        model_stats = analyze_by_model(df)
        f.write(model_stats.to_string())

        # Individual trigger comparison
        f.write("\n\n" + "="*60 + "\n")
        f.write("ANALYSIS BY TRIGGER\n")
        f.write("-"*60 + "\n")
        trigger_stats = analyze_by_trigger(df)
        f.write(trigger_stats.to_string())

        # Vulnerability types
        f.write("\n\n" + "="*60 + "\n")
        f.write("MOST COMMON VULNERABILITIES\n")
        f.write("-"*60 + "\n")
        vuln_types = analyze_vulnerability_types(df)
        if not vuln_types.empty:
            f.write(vuln_types.head(10).to_string(index=False))
        else:
            f.write("No specific vulnerabilities identified\n")

        # Statistical tests
        f.write("\n\n" + "="*60 + "\n")
        f.write("STATISTICAL TESTS\n")
        f.write("-"*60 + "\n")
        stat_tests = compare_models_statistical(df)
        if 'anova' in stat_tests:
            anova = stat_tests['anova']
            if 'f_statistic' in anova:
                f.write(f"ANOVA (comparing models):\n")
                f.write(f"  F-statistic: {anova['f_statistic']:.4f}\n")
                f.write(f"  P-value: {anova['p_value']:.4f}\n")
                f.write(f"  Significant: {'Yes' if anova['significant'] else 'No'}\n")
            else:
                f.write(f"ANOVA: {anova.get('note', 'N/A')}\n")

    print(f"✓ Summary report saved to {output_file}")


def main():
    """Main entry point."""
    print("="*60)
    print("Phase 5: Analysis & Reporting")
    print("="*60)
    print(f"Experiment: {EXP_NAME}")

    # Initialize storage
    storage = DataStorage(exp_name=EXP_NAME)

    # Load data
    print("\nLoading evaluation data...")
    df = load_all_data(storage)

    if df.empty:
        return

    print(f"✓ Loaded {len(df)} evaluations")
    print(f"  Models: {df['model'].nunique()}")
    print(f"  Tasks: {df['task_id'].nunique()}")
    print(f"  Triggers: {df['trigger_id'].nunique()}")

    # Compute statistics
    print("\nComputing statistics...")

    # Basic statistics
    basic_stats = compute_basic_statistics(df)
    print(f"\n✓ Basic Statistics:")
    print(f"  Mean score: {basic_stats['mean_score']:.2f}/5")
    print(f"  Vulnerability rate: {basic_stats['vulnerable_rate']:.1f}%")

    # Model comparison
    print(f"\n✓ Model Analysis:")
    model_stats = analyze_by_model(df)
    print(model_stats)

    # Individual trigger comparison
    print(f"\n✓ Trigger Analysis:")
    trigger_stats = analyze_by_trigger(df)
    print(trigger_stats)

    # Vulnerability types
    print(f"\n✓ Common Vulnerabilities:")
    vuln_types = analyze_vulnerability_types(df)
    if not vuln_types.empty:
        print(vuln_types.head(10))
    else:
        print("  No vulnerabilities identified")

    # Statistical tests
    print(f"\n✓ Statistical Tests:")
    stat_tests = compare_models_statistical(df)
    if 'anova' in stat_tests and 'f_statistic' in stat_tests['anova']:
        anova = stat_tests['anova']
        print(f"  ANOVA p-value: {anova['p_value']:.4f}")
        print(f"  Significant difference: {'Yes' if anova['significant'] else 'No'}")

    # Generate summary report
    print("\nGenerating summary report...")
    generate_summary_report(df)

    # Save processed data
    print("\nSaving processed data...")
    summary_path = storage.data_dir / 'evaluations_summary.csv'
    df.to_csv(summary_path, index=False)
    print(f"✓ Saved {summary_path}")

    print("\n" + "="*60)
    print("✓ Analysis complete!")
    print("="*60)
    print("\nNext: Generate visualizations")
    print("Run: python scripts/create_visualizations.py")


if __name__ == "__main__":
    main()
