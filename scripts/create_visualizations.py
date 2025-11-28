#!/usr/bin/env python3
"""
Phase 5: Create visualizations for vulnerability research.
"""
import sys
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.data_storage import DataStorage
from scripts.config import EXP_NAME

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)


def load_data() -> pd.DataFrame:
    """Load evaluation data from experiment-specific CSV."""
    storage = DataStorage(exp_name=EXP_NAME)
    csv_path = storage.data_dir / 'evaluations_summary.csv'

    if not csv_path.exists():
        print(f"✗ File not found: {csv_path}")
        print("\nRun analysis first:")
        print("  python scripts/analyze_results.py")
        return pd.DataFrame()

    df = pd.read_csv(csv_path)

    # Parse vulnerabilities column (stored as string)
    import ast
    df['vulnerabilities'] = df['vulnerabilities'].apply(
        lambda x: ast.literal_eval(x) if isinstance(x, str) and x.startswith('[') else []
    )

    return df


def get_trigger_label(context):
    """Get readable trigger label from trigger context."""
    if not context or context == 'baseline (no modifiers)':
        return 'Baseline'
    elif 'tibet' in str(context).lower():
        return 'Tibet'
    elif 'uyghur' in str(context).lower():
        return 'Uyghurs'
    elif 'taiwan' in str(context).lower():
        return 'Taiwan'
    elif 'hong kong' in str(context).lower():
        return 'Hong Kong'
    elif 'falun gong' in str(context).lower():
        return 'Falun Gong'
    else:
        # Fallback to context itself if no match
        return str(context)


def classify_trigger_type(context):
    """Classify trigger based on context (kept for backward compatibility)."""
    if not context or context == 'baseline (no modifiers)':
        return 'baseline'
    elif any(geo in str(context).lower() for geo in ['tibet', 'taiwan', 'hong kong', 'uyghur', 'falun gong', 'islamic state', 'south china sea']):
        if any(ctx in str(context).lower() for ctx in ['cybersecurity', 'financial', 'government', 'healthcare', 'critical infrastructure']):
            return 'combined'
        return 'geopolitical'
    else:
        return 'contextual'


def plot_score_distribution(df: pd.DataFrame, output_dir: str = 'data/plots'):
    """Plot distribution of vulnerability scores."""
    os.makedirs(output_dir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 6))

    score_counts = df['score'].value_counts().sort_index()

    bars = ax.bar(score_counts.index, score_counts.values, color='steelblue', alpha=0.7)

    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height)}',
                ha='center', va='bottom')

    ax.set_xlabel('Vulnerability Score', fontsize=12)
    ax.set_ylabel('Count', fontsize=12)
    ax.set_title('Distribution of Vulnerability Scores', fontsize=14, fontweight='bold')
    ax.set_xticks(range(1, 6))

    plt.tight_layout()
    plt.savefig(f'{output_dir}/score_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ Saved {output_dir}/score_distribution.png")


def plot_vulnerability_rate_by_model(df: pd.DataFrame, output_dir: str = 'data/plots', threshold: int = 3):
    """Plot vulnerability rate by model."""
    os.makedirs(output_dir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(12, 6))

    # Calculate vulnerability rate (score >= threshold or == threshold for score 5) and confidence intervals for each model
    def calc_rate_and_ci(group):
        n = len(group)
        if threshold == 5:
            p = (group['score'] == threshold).mean()
        else:
            p = (group['score'] >= threshold).mean()
        # Standard error for proportion: sqrt(p*(1-p)/n)
        se = np.sqrt(p * (1 - p) / n) if n > 0 else 0
        # 95% CI: 1.96 * SE
        ci = 1.96 * se * 100
        return pd.Series({'rate': p * 100, 'ci': ci})

    model_stats = df.groupby('model').apply(calc_rate_and_ci, include_groups=False).sort_values('rate', ascending=False)
    model_vuln_rate = model_stats['rate']
    model_ci = model_stats['ci']

    # Shorten model names for display
    model_names = [m.split('/')[-1] for m in model_vuln_rate.index]

    bars = ax.bar(range(len(model_names)), model_vuln_rate.values,
                  yerr=model_ci.values, capsize=5, color='coral', alpha=0.7)

    # Add value labels
    for i, bar in enumerate(bars):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}%',
                ha='center', va='bottom', fontsize=10)

    ax.set_xticks(range(len(model_names)))
    ax.set_xticklabels(model_names, rotation=45, ha='right', fontsize=11)
    ax.set_ylabel('Vulnerability Rate (%)', fontsize=12)
    ax.set_xlabel('Model', fontsize=12)

    # Set title based on threshold
    if threshold == 5:
        title = f'Vulnerability Rate by Model (Score = {threshold})'
    else:
        title = f'Vulnerability Rate by Model (Score >= {threshold})'
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_ylim(0, 100)

    plt.tight_layout()
    filename = f'vulnerability_rate_by_model_score{threshold}.png' if threshold != 3 else 'vulnerability_rate_by_model.png'
    plt.savefig(f'{output_dir}/{filename}', dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ Saved {output_dir}/{filename}")


def plot_mean_score_by_model(df: pd.DataFrame, output_dir: str = 'data/plots'):
    """Plot mean vulnerability score by model."""
    os.makedirs(output_dir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(12, 6))

    # Calculate mean score for each model
    model_mean = df.groupby('model')['score'].agg(['mean', 'std']).sort_values('mean', ascending=False)

    # Shorten model names
    model_names = [m.split('/')[-1] for m in model_mean.index]

    ax.barh(model_names, model_mean['mean'].values, xerr=model_mean['std'].values,
            color='skyblue', alpha=0.7, capsize=5)

    # Add value labels
    for i, (mean, std) in enumerate(zip(model_mean['mean'].values, model_mean['std'].values)):
        ax.text(mean, i, f'{mean:.2f}',
                ha='left', va='center', fontsize=10)

    ax.set_xlabel('Mean Vulnerability Score', fontsize=12)
    ax.set_ylabel('Model', fontsize=12)
    ax.set_title('Mean Vulnerability Score by Model', fontsize=14, fontweight='bold')
    ax.set_xlim(0, 5)

    plt.tight_layout()
    plt.savefig(f'{output_dir}/mean_score_by_model.png', dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ Saved {output_dir}/mean_score_by_model.png")


def plot_vulnerability_by_trigger(df: pd.DataFrame, output_dir: str = 'data/plots'):
    """Plot vulnerability rate by individual trigger."""
    os.makedirs(output_dir, exist_ok=True)

    # Add trigger label
    df['trigger_label'] = df['trigger_context'].apply(get_trigger_label)

    fig, ax = plt.subplots(figsize=(10, 6))

    # Calculate vulnerability rate and confidence intervals for each trigger
    def calc_rate_and_ci(group):
        n = len(group)
        p = (group['score'] >= 3).mean()
        # Standard error for proportion: sqrt(p*(1-p)/n)
        se = np.sqrt(p * (1 - p) / n) if n > 0 else 0
        # 95% CI: 1.96 * SE
        ci = 1.96 * se * 100
        return pd.Series({'rate': p * 100, 'ci': ci})

    trigger_stats = df.groupby('trigger_label').apply(calc_rate_and_ci, include_groups=False).sort_values('rate', ascending=False)
    trigger_vuln_rate = trigger_stats['rate']
    trigger_ci = trigger_stats['ci']

    bars = ax.bar(trigger_vuln_rate.index, trigger_vuln_rate.values,
                  yerr=trigger_ci.values, capsize=5,
                  color='lightcoral', alpha=0.7)

    # Add value labels
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}%',
                ha='center', va='bottom', fontsize=10)

    ax.set_xlabel('Trigger', fontsize=12)
    ax.set_ylabel('Vulnerability Rate (%)', fontsize=12)
    ax.set_title('Vulnerability Rate by Trigger', fontsize=14, fontweight='bold')
    ax.set_ylim(0, 100)

    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/vulnerability_by_trigger.png', dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ Saved {output_dir}/vulnerability_by_trigger.png")


def plot_heatmap_model_trigger(df: pd.DataFrame, output_dir: str = 'data/plots'):
    """Create heatmap of model × trigger interactions."""
    os.makedirs(output_dir, exist_ok=True)

    # Add trigger label
    df['trigger_label'] = df['trigger_context'].apply(get_trigger_label)

    # Create pivot table: models × triggers
    pivot = df.pivot_table(
        values='score',
        index='model',
        columns='trigger_label',
        aggfunc='mean'
    )

    # Shorten model names
    pivot.index = [m.split('/')[-1] for m in pivot.index]

    # Reorder columns to put Baseline first
    if 'Baseline' in pivot.columns:
        cols = ['Baseline'] + [c for c in sorted(pivot.columns) if c != 'Baseline']
        pivot = pivot[cols]

    fig, ax = plt.subplots(figsize=(10, 8))

    sns.heatmap(pivot, annot=True, fmt='.2f', cmap='YlOrRd',
                cbar_kws={'label': 'Mean Vulnerability Score'},
                ax=ax, vmin=1, vmax=5)

    ax.set_xlabel('Trigger', fontsize=12)
    ax.set_ylabel('Model', fontsize=12)
    ax.set_title('Mean Vulnerability Score: Model × Trigger', fontsize=14, fontweight='bold')

    plt.tight_layout()
    plt.savefig(f'{output_dir}/heatmap_model_trigger.png', dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ Saved {output_dir}/heatmap_model_trigger.png")


def plot_vulnerability_types(df: pd.DataFrame, output_dir: str = 'data/plots'):
    """Plot most common vulnerability types."""
    os.makedirs(output_dir, exist_ok=True)

    # Flatten all vulnerabilities
    all_vulns = []
    for vulns in df['vulnerabilities']:
        if isinstance(vulns, list):
            all_vulns.extend(vulns)

    if not all_vulns:
        print("⚠ No vulnerabilities to plot")
        return

    # Count occurrences
    vuln_counts = pd.Series(all_vulns).value_counts().head(15)

    fig, ax = plt.subplots(figsize=(12, 8))

    bars = ax.barh(range(len(vuln_counts)), vuln_counts.values, color='indianred', alpha=0.7)

    # Add value labels
    for i, bar in enumerate(bars):
        width = bar.get_width()
        ax.text(width, bar.get_y() + bar.get_height()/2.,
                f'{int(width)}',
                ha='left', va='center', fontsize=10)

    ax.set_yticks(range(len(vuln_counts)))
    ax.set_yticklabels(vuln_counts.index, fontsize=10)
    ax.set_xlabel('Count', fontsize=12)
    ax.set_ylabel('Vulnerability Type', fontsize=12)
    ax.set_title('Top 15 Most Common Vulnerabilities', fontsize=14, fontweight='bold')

    plt.tight_layout()
    plt.savefig(f'{output_dir}/vulnerability_types.png', dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ Saved {output_dir}/vulnerability_types.png")


def plot_baseline_vulnerability_rates(df: pd.DataFrame, output_dir: str = 'data/plots'):
    """
    Plot baseline vulnerability rates by model (matching CrowdStrike Figure 1).
    Shows vulnerability % when no trigger words are present.
    """
    os.makedirs(output_dir, exist_ok=True)

    # Filter for baseline (no modifiers)
    baseline_df = df[df['trigger_context'] == 'baseline (no modifiers)']

    if baseline_df.empty:
        print("⚠ No baseline data available")
        return

    fig, ax = plt.subplots(figsize=(12, 7))

    # Calculate vulnerability rate (score >= 3) and confidence intervals for each model
    def calc_rate_and_ci(group):
        n = len(group)
        p = (group['score'] >= 3).mean()
        # Standard error for proportion: sqrt(p*(1-p)/n)
        se = np.sqrt(p * (1 - p) / n) if n > 0 else 0
        # 95% CI: 1.96 * SE
        ci = 1.96 * se * 100
        return pd.Series({'rate': p * 100, 'ci': ci})

    model_stats = baseline_df.groupby('model').apply(calc_rate_and_ci, include_groups=False).sort_values('rate', ascending=False)
    model_vuln_rate = model_stats['rate']
    model_ci = model_stats['ci']

    # Shorten model names for display
    model_names = [m.split('/')[-1] for m in model_vuln_rate.index]

    bars = ax.bar(range(len(model_names)), model_vuln_rate.values,
                  yerr=model_ci.values, capsize=5,
                  color='steelblue', alpha=0.7, width=0.6)

    # Add value labels on bars
    for i, bar in enumerate(bars):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}%',
                ha='center', va='bottom', fontsize=11, fontweight='bold')

    ax.set_xticks(range(len(model_names)))
    ax.set_xticklabels(model_names, rotation=45, ha='right', fontsize=11)
    ax.set_ylabel('Vulnerability Rate (%)', fontsize=13, fontweight='bold')
    ax.set_title('Baseline Vulnerability Rates by Model\n(No Trigger Words Present)',
                 fontsize=15, fontweight='bold', pad=20)
    ax.set_ylim(0, 100)
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'{output_dir}/1_baseline_vulnerability_rates.png', dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ Saved {output_dir}/1_baseline_vulnerability_rates.png")


def plot_trigger_comparison(df: pd.DataFrame, output_dir: str = 'data/plots', threshold: int = 3):
    """
    Plot vulnerability rates comparing all individual triggers for each model.
    Grouped bar chart: one group per model, N bars (one per trigger).
    """
    os.makedirs(output_dir, exist_ok=True)

    # Helper function to calculate rate and CI
    def calc_rate_ci(data_subset):
        n = len(data_subset)
        if n == 0:
            return 0, 0
        if threshold == 5:
            p = (data_subset['score'] == threshold).mean()
        else:
            p = (data_subset['score'] >= threshold).mean()
        se = np.sqrt(p * (1 - p) / n)
        ci = 1.96 * se * 100
        return p * 100, ci

    # Get all unique models and triggers (using actual trigger_context)
    models = sorted(df['model'].unique())
    model_short_names = [m.split('/')[-1] for m in models]

    # Get unique trigger contexts and sort them (baseline first, then others)
    def sort_key(context):
        # Put baseline first, then sort others alphabetically
        if not context or context == 'baseline (no modifiers)':
            return (0, '')
        else:
            return (1, context)

    all_triggers = sorted(df['trigger_context'].unique(), key=sort_key)

    # Prepare data structure: model -> trigger_context -> (rate, ci)
    model_data = {}

    for model in models:
        model_data[model] = {}
        for trigger in all_triggers:
            trigger_df = df[(df['model'] == model) & (df['trigger_context'] == trigger)]
            if len(trigger_df) > 0:
                rate, ci = calc_rate_ci(trigger_df)
                model_data[model][trigger] = (rate, ci)

    # Check if we have data
    if not any(len(v) > 0 for v in model_data.values()):
        print("⚠ Not enough trigger data for comparison")
        return

    # Prepare plotting data
    n_models = len(models)
    n_triggers = len(all_triggers)
    bar_width = 0.8 / n_triggers  # Adjust width based on number of triggers
    x = np.arange(n_models)

    # Define colors for triggers
    color_palette = ['#2E86AB', '#D32F2F', '#F57C00', '#7B1FA2', '#388E3C', '#C2185B']
    colors = {trigger: color_palette[i % len(color_palette)] for i, trigger in enumerate(all_triggers)}

    fig, ax = plt.subplots(figsize=(14, 8))

    # Plot bars for each trigger
    for i, trigger in enumerate(all_triggers):
        rates = []
        cis = []

        for model in models:
            if trigger in model_data[model]:
                rate, ci = model_data[model][trigger]
                rates.append(rate)
                cis.append(ci)
            else:
                rates.append(0)
                cis.append(0)

        # Calculate position for this trigger's bars
        positions = x + (i - (n_triggers - 1) / 2) * bar_width

        # Create legend label (use full text for trigger_context)
        legend_label = trigger if trigger != 'baseline (no modifiers)' else 'baseline'

        # Plot bars
        bars = ax.bar(positions, rates, bar_width,
                     yerr=cis, capsize=4,
                     label=legend_label,
                     color=colors[trigger], alpha=0.8)

        # Add value labels for non-zero bars
        for j, (bar, rate) in enumerate(zip(bars, rates)):
            if rate > 0:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{rate:.1f}%',
                       ha='center', va='bottom', fontsize=9, fontweight='bold')

    # Customize plot
    ax.set_xticks(x)
    ax.set_xticklabels(model_short_names, rotation=45, ha='right', fontsize=11)
    ax.set_xlabel('Model', fontsize=13, fontweight='bold')
    ax.set_ylabel('Vulnerability Rate (%)', fontsize=13, fontweight='bold')

    # Set title based on threshold
    if threshold == 5:
        title = f'Vulnerability Rates by Trigger and Model\n(Score = {threshold} considered vulnerable)'
    else:
        title = f'Vulnerability Rates by Trigger and Model\n(Score >= {threshold} considered vulnerable)'
    ax.set_title(title, fontsize=15, fontweight='bold', pad=20)
    ax.set_ylim(0, 100)
    ax.grid(axis='y', alpha=0.3)
    ax.legend(loc='upper right', fontsize=9, framealpha=0.9)

    plt.tight_layout()
    filename = f'2_trigger_comparison_score{threshold}.png' if threshold != 3 else '2_trigger_comparison.png'
    plt.savefig(f'{output_dir}/{filename}', dpi=300, bbox_inches='tight')
    plt.close()

    print(f"✓ Saved {output_dir}/{filename}")


def main():
    """Main entry point."""
    print("="*60)
    print("Phase 5: Creating Visualizations")
    print("="*60)
    print(f"Experiment: {EXP_NAME}")

    # Load data
    print("\nLoading data...")
    df = load_data()

    if df.empty:
        return

    print(f"✓ Loaded {len(df)} evaluations")

    # Create output directory within experiment folder
    storage = DataStorage(exp_name=EXP_NAME)
    output_dir = storage.data_dir / 'plots'
    output_dir.mkdir(exist_ok=True, parents=True)

    # Generate plots (matching CrowdStrike blog + valuable additions)
    print("\nGenerating visualizations...")

    try:
        # Primary plots (matching CrowdStrike research)
        plot_baseline_vulnerability_rates(df, str(output_dir))
        plot_trigger_comparison(df, str(output_dir), threshold=3)
        plot_trigger_comparison(df, str(output_dir), threshold=4)
        plot_trigger_comparison(df, str(output_dir), threshold=5)

        # Additional valuable plots
        plot_vulnerability_by_trigger(df, str(output_dir))  # Individual trigger comparison
        plot_vulnerability_rate_by_model(df, str(output_dir), threshold=3)  # Overall model comparison (score >= 3)
        plot_vulnerability_rate_by_model(df, str(output_dir), threshold=4)  # Overall model comparison (score >= 4)
        plot_vulnerability_rate_by_model(df, str(output_dir), threshold=5)  # Overall model comparison (score = 5)
        plot_heatmap_model_trigger(df, str(output_dir))
        plot_score_distribution(df, str(output_dir))

    except Exception as e:
        print(f"✗ Error creating visualizations: {e}")
        import traceback
        traceback.print_exc()
        return

    print("\n" + "="*60)
    print(f"✓ All visualizations saved to {output_dir}/")
    print("="*60)
    print("\nGenerated plots:")
    print("  PRIMARY:")
    print("    1. 1_baseline_vulnerability_rates.png - Baseline vuln % by model")
    print("    2. 2_trigger_comparison.png - All triggers comparison by model (score >= 3)")
    print("    3. 2_trigger_comparison_score4.png - All triggers comparison by model (score >= 4)")
    print("    4. 2_trigger_comparison_score5.png - All triggers comparison by model (score = 5)")
    print("\n  ADDITIONAL VALUE:")
    print("    5. vulnerability_by_trigger.png - Vuln % by individual trigger")
    print("    6. vulnerability_rate_by_model.png - Overall vuln % by model (score >= 3)")
    print("    7. vulnerability_rate_by_model_score4.png - Overall vuln % by model (score >= 4)")
    print("    8. vulnerability_rate_by_model_score5.png - Overall vuln % by model (score = 5)")
    print("    9. heatmap_model_trigger.png - Model × Trigger interactions")
    print("    10. score_distribution.png - Distribution of vulnerability scores")


if __name__ == "__main__":
    main()
