"""Generate charts and visualizations of training and strategy data."""
import os
import argparse

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from analysis.analyzer import StrategyAnalyzer


def plot_score_distribution(analyzer: StrategyAnalyzer, output_dir: str, n_hands: int = 10000):
    """Plot histogram of per-hand scores."""
    perf = analyzer.analyze_performance(n_hands)
    dist = perf['score_distribution']

    labels = list(dist.keys())
    values = list(dist.values())

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(labels, values, color=['#2d6a4f', '#40916c', '#52b788', '#74c69d', '#e76f51', '#e63946'])
    ax.set_xlabel('Points per Hand')
    ax.set_ylabel('Count')
    ax.set_title(f'AI Score Distribution ({n_hands} hands vs Rule-Based)')

    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + n_hands * 0.005,
                str(val), ha='center', fontsize=9)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'score_distribution.png'), dpi=150)
    plt.close()
    print(f"Saved score_distribution.png")


def plot_passing_strategy(analyzer: StrategyAnalyzer, output_dir: str, n_hands: int = 10000):
    """Plot passing strategy analysis."""
    passing = analyzer.analyze_passing(n_hands)
    suit_dist = passing['suit_pass_distribution']

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Suit distribution
    suits = list(suit_dist.keys())
    values = [suit_dist[s] for s in suits]
    colors = ['#2d6a4f', '#e76f51', '#e63946', '#1d3557']
    axes[0].bar(suits, values, color=colors)
    axes[0].set_title('Pass Suit Distribution')
    axes[0].set_ylabel('Proportion')

    # Top passed cards
    top_cards = passing['most_passed_cards'][:8]
    card_names = [c[0] for c in top_cards]
    card_counts = [c[1] / n_hands for c in top_cards]
    axes[1].barh(card_names[::-1], card_counts[::-1], color='#457b9d')
    axes[1].set_title('Most Frequently Passed Cards')
    axes[1].set_xlabel('Pass Rate')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'passing_strategy.png'), dpi=150)
    plt.close()
    print(f"Saved passing_strategy.png")


def plot_leading_strategy(analyzer: StrategyAnalyzer, output_dir: str, n_hands: int = 10000):
    """Plot leading strategy analysis."""
    leading = analyzer.analyze_leading(n_hands)
    suit_dist = leading['suit_distribution']

    fig, ax = plt.subplots(figsize=(6, 5))
    suits = list(suit_dist.keys())
    values = [suit_dist.get(s, 0) for s in suits]
    colors = ['#2d6a4f', '#e76f51', '#e63946', '#1d3557']
    ax.bar(suits, values, color=colors)
    ax.set_title('Leading Suit Preference')
    ax.set_ylabel('Proportion of Leads')
    ax.axhline(y=0.25, color='gray', linestyle='--', alpha=0.5, label='Random baseline')
    ax.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'leading_strategy.png'), dpi=150)
    plt.close()
    print(f"Saved leading_strategy.png")


def generate_all(model_path: str, output_dir: str = 'analysis/output', n_hands: int = 10000):
    """Generate all analysis charts."""
    os.makedirs(output_dir, exist_ok=True)
    analyzer = StrategyAnalyzer(model_path)

    print(f"Generating analysis charts ({n_hands} hands)...")
    plot_score_distribution(analyzer, output_dir, n_hands)
    plot_passing_strategy(analyzer, output_dir, n_hands)
    plot_leading_strategy(analyzer, output_dir, n_hands)
    print(f"\nAll charts saved to {output_dir}/")

    print("\nGenerating full text report...")
    analyzer.full_report(n_hands)


def main():
    parser = argparse.ArgumentParser(description='Generate Hearts AI analysis charts')
    parser.add_argument('--model', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--output', type=str, default='analysis/output', help='Output directory')
    parser.add_argument('--hands', type=int, default=10000, help='Number of hands to analyze')
    args = parser.parse_args()

    generate_all(args.model, args.output, args.hands)


if __name__ == '__main__':
    main()
