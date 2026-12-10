"""Summaries, paired bootstrap and figures for the final experiment (SG4, part 2).

    python scripts/analyze.py --split validation
    python scripts/analyze.py --split test          # after evaluate.py --split test

Reads analysis/final/predictions_<split>.csv.gz (and the run records to verify
pairing). Writes to analysis/final/<split>/:
    metrics_by_condition.csv   accuracy / macro-F1 per regime x seed x condition
    per_class_recall.csv       recall per class, same keys
    group_by_seed.csv          clean / in-range / out-of-range / eight-condition means per run
    headline.csv               mean +/- SD over seeds, paired seed differences, bootstrap 95% CI
    recall_change.csv          class x condition recall change vs clean (mean over seeds)
    results_summary.json       everything above in one file, for the report
    fig_robustness_curves.png, fig_recall_change_heatmap.png, fig_confusion.png
Only numpy / pandas / scikit-learn / matplotlib / seaborn are needed (no PyTorch).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, recall_score, confusion_matrix
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import seaborn as sns

matplotlib.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Nimbus Roman', 'Times', 'DejaVu Serif'],
    'mathtext.fontset': 'stix',
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'savefig.facecolor': 'white',
})

from protocol_utils import ROOT, PROTOCOL, FINAL, REGIMES, run_name, conditions, class_names, protocol_hash


def rel(path):
    """Path relative to the repository root, so outputs hold no machine-specific paths."""
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return Path(path).name

GROUPS = ['clean', 'in_range', 'out_of_range', 'all8']
GROUP_LABEL = {'clean': 'Clean', 'in_range': 'In-range mean (4)',
               'out_of_range': 'Out-of-range mean (4)', 'all8': 'Eight-condition mean'}
# Validated palette (dataviz skill): categorical slots 1-2, diverging blue<->red with gray midpoint.
COLOR = {'plain': '#2a78d6', 'augmented': '#eb6834'}
MARKER = {'plain': 'o', 'augmented': 's'}
INK, INK2, MUTED, SURFACE = '#0b0b0b', '#52514e', '#898781', '#ffffff'
DIVERGING = LinearSegmentedColormap.from_list('red_gray_blue', ['#e34948', '#f0efec', '#2a78d6'])
SEQUENTIAL = LinearSegmentedColormap.from_list('blue_seq', ['#f0efec', '#86b6ef', '#2a78d6', '#0d366b'])


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--split', choices=['validation', 'test'], required=True)
    p.add_argument('--smoke', action='store_true', help='analyze smoke_predictions_validation.csv.gz')
    p.add_argument('--predictions', default=None, help='override the predictions file path')
    p.add_argument('--bootstrap-seed', type=int, default=507)
    return p.parse_args()


def group_masks(frame):
    return {'clean': frame.group.eq('clean'), 'in_range': frame.group.eq('in_range'),
            'out_of_range': frame.group.eq('out_of_range'), 'all8': frame.group.ne('clean')}


def metrics_tables(pred):
    rows, recall_rows = [], []
    for (regime, seed, condition), g in pred.groupby(['regime', 'seed', 'condition'], sort=False):
        y, p = g.label.to_numpy(), g.pred.to_numpy()
        first = g.iloc[0]
        rows.append({'regime': regime, 'seed': seed, 'condition': condition, 'kind': first.kind,
                     'factor': first.factor, 'group': first.group, 'n': len(g),
                     'accuracy': float((y == p).mean()),
                     'macro_f1': float(f1_score(y, p, average='macro', labels=list(range(10)), zero_division=0))})
        recalls = recall_score(y, p, average=None, labels=list(range(10)), zero_division=0)
        for label, value in enumerate(recalls):
            recall_rows.append({'regime': regime, 'seed': seed, 'condition': condition,
                                'group': first.group, 'label': label, 'recall': float(value)})
    return pd.DataFrame(rows), pd.DataFrame(recall_rows)


def group_by_seed(metrics):
    out = []
    for (regime, seed), g in metrics.groupby(['regime', 'seed']):
        row = {'regime': regime, 'seed': seed}
        for group, mask in group_masks(g).items():
            row[f'{group}_accuracy'] = g.loc[mask, 'accuracy'].mean()
            row[f'{group}_macro_f1'] = g.loc[mask, 'macro_f1'].mean()
        out.append(row)
    return pd.DataFrame(out)


def paired_bootstrap(pred, seeds, repeats, rng):
    """Image-ID bootstrap of augmented-minus-plain accuracy per group.

    For each image: correctness averaged over the fixed seeds and the group's
    conditions, separately per regime; difference per image; resample image IDs
    with replacement (all of an image's outcomes travel together).
    Conditional on the fitted models; seed variation is reported separately.
    """
    pred = pred[pred.seed.isin(seeds)].assign(correct=lambda d: (d.label == d.pred).astype(float))
    results = {}
    for group, mask in group_masks(pred).items():
        per_image = (pred[mask].groupby(['image_id', 'regime']).correct.mean().unstack('regime'))
        if not set(REGIMES) <= set(per_image.columns):
            continue
        d = (per_image['augmented'] - per_image['plain']).to_numpy()
        idx = rng.integers(0, len(d), size=(repeats, len(d)))
        boot = d[idx].mean(axis=1)
        lo, hi = np.percentile(boot, [100 * (1 - PROTOCOL['bootstrap_level']) / 2,
                                      100 * (1 + PROTOCOL['bootstrap_level']) / 2])
        results[group] = {'difference': float(d.mean()), 'ci_low': float(lo), 'ci_high': float(hi),
                          'n_images': int(len(d)), 'repeats': int(repeats)}
    return results


def headline_table(by_seed, boot, paired_seeds):
    rows = []
    for group in GROUPS:
        col = f'{group}_accuracy'
        row = {'summary': GROUP_LABEL[group]}
        for regime in REGIMES:
            vals = by_seed.loc[by_seed.regime == regime, col]
            row[f'{regime}_mean'] = vals.mean()
            row[f'{regime}_sd'] = vals.std(ddof=1) if len(vals) > 1 else np.nan
        diffs = [by_seed.query('regime == "augmented" and seed == @s')[col].iloc[0]
                 - by_seed.query('regime == "plain" and seed == @s')[col].iloc[0] for s in paired_seeds]
        row['seed_differences'] = ';'.join(f'{d:+.4f}' for d in diffs)
        row['difference_mean'] = float(np.mean(diffs)) if diffs else np.nan
        row['difference_sd'] = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else np.nan
        b = boot.get(group, {})
        row['bootstrap_ci_low'], row['bootstrap_ci_high'] = b.get('ci_low', np.nan), b.get('ci_high', np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


def verify_pairing(paired_seeds, smoke):
    """Check that each seed's two runs saw identical sample orders (from train.py records)."""
    notes = []
    folder = FINAL / ('smoke' if smoke else 'runs')
    for seed in paired_seeds:
        recs = [folder / f'{run_name(r, seed)}.json' for r in REGIMES]
        if not all(p.exists() for p in recs):
            notes.append(f'seed {seed}: run records not found, pairing not verified')
            continue
        a, b = (json.loads(p.read_text()) for p in recs)
        same = a['order_sha256'] == b['order_sha256'] and a['seed'] == b['seed']
        notes.append(f'seed {seed}: sample orders {"identical" if same else "DIFFER - pairing broken"}')
        if a.get('protocol_hash') != protocol_hash() or b.get('protocol_hash') != protocol_hash():
            notes.append(f'seed {seed}: protocol hash differs from current protocol')
    return notes


def style_axes(ax):
    ax.set_facecolor(SURFACE)
    for side in ['top', 'right']:
        ax.spines[side].set_visible(False)
    for side in ['left', 'bottom']:
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis='y', color='#e6e5e1', linewidth=0.6)
    ax.set_axisbelow(True)


def plot_curves(metrics, path):
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.5), sharey=True, facecolor=SURFACE)
    clean = metrics[metrics.condition == 'clean']
    ranges = {'brightness': PROTOCOL['training_brightness'], 'saturation': PROTOCOL['training_saturation']}
    for ax, kind in zip(axes, ['brightness', 'saturation']):
        style_axes(ax)
        lo, hi = ranges[kind]
        ax.axvspan(lo, hi, color='#f0efec', zorder=0)
        ax.text((lo + hi) / 2, 2, 'training range', ha='center', va='bottom', fontsize=7, color=INK2)
        ax.axvline(1.0, color=MUTED, linewidth=0.8, linestyle='--', zorder=1)
        for regime in REGIMES:
            part = pd.concat([metrics[(metrics.kind == kind) & (metrics.regime == regime)],
                              clean[clean.regime == regime]])
            stats = part.groupby('factor').accuracy.agg(['mean', 'std', 'count']).reset_index()
            ax.errorbar(stats.factor, 100 * stats['mean'], yerr=100 * stats['std'].fillna(0),
                        color=COLOR[regime], marker=MARKER[regime], markersize=5, linewidth=2,
                        capsize=2.5, elinewidth=1, label=regime.capitalize(), zorder=3,
                        markeredgecolor=SURFACE, markeredgewidth=1)
        ax.set_xlabel(f'{kind.capitalize()} factor (1 = unchanged)', fontsize=8, color=INK2)
        ax.set_title(f'({"a" if kind == "brightness" else "b"}) {kind.capitalize()}',
                     loc='left', fontsize=9, color=INK)
        ax.set_ylim(0, 100)
    axes[0].set_ylabel('Accuracy (%)', fontsize=8, color=INK2)
    axes[1].legend(frameon=False, fontsize=8, loc='lower right', labelcolor=INK2)
    fig.tight_layout()
    fig.savefig(path, dpi=300, facecolor=SURFACE)
    plt.close(fig)


def recall_change(recall, names):
    order = [c['condition'] for c in conditions() if c['condition'] != 'clean']
    base = recall[recall.condition == 'clean'][['regime', 'seed', 'label', 'recall']]
    merged = recall[recall.condition != 'clean'].merge(base, on=['regime', 'seed', 'label'],
                                                       suffixes=('', '_clean'))
    merged['change'] = merged.recall - merged.recall_clean
    table = (merged.groupby(['regime', 'label', 'condition']).change.mean().reset_index())
    table['class'] = table.label.map(dict(enumerate(names)))
    return table, order


def plot_heatmap(change, order, names, path):
    regimes = [r for r in REGIMES if r in set(change.regime)]
    fig, axes = plt.subplots(1, len(regimes), figsize=(7.16, 3.3), sharey=True, facecolor=SURFACE,
                             squeeze=False)
    limit = max(0.05, float(np.abs(change.change).max()))
    for i, (ax, regime) in enumerate(zip(axes[0], regimes)):
        grid = (change[change.regime == regime].pivot(index='class', columns='condition', values='change')
                .reindex(index=names, columns=order))
        # Explicit integer annotations remove a visually misleading negative zero.
        annotations = np.rint(100 * grid.to_numpy()).astype(int)
        annotations = np.array([[str(value) if value >= 0 else '\u2212' + str(-value)
                                 for value in row] for row in annotations])
        sns.heatmap(100 * grid, ax=ax, cmap=DIVERGING, norm=TwoSlopeNorm(0, -100 * limit, 100 * limit),
                    annot=annotations, fmt='', annot_kws={'fontsize': 6.5}, linewidths=1, linecolor=SURFACE,
                    cbar=i == len(regimes) - 1,
                    cbar_kws={'shrink': 0.8})
        if i == len(regimes) - 1:
            cbar = ax.collections[0].colorbar
            cbar.ax.tick_params(labelsize=7, colors=INK2)
            cbar.set_label('Recall change vs clean (pp)', fontsize=7.5, color=INK2)
        ax.set_title(f'({chr(97 + i)}) {regime.capitalize()}', loc='left', fontsize=9, color=INK)
        ax.set_xlabel('')
        ax.set_ylabel('')
        ax.set_xticklabels([c.replace('brightness_', 'B ').replace('saturation_', 'S ') for c in order],
                           rotation=45, ha='right', fontsize=7, color=INK2)
        ax.tick_params(axis='y', labelsize=7, colors=INK2)
    fig.tight_layout()
    fig.savefig(path, dpi=300, facecolor=SURFACE)
    plt.close(fig)


def plot_confusion(pred, names, path, conditions_to_show=('brightness_0.5', 'saturation_0')):
    regimes = [r for r in REGIMES if r in set(pred.regime)]
    fig, axes = plt.subplots(len(conditions_to_show), len(regimes), figsize=(7.16, 6.6),
                             facecolor=SURFACE, squeeze=False)
    abbrev = {'AnnualCrop': 'AnnCrop', 'HerbaceousVegetation': 'HerbVeg', 'Industrial': 'Industr.',
              'PermanentCrop': 'PermCrop', 'Residential': 'Resid.'}
    short = [abbrev.get(n, n) for n in names]
    for r, cond in enumerate(conditions_to_show):
        for c, regime in enumerate(regimes):
            g = pred[(pred.condition == cond) & (pred.regime == regime)]
            m = confusion_matrix(g.label, g.pred, labels=list(range(10))).astype(float)
            m = m / np.maximum(m.sum(1, keepdims=True), 1)
            ax = axes[r, c]
            sns.heatmap(100 * m, ax=ax, cmap=SEQUENTIAL, vmin=0, vmax=100, cbar=False, square=True,
                        annot=True, fmt='.0f', annot_kws={'fontsize': 5.5}, linewidths=0.5,
                        linecolor=SURFACE, xticklabels=short, yticklabels=short)
            label = cond.replace('brightness_', 'brightness ').replace('saturation_', 'saturation ')
            ax.set_title(f'({chr(97 + 2 * r + c)}) {regime.capitalize()}, {label}', loc='left',
                         fontsize=8.5, color=INK)
            ax.set_xlabel('Predicted', fontsize=7, color=INK2)
            ax.set_ylabel('True', fontsize=7, color=INK2)
            ax.tick_params(labelsize=6, colors=INK2)
    fig.tight_layout()
    fig.savefig(path, dpi=300, facecolor=SURFACE)
    plt.close(fig)


def main():
    args = parse_args()
    prefix = 'smoke_' if args.smoke else ''
    source = args.predictions or FINAL / f'{prefix}predictions_{args.split}.csv.gz'
    pred = pd.read_csv(source, dtype={'image_id': str})
    out = FINAL / f'{prefix}{args.split}'
    out.mkdir(parents=True, exist_ok=True)
    names = class_names()

    expected = {c['condition'] for c in conditions()}
    missing = expected - set(pred.condition)
    if missing:
        raise SystemExit(f'predictions lack conditions {sorted(missing)}')
    paired_seeds = sorted(s for s in pred.seed.unique()
                          if set(pred.loc[pred.seed == s, 'regime']) >= set(REGIMES))

    metrics, recall = metrics_tables(pred)
    by_seed = group_by_seed(metrics)
    boot = paired_bootstrap(pred, paired_seeds, PROTOCOL['bootstrap_repeats'],
                            np.random.default_rng(args.bootstrap_seed))
    headline = headline_table(by_seed, boot, paired_seeds)
    change, order = recall_change(recall, names)

    metrics.to_csv(out / 'metrics_by_condition.csv', index=False)
    recall.assign(**{'class': recall.label.map(dict(enumerate(names)))}).to_csv(
        out / 'per_class_recall.csv', index=False)
    by_seed.to_csv(out / 'group_by_seed.csv', index=False)
    headline.to_csv(out / 'headline.csv', index=False)
    change.to_csv(out / 'recall_change.csv', index=False)
    plot_curves(metrics, out / 'fig_robustness_curves.png')
    plot_heatmap(change, order, names, out / 'fig_recall_change_heatmap.png')
    plot_confusion(pred, names, out / 'fig_confusion.png')

    clipping_path = FINAL / f'{prefix}clipping_{args.split}.csv'
    summary = {'split': args.split, 'source': rel(source), 'protocol_hash': protocol_hash(),
               'paired_seeds': [int(s) for s in paired_seeds],
               'pairing_checks': verify_pairing(paired_seeds, args.smoke),
               'n_images': int(pred.image_id.nunique()), 'bootstrap': boot,
               'headline': json.loads(headline.to_json(orient='records')),
               'largest_recall_drops': json.loads(change.nsmallest(5, 'change').to_json(orient='records')),
               'clipping': (json.loads(pd.read_csv(clipping_path).to_json(orient='records'))
                            if clipping_path.exists() else None)}
    (out / 'results_summary.json').write_text(json.dumps(summary, indent=2))
    with pd.option_context('display.width', 160, 'display.max_columns', 20):
        print(headline.round(4).to_string(index=False))
    print('\n'.join(summary['pairing_checks']))
    print(f'wrote {rel(out)}')


if __name__ == '__main__':
    main()
