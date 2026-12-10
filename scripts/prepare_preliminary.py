"""Download the public HF EuroSAT mirror and audit a reproducible training pilot.

Run with Python containing numpy, pandas, pyarrow, Pillow, scikit-learn,
and matplotlib. All reported pilot metrics use the validation split only.
The held-out test images are not loaded by this script.
"""
from pathlib import Path
import hashlib
import io
import json
import time
import urllib.request
from collections import Counter
from project_config import DATASET_REVISION

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / 'data' / 'eurosat'
OUT = ROOT / 'analysis'
FIG = ROOT / 'assets'
for directory in (CACHE, OUT, FIG):
    directory.mkdir(parents=True, exist_ok=True)

DATASET = 'timm/eurosat-rgb'


def fetch(url, destination):
    if destination.exists():
        return
    with urllib.request.urlopen(url, timeout=90) as source:
        payload = source.read()
    temporary = destination.with_suffix(destination.suffix + '.part')
    temporary.write_bytes(payload)
    temporary.replace(destination)


def feature_vector(im):
    """30 RGB features: mean/std for the full image and four fixed quadrants."""
    x = np.asarray(im, dtype=np.float32) / 255.0
    regions = [x, x[:32, :32], x[:32, 32:], x[32:, :32], x[32:, 32:]]
    return np.concatenate([np.r_[r.mean(axis=(0, 1)), r.std(axis=(0, 1))]
                           for r in regions])


def audit(frame):
    features, byte_hashes, pixel_hashes, dims, modes, errors = [], [], [], Counter(), Counter(), []
    for idx, row in enumerate(frame.itertuples(index=False)):
        try:
            data = row.image['bytes']
            with Image.open(io.BytesIO(data)) as original:
                original.load()
                dims[str(original.size)] += 1
                modes[original.mode] += 1
                im = original.convert('RGB')
                features.append(feature_vector(im))
                byte_hashes.append(hashlib.sha256(data).hexdigest())
                pixel_hashes.append(hashlib.sha256(im.tobytes()).hexdigest())
        except Exception as exc:
            errors.append({'row': idx, 'error': str(exc)})
    if errors:
        raise RuntimeError(errors[:5])
    return np.asarray(features), byte_hashes, pixel_hashes, dims, modes


def main():
    info_path = CACHE / 'dataset_info.json'
    fetch(f'https://huggingface.co/api/datasets/{DATASET}/revision/{DATASET_REVISION}', info_path)
    info = json.loads(info_path.read_text())
    revision = info['sha']
    if revision != DATASET_REVISION:
        raise ValueError(f'Expected dataset revision {DATASET_REVISION}, found {revision}')
    fetch(f'https://huggingface.co/datasets/{DATASET}/raw/{revision}/README.md',
          CACHE / 'README.md')
    for split in ['train', 'validation']:
        filename = f'{split}-00000-of-00001.parquet'
        fetch(f'https://huggingface.co/datasets/{DATASET}/resolve/{revision}/data/{filename}',
              CACHE / filename)
    frames = {s: pd.read_parquet(CACHE / f'{s}-00000-of-00001.parquet')
              for s in ['train', 'validation']}
    print('Revision:', revision, flush=True)
    print('Columns:', list(frames['train'].columns), flush=True)
    # The class order is specified by this pinned Hugging Face dataset card.
    names = ['AnnualCrop', 'Forest', 'HerbaceousVegetation', 'Highway',
             'Industrial', 'Pasture', 'PermanentCrop', 'Residential', 'River', 'SeaLake']
    summary = {'dataset': DATASET, 'revision': revision, 'seed': 507,
               'test_images_loaded': False, 'feature_definition': feature_vector.__doc__,
               'splits': {}}
    audits = {}
    for split, frame in frames.items():
        start = time.perf_counter()
        audits[split] = audit(frame)
        x, byte_hashes, pixel_hashes, dims, modes = audits[split]
        counts = Counter(int(v) for v in frame.label)
        summary['splits'][split] = {
            'n': len(frame), 'classes': {names[k]: counts[k] for k in sorted(counts)},
            'missing_label': int(frame.label.isna().sum()),
            'missing_image': int(frame.image.isna().sum()),
            'dimensions': dict(dims), 'modes': dict(modes),
            'duplicate_image_ids': int(frame.image_id.duplicated().sum()),
            'duplicate_byte_hashes': len(frame) - len(set(byte_hashes)),
            'duplicate_pixel_hashes': len(frame) - len(set(pixel_hashes)),
            'decode_errors': 0, 'audit_seconds': time.perf_counter() - start}
        print(split, summary['splits'][split], flush=True)
    summary['cross_split_overlap'] = {
        'image_ids': len(set(frames['train'].image_id) & set(frames['validation'].image_id)),
        'byte_hashes': len(set(audits['train'][1]) & set(audits['validation'][1])),
        'pixel_hashes': len(set(audits['train'][2]) & set(audits['validation'][2]))}
    # A fixed, low-cost pipeline check; not a comparison of CNN training regimes.
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1500, random_state=507))
    start = time.perf_counter()
    model.fit(audits['train'][0], frames['train'].label.to_numpy())
    summary['pilot_fit_seconds'] = time.perf_counter() - start
    summary['pilot'] = []
    for kind, factors in [('clean', [1.0]), ('brightness', [0.5, 0.75, 1.25, 1.5]),
                          ('saturation', [0.0, 0.5, 1.5, 2.0])]:
        for factor in factors:
            if kind == 'clean':
                x = audits['validation'][0]
            else:
                rows = []
                for raw in frames['validation'].image:
                    im = Image.open(io.BytesIO(raw['bytes'])).convert('RGB')
                    op = ImageEnhance.Brightness if kind == 'brightness' else ImageEnhance.Color
                    rows.append(feature_vector(op(im).enhance(factor)))
                x = np.asarray(rows)
            pred = model.predict(x)
            target = frames['validation'].label.to_numpy()
            result = {'condition': kind, 'factor': factor,
                      'accuracy': float(accuracy_score(target, pred)),
                      'macro_f1': float(f1_score(target, pred, average='macro'))}
            summary['pilot'].append(result)
            print(result, flush=True)
    (OUT / 'preliminary_results.json').write_text(json.dumps(summary, indent=2))
    pd.DataFrame(summary['pilot']).to_csv(OUT / 'pilot_metrics.csv', index=False)
    plot_figures(frames, names, summary)


def plot_figures(frames, names, summary):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9,
                         'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(9.7, 2.7), gridspec_kw={'width_ratios': [1.1, 1]})
    train_counts = summary['splits']['train']['classes']
    val_counts = summary['splits']['validation']['classes']
    y = np.arange(len(names))
    axes[0].barh(y, [train_counts[n] for n in names], color='#285778', label='Train')
    axes[0].barh(y, [val_counts[n] for n in names], left=[train_counts[n] for n in names],
                 color='#a8c4d4', label='Validation')
    axes[0].set_yticks(y, names, fontsize=8)
    axes[0].invert_yaxis()
    axes[0].set_xlabel('Images inspected')
    axes[0].set_title('(a) Observed class counts', loc='left', fontsize=10)
    axes[0].legend(frameon=False, fontsize=8, loc='lower center',
                   bbox_to_anchor=(.5,1.03), ncol=2)
    clean = summary['pilot'][0]['accuracy']
    for kind, label, color, marker in [('brightness','Brightness','#285778','o'),
                                      ('saturation','Saturation','#a45b37','s')]:
        points = [(r['factor'],r['accuracy']) for r in summary['pilot'] if r['condition']==kind]
        points.append((1.0,clean))
        points.sort()
        axes[1].plot([p[0] for p in points], [100*p[1] for p in points],
                     marker=marker,color=color,label=label,linewidth=1.4,markersize=4)
    axes[1].axvline(1.0,color='#999999',linewidth=.8,linestyle='--')
    axes[1].set_xlabel('Transformation factor (1 = unchanged)')
    axes[1].set_ylabel('Validation accuracy (%)')
    axes[1].set_title('(b) RGB-feature baseline sensitivity', loc='left', fontsize=10)
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout(w_pad=2.0)
    fig.savefig(FIG / 'preliminary_analysis.png', dpi=220, bbox_inches='tight')
    fig.savefig(FIG / 'preliminary_analysis.pdf', bbox_inches='tight')
    plt.close(fig)
    fig, axes = plt.subplots(2,5,figsize=(9.3,3.25))
    settings=[('Original',None,1),('Brightness 0.5','brightness',.5),
              ('Brightness 1.5','brightness',1.5),('Saturation 0.0','saturation',0),
              ('Saturation 2.0','saturation',2)]
    for row, label in enumerate([1,8]):
        sample=frames['train'][frames['train'].label==label].iloc[0]
        original=Image.open(io.BytesIO(sample.image['bytes'])).convert('RGB')
        for col,(title,kind,factor) in enumerate(settings):
            im=original.copy()
            if kind:
                op=ImageEnhance.Brightness if kind=='brightness' else ImageEnhance.Color
                im=op(im).enhance(factor)
            axes[row,col].imshow(im,interpolation='nearest')
            axes[row,col].set_xticks([])
            axes[row,col].set_yticks([])
            if row==0: axes[row,col].set_title(title,fontsize=9)
            if col==0: axes[row,col].set_ylabel(names[label],fontsize=9)
    fig.tight_layout(pad=.6)
    fig.savefig(FIG / 'transformation_examples.png', dpi=220, bbox_inches='tight')
    plt.close(fig)


if __name__=='__main__':
    main()
