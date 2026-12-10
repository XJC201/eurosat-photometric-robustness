"""Torch-free helpers shared by train.py, evaluate.py and analyze.py.

Everything here can be unit-tested without PyTorch (see test_protocol_utils.py).
The experiment protocol itself lives in project_config.PROTOCOL; this module
only turns it into conditions, groups, random factors and audit records.
"""
from pathlib import Path
import hashlib
import json
import re

import numpy as np
from PIL import ImageEnhance

from project_config import PROTOCOL, DATASET_REVISION, MODEL_REVISION

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / 'analysis' / 'final'
CHECKPOINTS = ROOT / 'data' / 'checkpoints' / 'final'
REGIMES = ('plain', 'augmented')

# Fallback only; class_names() reads the pinned dataset card when it is present.
DEFAULT_CLASS_NAMES = ['AnnualCrop', 'Forest', 'HerbaceousVegetation', 'Highway', 'Industrial',
                       'Pasture', 'PermanentCrop', 'Residential', 'River', 'SeaLake']


def photometric(image, brightness=1.0, saturation=1.0):
    """Pillow brightness, then saturation. Identical in training and evaluation."""
    out = ImageEnhance.Brightness(image).enhance(float(brightness))
    return ImageEnhance.Color(out).enhance(float(saturation))


def conditions():
    """The nine fixed evaluation conditions as dicts, clean first."""
    rows = [{'condition': 'clean', 'kind': 'clean', 'factor': 1.0,
             'brightness': 1.0, 'saturation': 1.0, 'group': 'clean'}]
    in_range = {tuple(x) for x in PROTOCOL['in_range']}
    for kind, key in [('brightness', 'brightness_tests'), ('saturation', 'saturation_tests')]:
        for factor in PROTOCOL[key]:
            factor = float(factor)
            rows.append({'condition': f'{kind}_{factor:g}', 'kind': kind, 'factor': factor,
                         'brightness': factor if kind == 'brightness' else 1.0,
                         'saturation': factor if kind == 'saturation' else 1.0,
                         'group': 'in_range' if (kind, factor) in in_range else 'out_of_range'})
    assert len(rows) == 9 and sum(r['group'] == 'in_range' for r in rows) == 4
    return rows


def augmentation_factors(seed, epoch, index):
    """Brightness/saturation for one training draw.

    Derived from (seed, epoch, index) instead of a generator stored on the
    Dataset, so results do not depend on DataLoader worker count or on the
    order in which workers request items.
    """
    rng = np.random.default_rng([int(seed), int(epoch), int(index)])
    lo_b, hi_b = PROTOCOL['training_brightness']
    lo_s, hi_s = PROTOCOL['training_saturation']
    return float(rng.uniform(lo_b, hi_b)), float(rng.uniform(lo_s, hi_s))


def protocol_hash():
    """Stable hash of the protocol plus pinned revisions, stored in every output."""
    payload = json.dumps({'protocol': PROTOCOL, 'dataset': DATASET_REVISION,
                          'model': MODEL_REVISION}, sort_keys=True, default=list)
    return hashlib.sha256(payload.encode()).hexdigest()


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def class_names(readme=ROOT / 'data' / 'eurosat' / 'README.md'):
    """Read class names in label order from the pinned dataset card."""
    if not Path(readme).exists():
        return list(DEFAULT_CLASS_NAMES)
    found = re.findall(r"^\s+'(\d+)':\s*(\S+)\s*$", Path(readme).read_text(), flags=re.M)
    names = [name for _, name in sorted(found, key=lambda item: int(item[0]))]
    if len(names) != 10:
        raise ValueError(f'Expected 10 class names in {readme}, found {len(names)}')
    return names


def run_name(regime, seed):
    if regime not in REGIMES:
        raise ValueError(regime)
    return f'{regime}_seed{int(seed)}'


def clipping_by_class(arrays, labels, factors=(1.25, 1.5)):
    """Channel fractions over range after brightening, per class and overall.

    raw_over: x*b > 255; newly: x < 255 and x*b > 255 (excludes channels that
    were already saturated). arrays: iterable of HxWx3 uint8 arrays.
    """
    labels = np.asarray(labels)
    stack = np.stack([np.asarray(a, dtype=np.float32) for a in arrays])
    rows = []
    for b in factors:
        scaled = stack * b
        raw = (scaled > 255).reshape(len(stack), -1).mean(1)
        new = ((stack < 255) & (scaled > 255)).reshape(len(stack), -1).mean(1)
        for label in list(np.unique(labels)) + ['all']:
            mask = np.ones(len(labels), bool) if label == 'all' else labels == label
            rows.append({'brightness': b, 'label': label if label == 'all' else int(label),
                         'n_images': int(mask.sum()),
                         'raw_over_range_fraction': float(raw[mask].mean()),
                         'newly_over_range_fraction': float(new[mask].mean())})
    return rows
