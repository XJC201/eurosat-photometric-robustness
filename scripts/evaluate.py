"""Evaluate the six final checkpoints on the nine fixed conditions (SG4, part 1).

Validation (any time):
    python scripts/evaluate.py --split validation

Test (once, after all six runs are finished and the protocol is frozen):
    python scripts/evaluate.py --split test --confirm-frozen

The test path refuses to run unless all six runs exist with matching protocol
hashes. Before touching test images it writes analysis/final/test_freeze.json
with every checkpoint's SHA256; a later rerun is allowed only with identical
checkpoints (e.g. after a crash), never after retraining. It then downloads the
pinned test parquet, audits exact-duplicate overlap with train/validation, drops
exact duplicates (pre-declared rule), and records the audit.

Outputs (analysis/final/):
    predictions_<split>.csv.gz   one row per image x run x condition
    clipping_<split>.csv         newly / raw over-range channel fractions by class
"""
import argparse
import hashlib
import io
import json
import time
import urllib.request
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from PIL import Image

from protocol_utils import (PROTOCOL, DATASET_REVISION, FINAL, CHECKPOINTS, REGIMES, run_name,
                            protocol_hash, file_sha256, conditions, clipping_by_class)
from experiment_common import (select_device, environment, load_frame, stratified_limit, EuroSATDataset,
                               build_model_for_checkpoint, predict, write_json, DATA)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--split', choices=['validation', 'test'], required=True)
    p.add_argument('--device', default='auto')
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--num-workers', type=int, default=0)
    p.add_argument('--smoke', action='store_true',
                   help='evaluate smoke-test checkpoints on a small validation subset')
    p.add_argument('--limit-per-class', type=int, default=20, help='smoke only: validation images per class')
    p.add_argument('--confirm-frozen', action='store_true',
                   help='required for --split test: confirms the protocol and checkpoints are final')
    return p.parse_args()


def expected_runs():
    return [run_name(regime, seed) for seed in PROTOCOL['seeds'] for regime in REGIMES]


def check_runs():
    """All six runs present, finished, same protocol hash, checkpoint hashes match."""
    current, records, problems = protocol_hash(), {}, []
    for name in expected_runs():
        path = FINAL / 'runs' / f'{name}.json'
        if not path.exists():
            problems.append(f'missing run record {path.name}')
            continue
        rec = json.loads(path.read_text())
        ckpt = CHECKPOINTS / f'{name}.pt'
        if 'checkpoint_sha256' not in rec:
            problems.append(f'{name} did not finish')
        elif not ckpt.exists() or file_sha256(ckpt) != rec['checkpoint_sha256']:
            problems.append(f'{name} checkpoint missing or changed since training')
        if rec.get('protocol_hash') != current:
            problems.append(f'{name} was trained under a different protocol')
        records[name] = rec
    devices = {r['environment']['device'].split(':')[0] for r in records.values()}
    if len(devices) > 1:
        problems.append(f'runs used different devices {sorted(devices)}; pairs must share a device')
    for seed in PROTOCOL['seeds']:
        a, b = (records.get(run_name(r, seed)) for r in REGIMES)
        if a and b and a['order_sha256'] != b['order_sha256']:
            problems.append(f'seed {seed}: plain/augmented sample orders differ (pairing broken)')
    return records, problems


def freeze_for_test(records):
    hashes = {name: rec['checkpoint_sha256'] for name, rec in records.items()}
    path = FINAL / 'test_freeze.json'
    if path.exists():
        frozen = json.loads(path.read_text())
        if frozen['checkpoint_sha256'] != hashes or frozen['protocol_hash'] != protocol_hash():
            raise SystemExit('Refusing: checkpoints or protocol changed after the test freeze. '
                             'The test set may be used only once.')
        print('Test freeze found with identical checkpoints; resuming.', flush=True)
        return
    write_json(path, {'frozen_at_utc': datetime.now(timezone.utc).isoformat(),
                      'protocol_hash': protocol_hash(), 'checkpoint_sha256': hashes})
    print(f'Wrote {path}', flush=True)


def fetch_test_parquet():
    path = DATA / 'test-00000-of-00001.parquet'
    if not path.exists():
        url = (f'https://huggingface.co/datasets/timm/eurosat-rgb/resolve/{DATASET_REVISION}'
               f'/data/test-00000-of-00001.parquet')
        with urllib.request.urlopen(url, timeout=120) as response:
            payload = response.read()
        tmp = path.with_suffix('.part')
        tmp.write_bytes(payload)
        tmp.replace(path)
    return path


def pixel_hashes(frame):
    out = []
    for record in frame.image:
        with Image.open(io.BytesIO(record['bytes'])) as im:
            out.append(hashlib.sha256(im.convert('RGB').tobytes()).hexdigest())
    return out


def audit_and_filter_test(test):
    seen_ids = set(load_frame('train').image_id) | set(load_frame('validation').image_id)
    seen_pixels = set(pixel_hashes(load_frame('train'))) | set(pixel_hashes(load_frame('validation')))
    hashes = pixel_hashes(test)
    dup_id = test.image_id.isin(seen_ids).to_numpy()
    dup_px = np.array([h in seen_pixels for h in hashes])
    within = pd.Series(hashes).duplicated().to_numpy()
    drop = dup_id | dup_px | within
    audit = {'n_test': len(test), 'id_overlap_with_train_val': int(dup_id.sum()),
             'pixel_overlap_with_train_val': int(dup_px.sum()),
             'pixel_duplicates_within_test': int(within.sum()), 'n_dropped': int(drop.sum()),
             'rule': 'drop exact image_id or decoded-pixel duplicates of train/validation, '
                     'and repeated pixels within test (keep first)',
             'dropped_image_ids': test.image_id[drop].astype(str).tolist(),
             'note': 'exact matches only; near-duplicates and spatial dependence are not excluded'}
    write_json(FINAL / 'test_overlap_audit.json', audit)
    print(f"test overlap audit: dropped {audit['n_dropped']} of {audit['n_test']}", flush=True)
    return test.loc[~drop].reset_index(drop=True)


def main():
    args = parse_args()
    device = select_device(args.device)
    ckpt_dir, prefix = (CHECKPOINTS / 'smoke', 'smoke_') if args.smoke else (CHECKPOINTS, '')
    records, problems = ({}, []) if args.smoke else check_runs()
    if args.smoke and args.split == 'test':
        raise SystemExit('--smoke never touches the test split.')
    if args.split == 'test':
        if not args.confirm_frozen:
            raise SystemExit('Test evaluation needs --confirm-frozen (see --help).')
        if problems:
            raise SystemExit('Refusing test evaluation:\n  ' + '\n  '.join(problems))
        freeze_for_test(records)
        fetch_test_parquet()
        frame = audit_and_filter_test(load_frame('test'))
    else:
        if problems:
            print('WARNING (validation still runs):\n  ' + '\n  '.join(problems), flush=True)
        frame = load_frame('validation')
        if args.smoke:
            frame = stratified_limit(frame, args.limit_per_class, 507)

    labels, ids, rows = frame.label.to_numpy(), frame.image_id.astype(str).to_numpy(), []
    for name in expected_runs():
        ckpt = ckpt_dir / f'{name}.pt'
        if not ckpt.exists():
            print(f'skip {name}: no checkpoint', flush=True)
            continue
        model, meta = build_model_for_checkpoint(ckpt, device)
        for cond in conditions():
            t0 = time.perf_counter()
            data = EuroSATDataset(frame, brightness=cond['brightness'], saturation=cond['saturation'])
            preds = predict(model, data, device, args.batch_size, args.num_workers)
            rows.append(pd.DataFrame({'image_id': ids, 'label': labels, 'regime': meta['regime'],
                                      'seed': meta['seed'], 'condition': cond['condition'],
                                      'kind': cond['kind'], 'factor': cond['factor'],
                                      'group': cond['group'], 'pred': preds}))
            print(f"{name} {cond['condition']}: acc {(preds == labels).mean():.4f} "
                  f"({time.perf_counter() - t0:.0f}s)", flush=True)
    if not rows:
        raise SystemExit('No checkpoints found; run train.py first.')
    FINAL.mkdir(parents=True, exist_ok=True)
    pd.concat(rows).to_csv(FINAL / f'{prefix}predictions_{args.split}.csv.gz', index=False)
    arrays = []
    for record in frame.image:
        with Image.open(io.BytesIO(record['bytes'])) as im:
            arrays.append(np.asarray(im.convert('RGB')))
    pd.DataFrame(clipping_by_class(arrays, labels)).to_csv(FINAL / f'{prefix}clipping_{args.split}.csv', index=False)
    write_json(FINAL / f'{prefix}evaluation_{args.split}.json',
               {'split': args.split, 'n_images': len(frame), 'protocol_hash': protocol_hash(),
                'environment': environment(device), 'warnings': problems if args.split != 'test' else []})
    print(f'saved {prefix}predictions_{args.split}.csv.gz', flush=True)


if __name__ == '__main__':
    main()
