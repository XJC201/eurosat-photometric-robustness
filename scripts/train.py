"""Train one regime x seed of the final paired experiment (SG3).

Run all six (same device for every run, so the pairs stay comparable):
    for seed in 507 508 509; do
      for regime in plain augmented; do
        python scripts/train.py --regime $regime --seed $seed
      done
    done

Pairing: for a given seed both regimes share the head initialization, the
per-epoch sample order (an explicit permutation from a seed-only generator),
the epoch budget and the checkpoint rule. Only the photometric augmentation
differs. Each run records the SHA256 of every epoch's order so the pairing
can be verified afterwards (analyze.py checks it).

Smoke test (a few minutes, writes under analysis/final/smoke, not the real runs):
    python scripts/train.py --regime augmented --seed 507 --epochs 1 --limit-per-class 20 --smoke
"""
import argparse
import hashlib
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from protocol_utils import (ROOT, PROTOCOL, FINAL, CHECKPOINTS, REGIMES, run_name, protocol_hash,
                            file_sha256)
from experiment_common import (select_device, environment, load_frame, stratified_limit,
                               EuroSATDataset, pretrained_model, predict, clean_metrics,
                               write_json, MODEL_DIR)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--regime', choices=REGIMES, required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--device', default='auto', help='auto | cpu | mps | cuda')
    p.add_argument('--epochs', type=int, default=PROTOCOL['max_epochs'])
    p.add_argument('--batch-size', type=int, default=PROTOCOL['batch_size'])
    p.add_argument('--eval-batch-size', type=int, default=128)
    p.add_argument('--num-workers', type=int, default=0, help='safe > 0 thanks to the C2 fix')
    p.add_argument('--threads', type=int, default=None, help='torch CPU threads (CPU runs)')
    p.add_argument('--limit-per-class', type=int, default=0, help='smoke tests only')
    p.add_argument('--smoke', action='store_true', help='write to analysis/final/smoke')
    args = p.parse_args()
    if args.seed not in PROTOCOL['seeds'] and not args.smoke:
        p.error(f"seed must be one of {PROTOCOL['seeds']} for the real experiment")
    if args.limit_per_class and not args.smoke:
        p.error('--limit-per-class requires --smoke so subset runs never overwrite real runs')
    return args


def main():
    args = parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    device = select_device(args.device)
    name = run_name(args.regime, args.seed)
    out_dir = FINAL / ('smoke' if args.smoke else 'runs')
    ckpt_dir = CHECKPOINTS / ('smoke' if args.smoke else '')
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    print(f'{name} on {device}', flush=True)

    train_frame = stratified_limit(load_frame('train'), args.limit_per_class, args.seed)
    val_frame = stratified_limit(load_frame('validation'), args.limit_per_class, args.seed)
    train_set = EuroSATDataset(train_frame, augment=args.regime == 'augmented', seed=args.seed)
    val_set = EuroSATDataset(val_frame)

    # Same seed -> same 10-class head init in both regimes (resnet_pilot.pretrained_model).
    model = pretrained_model(args.seed).to(device)
    for parameter in model.parameters():
        parameter.requires_grad_(True)  # full fine-tuning, per protocol
    optimizer = torch.optim.Adam(model.parameters(), lr=PROTOCOL['learning_rate'])
    criterion = nn.CrossEntropyLoss()
    order_generator = torch.Generator().manual_seed(args.seed)  # used for nothing else

    record = {'run': name, 'regime': args.regime, 'seed': args.seed, 'smoke': args.smoke,
              'protocol_hash': protocol_hash(), 'protocol': PROTOCOL,
              'pretrained_weights_sha256': file_sha256(MODEL_DIR / 'pytorch_model.bin'),
              'n_train': len(train_set), 'n_validation': len(val_set),
              'num_workers': args.num_workers, 'batch_size': args.batch_size,
              'environment': environment(device), 'epochs': [], 'order_sha256': []}
    best_f1, started = -1.0, time.perf_counter()
    for epoch in range(args.epochs):
        order = torch.randperm(len(train_set), generator=order_generator)
        record['order_sha256'].append(hashlib.sha256(order.numpy().tobytes()).hexdigest())
        train_set.epoch = epoch  # augmentation factors depend on (seed, epoch, index)
        loader = DataLoader(train_set, batch_size=args.batch_size, sampler=order.tolist(),
                            num_workers=args.num_workers)
        model.train()
        loss_sum, n, t0 = 0.0, 0, time.perf_counter()
        for step, (x, y) in enumerate(loader):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(y)
            n += len(y)
            if (step + 1) % 50 == 0:
                print(f'  epoch {epoch + 1} step {step + 1}/{len(loader)}', flush=True)
        train_seconds = time.perf_counter() - t0
        t0 = time.perf_counter()
        preds = predict(model, val_set, device, args.eval_batch_size, args.num_workers)
        metrics = clean_metrics(val_set.labels, preds)  # clean validation only, per protocol
        row = {'epoch': epoch + 1, 'train_loss': loss_sum / n, 'train_seconds': train_seconds,
               'validation_seconds': time.perf_counter() - t0, **metrics}
        record['epochs'].append(row)
        print(f"  epoch {epoch + 1}: loss {row['train_loss']:.4f} "
              f"val acc {metrics['accuracy']:.4f} macro-F1 {metrics['macro_f1']:.4f}", flush=True)
        if metrics['macro_f1'] > best_f1:  # strict: ties keep the earlier epoch
            best_f1 = metrics['macro_f1']
            record['selected_epoch'] = epoch + 1
            record['selected_validation'] = metrics
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            meta = {'run': name, 'regime': args.regime, 'seed': args.seed, 'epoch': epoch + 1,
                    'protocol_hash': record['protocol_hash'], 'device': str(device)}
            torch.save({'state_dict': state, 'meta': meta}, ckpt_dir / f'{name}.pt')
        write_json(out_dir / f'{name}.json', record)  # progress survives interruptions
    record['total_seconds'] = time.perf_counter() - started
    record['checkpoint'] = str((ckpt_dir / f'{name}.pt').relative_to(ROOT))
    record['checkpoint_sha256'] = file_sha256(ckpt_dir / f'{name}.pt')
    write_json(out_dir / f'{name}.json', record)
    print(f"done: selected epoch {record['selected_epoch']}, "
          f"{record['total_seconds'] / 60:.1f} min", flush=True)


if __name__ == '__main__':
    main()
