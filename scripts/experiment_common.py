"""PyTorch pieces shared by train.py and evaluate.py.

Uses the same ResNet-18 architecture and pretrained-weight loading as the
proposal-stage pilot, so the final experiment uses the model the pilot validated.
"""
import io
import json
import platform

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score

from protocol_utils import ROOT, photometric, augmentation_factors
from resnet_pilot import ResNet18, pretrained_model, MEAN, STD, MODEL_DIR

DATA = ROOT / 'data' / 'eurosat'


def select_device(name='auto'):
    """C1: choose CUDA, then MPS, then CPU, unless a device is named."""
    if name != 'auto':
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def environment(device):
    return {'device': str(device), 'torch': torch.__version__, 'python': platform.python_version(),
            'platform': platform.platform(), 'machine': platform.machine(),
            'mps_available': torch.backends.mps.is_available(),
            'cuda_available': torch.cuda.is_available()}


def load_frame(split):
    """Read one pinned parquet split. Test is read only through evaluate.py's guard."""
    path = DATA / f'{split}-00000-of-00001.parquet'
    if not path.exists():
        hint = ('run scripts/prepare_preliminary.py first' if split != 'test'
                else 'download it only after the protocol is frozen (see evaluate.py --help)')
        raise FileNotFoundError(f'{path} missing: {hint}')
    return pd.read_parquet(path)


def stratified_limit(frame, per_class, seed):
    """Smoke-test helper: keep at most per_class images per label."""
    if not per_class:
        return frame.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    keep = []
    for label in sorted(frame.label.unique()):
        idx = np.flatnonzero(frame.label.to_numpy() == label)
        keep.extend(rng.choice(idx, size=min(per_class, len(idx)), replace=False).tolist())
    return frame.iloc[sorted(keep)].reset_index(drop=True)


class EuroSATDataset(Dataset):
    """Preloaded PIL images; photometric change at 64x64, then resize and normalize.

    augment=True draws factors from (seed, epoch, index) - C2 fix: safe with
    num_workers > 0. Set dataset.epoch at the start of each epoch.
    """
    def __init__(self, frame, brightness=1.0, saturation=1.0, augment=False, seed=0):
        self.labels = frame.label.to_numpy(dtype=np.int64)
        self.ids = frame.image_id.astype(str).to_numpy()
        self.brightness, self.saturation = float(brightness), float(saturation)
        self.augment, self.seed, self.epoch = augment, int(seed), 0
        self.images = []
        for record in frame.image:
            with Image.open(io.BytesIO(record['bytes'])) as im:
                self.images.append(im.convert('RGB').copy())

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        b, s = self.brightness, self.saturation
        if self.augment:
            b, s = augmentation_factors(self.seed, self.epoch, index)
        im = photometric(self.images[index], b, s).resize((224, 224), Image.Resampling.BILINEAR)
        x = torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.).permute(2, 0, 1).contiguous()
        return (x - MEAN) / STD, int(self.labels[index])


def build_model_for_checkpoint(path, device):
    """Ten-class ResNet-18 with a saved final-experiment state dict."""
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    model = ResNet18()
    model.fc = nn.Linear(512, 10)
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    return model.to(device).eval(), checkpoint.get('meta', {})


@torch.inference_mode()
def predict(model, dataset, device, batch_size=128, num_workers=0):
    model.eval()
    preds = []
    for x, _ in DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers):
        preds.append(model(x.to(device)).argmax(1).cpu().numpy())
    return np.concatenate(preds)


def clean_metrics(labels, preds):
    return {'accuracy': float(accuracy_score(labels, preds)),
            'macro_f1': float(f1_score(labels, preds, average='macro', labels=list(range(10))))}


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.part')
    tmp.write_text(json.dumps(payload, indent=2))
    tmp.replace(path)


__all__ = ['select_device', 'environment', 'load_frame', 'stratified_limit', 'EuroSATDataset',
           'build_model_for_checkpoint', 'predict', 'clean_metrics', 'write_json',
           'pretrained_model', 'MODEL_DIR']
