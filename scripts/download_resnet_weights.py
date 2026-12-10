"""Download the exact public model revision used by the CNN pilot."""
from pathlib import Path
import hashlib
import json
import urllib.request

from project_config import MODEL_REVISION

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'data/models/resnet18.tv_in1k'
REPO = 'timm/resnet18.tv_in1k'
EXPECTED_SHA256 = '19b09237bf0e4694f5807b91b082bd026d9c932ae21174b39583b6aaf2c80901'


def fetch(url, target):
    if target.exists():
        return
    with urllib.request.urlopen(url, timeout=120) as response:
        payload = response.read()
    temporary = target.with_suffix(target.suffix + '.part')
    temporary.write_bytes(payload)
    temporary.replace(target)


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    fetch(f'https://huggingface.co/api/models/{REPO}/revision/{MODEL_REVISION}',
          DEST / 'metadata.json')
    metadata = json.loads((DEST / 'metadata.json').read_text())
    if metadata['sha'] != MODEL_REVISION:
        raise ValueError('Cached metadata differs from the pinned model revision')
    for filename in ['README.md', 'config.json', 'pytorch_model.bin']:
        fetch(f'https://huggingface.co/{REPO}/resolve/{MODEL_REVISION}/{filename}',
              DEST / filename)
    digest = hashlib.sha256((DEST / 'pytorch_model.bin').read_bytes()).hexdigest()
    if digest != EXPECTED_SHA256:
        raise ValueError(f'Unexpected model SHA256: {digest}')
    print(f'Verified {REPO}@{MODEL_REVISION}; SHA256 {digest}')


if __name__ == '__main__':
    main()
