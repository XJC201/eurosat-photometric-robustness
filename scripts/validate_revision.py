"""Recompute saved pilot accuracy/F1 and verify IDs and cached weight integrity.

Uses the standard library so validation does not require loading the ML runtime.
This validates saved outputs; it does not rerun training.
"""
from collections import Counter
from pathlib import Path
import hashlib
import json

root = Path(__file__).resolve().parents[1]
r = json.loads((root/'analysis/cnn_pilot/results.json').read_text())
p = json.loads((root/'analysis/cnn_pilot/predictions.json').read_text())
ids = json.loads((root/'analysis/cnn_pilot/subset_ids.json').read_text())
assert len(ids['train']) == 2000 and len(ids['validation']) == 1000
assert len(set(ids['train'])) == 2000 and len(set(ids['validation'])) == 1000
assert not set(ids['train']) & set(ids['validation'])
assert ids['validation'] == p['image_ids']
assert Counter(p['y_true']) == {i: 100 for i in range(10)}
for row in r['pilot_conditions']:
    key = f"{row['condition']}_{row['factor']}"
    pred, truth = p['predictions'][key], p['y_true']
    assert len(pred) == len(truth) == 1000
    accuracy = sum(a == b for a, b in zip(pred, truth))/len(truth)
    f1s = []
    for label in range(10):
        tp = sum(a == label and b == label for a, b in zip(pred, truth))
        fp = sum(a == label and b != label for a, b in zip(pred, truth))
        fn = sum(a != label and b == label for a, b in zip(pred, truth))
        f1s.append(2*tp/(2*tp+fp+fn))
    assert abs(accuracy-row['accuracy']) < 1e-12
    assert abs(sum(f1s)/10-row['macro_f1']) < 1e-12
weights = root/'data/models/resnet18.tv_in1k/pytorch_model.bin'
assert hashlib.sha256(weights.read_bytes()).hexdigest() == r['weights_sha256']
assert r['test_images_loaded'] is False
report = {'saved_conditions_recomputed': len(r['pilot_conditions']),
          'accuracy_and_macro_f1_match': True, 'subset_ids_unique_and_disjoint': True,
          'validation_labels_balanced': True, 'weights_sha256_matches': True,
          'test_images_loaded': False}
(root/'analysis/revision_validation.json').write_text(json.dumps(report, indent=2))
print(json.dumps(report))
