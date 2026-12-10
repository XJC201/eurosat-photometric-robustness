"""Checks for the torch-free protocol logic. Run: python scripts/test_protocol_utils.py"""
import numpy as np
from PIL import Image, ImageEnhance

from protocol_utils import (PROTOCOL, conditions, augmentation_factors, protocol_hash,
                            clipping_by_class, photometric, run_name)


def test_conditions():
    rows = conditions()
    names = [r['condition'] for r in rows]
    assert names == ['clean', 'brightness_0.5', 'brightness_0.75', 'brightness_1.25', 'brightness_1.5',
                     'saturation_0', 'saturation_0.5', 'saturation_1.5', 'saturation_2'], names
    groups = {r['condition']: r['group'] for r in rows}
    assert {k for k, v in groups.items() if v == 'in_range'} == {
        'brightness_0.75', 'brightness_1.25', 'saturation_0.5', 'saturation_1.5'}
    assert {k for k, v in groups.items() if v == 'out_of_range'} == {
        'brightness_0.5', 'brightness_1.5', 'saturation_0', 'saturation_2'}
    for r in rows:  # a brightness condition never changes saturation and vice versa
        assert (r['brightness'] == 1.0) or (r['saturation'] == 1.0)


def test_augmentation_factors():
    a = augmentation_factors(507, 3, 42)
    assert a == augmentation_factors(507, 3, 42), 'must be deterministic'
    assert a != augmentation_factors(507, 4, 42), 'must change across epochs'
    assert a != augmentation_factors(508, 3, 42), 'must change across seeds'
    draws = np.array([augmentation_factors(507, 0, i) for i in range(20000)])
    (lb, hb), (ls, hs) = PROTOCOL['training_brightness'], PROTOCOL['training_saturation']
    assert draws[:, 0].min() >= lb and draws[:, 0].max() <= hb
    assert draws[:, 1].min() >= ls and draws[:, 1].max() <= hs
    assert abs(draws[:, 0].mean() - 1.0) < 0.01 and abs(draws[:, 1].mean() - 1.0) < 0.01
    assert abs(np.corrcoef(draws.T)[0, 1]) < 0.03, 'brightness and saturation must be independent'


def test_photometric_order_and_identity():
    rng = np.random.default_rng(0)
    im = Image.fromarray(rng.integers(0, 256, (64, 64, 3), dtype=np.uint8))
    assert np.array_equal(np.asarray(photometric(im)), np.asarray(im)), 'factor 1 must be identity'
    expected = ImageEnhance.Color(ImageEnhance.Brightness(im).enhance(1.2)).enhance(0.7)
    assert np.array_equal(np.asarray(photometric(im, 1.2, 0.7)), np.asarray(expected))
    gray = np.asarray(photometric(im, 1.0, 0.0)).astype(int)
    assert (np.abs(gray[..., 0] - gray[..., 1]) <= 1).all(), 'saturation 0 must be grayscale'


def test_clipping():
    a = np.full((4, 4, 3), 200, np.uint8)
    b = np.full((4, 4, 3), 255, np.uint8)  # already saturated: raw over-range but not newly
    rows = {(r['brightness'], r['label']): r for r in clipping_by_class([a, b], [0, 1], (1.5,))}
    assert rows[(1.5, 0)]['raw_over_range_fraction'] == 1.0
    assert rows[(1.5, 0)]['newly_over_range_fraction'] == 1.0
    assert rows[(1.5, 1)]['raw_over_range_fraction'] == 1.0
    assert rows[(1.5, 1)]['newly_over_range_fraction'] == 0.0
    assert rows[(1.5, 'all')]['newly_over_range_fraction'] == 0.5


def test_misc():
    assert len(protocol_hash()) == 64 and protocol_hash() == protocol_hash()
    assert run_name('plain', 507) == 'plain_seed507'


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print('ok', name)
