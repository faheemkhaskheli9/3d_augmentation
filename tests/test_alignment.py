"""Checks that padding, resizing and rotation move a volume and its landmarks
together: a bright blob is placed at a landmark, and its center of mass must
still be at the transformed landmark afterwards."""
from __future__ import annotations

import numpy as np
import pytest

import augmentation

LANDMARK = [18, 24, 20]


def _blob_volume(shape, center=LANDMARK):
    grid = np.indices(shape)
    dist = sum((g - c) ** 2 for g, c in zip(grid, center))
    return 200 * np.exp(-dist / 8.0)


def _center_of_mass(volume):
    weights = np.where(volume > 20, volume.astype(float), 0)
    weights[volume > 230] = 0  # uint8 wrap-around of tiny negative values
    return np.array([(g * weights).sum() / weights.sum() for g in np.indices(volume.shape)])


def _pin_padding(monkeypatch, *amounts):
    values = iter(amounts)
    monkeypatch.setattr(np.random, "randint", lambda low, high: next(values))


@pytest.mark.parametrize("padding", [(2, 2, 1), (1, 3, 2), (5, 0, 4), (0, 0, 0)])
def test_pad_3d_pads_each_axis_on_both_sides(padding):
    image = np.random.default_rng(0).random((4, 5, 6))
    padded = augmentation.pad_3d(image, *padding)
    assert np.array_equal(padded, np.pad(image, [(p, p) for p in padding]))


def test_padd_3d_landmarks_matches_pad_3d():
    image = np.zeros((4, 5, 6))
    image[1, 2, 3] = 1
    padded = augmentation.pad_3d(image, 1, 2, 3)
    landmarks = augmentation.padd_3d_landmarks([[1, 2, 3]], 1, 2, 3)
    assert landmarks.tolist() == [[2, 4, 6]]
    assert padded[tuple(landmarks[0])] == 1


def test_random_padding_keeps_landmarks_aligned(monkeypatch):
    _pin_padding(monkeypatch, 7, 2, 12)
    image, landmarks = augmentation.random_padding(_blob_volume((40, 50, 45)), [LANDMARK])
    assert image.shape == (128, 128, 128)
    np.testing.assert_allclose(landmarks[0], _center_of_mass(image), atol=0.1)


def test_random_padding_uses_the_range_of_each_axis(monkeypatch):
    ranges = []

    def fake_randint(low, high):
        ranges.append((low, high))
        return low

    monkeypatch.setattr(np.random, "randint", fake_randint)
    _, landmarks = augmentation.random_padding(
        np.zeros((126, 124, 122)), [[0, 0, 0]],
        min_x_padding=1, max_x_padding=4,
        min_y_padding=2, max_y_padding=5,
        min_z_padding=3, max_z_padding=6,
    )
    assert ranges == [(1, 4), (2, 5), (3, 6)]
    np.testing.assert_allclose(landmarks, [[1, 2, 3]])


def test_random_padding_without_landmarks():
    image, landmarks = augmentation.random_padding(np.ones((10, 12, 14)))
    assert image.shape == (128, 128, 128)
    assert landmarks is None


@pytest.mark.parametrize("output_size", [[-1, -1, -1], [60, 40, 50], np.array([60, 40, 50])])
def test_random_padding_with_landmark_keeps_landmarks_aligned(monkeypatch, output_size):
    _pin_padding(monkeypatch, 7, 2, 12)
    volume = _blob_volume((40, 50, 45))
    image, landmarks = augmentation.random_padding_with_landmark(volume, [LANDMARK], output_size)
    expected = volume.shape if output_size[0] == -1 else tuple(output_size)
    assert image.shape == expected
    np.testing.assert_allclose(landmarks[0], _center_of_mass(image), atol=0.1)


def test_random_padding_with_landmark_never_raises():
    np.random.seed(0)
    volume = np.ones((6, 7, 8))
    for _ in range(50):
        image, landmarks = augmentation.random_padding_with_landmark(volume, [[1, 1, 1], [2, 2, 2]])
        assert image.shape == volume.shape
        assert landmarks.shape == (2, 3)


@pytest.mark.parametrize("shape", [(41, 41, 41), (40, 40, 40), (36, 50, 45)])
@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("angle", [20, -35])
def test_rotation_keeps_landmarks_aligned(shape, axis, angle):
    image, landmarks = augmentation.rotate_3d_with_landmarks(
        _blob_volume(shape), [LANDMARK], [angle], [axis]
    )
    assert image.shape == shape
    np.testing.assert_allclose(landmarks[0], _center_of_mass(image), atol=0.1)


@pytest.mark.parametrize("dtype", [int, float])
def test_rotate_landmarks_leaves_its_input_unchanged(dtype):
    landmarks = np.array([LANDMARK], dtype=dtype)
    augmentation.rotate_landmarks(landmarks, 30, 1, [40, 50, 45])
    assert landmarks.tolist() == [LANDMARK]
