"""Offline checks of multichannel pressure comparisons and seat-level fitting."""

import pytest

pytest.importorskip("numpy")
import numpy as np

from cabinrir.calibration.spatial import fit_candidate, polarity_losses, spatial_loss


def test_polarity_grid_matches_direct_complex_scoring() -> None:
    rng = np.random.default_rng(19)
    shape = (3, 5, 11)
    a, b = (rng.normal(size=shape) + 1j * rng.normal(size=shape) for _ in range(2))
    a[0, 2] = b[1, 3] = 0
    a[1] *= 1e297
    b[2] *= 1e-310
    grid = 1 - 2 * ((np.arange(32)[:, None] >> np.arange(5)) & 1)
    expected = np.stack([spatial_loss(a, b * row[:, None]) for row in grid])
    saved = b.copy()
    actual = polarity_losses(a, b, signs=grid)
    assert actual.shape == (32, 3)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-14)
    np.testing.assert_array_equal(actual, actual[::-1])  # A global reversal cancels.
    np.testing.assert_array_equal(b, saved)


def test_polarity_grid_keeps_one_sign_per_channel_across_frequencies() -> None:
    a = np.ones((1, 2, 2))
    b = np.array([[[1, 1], [1, -1]]])
    losses = polarity_losses(a, b, signs=[[1, 1], [1, -1]])
    np.testing.assert_allclose(losses, [[0.5], [0.5]])
    for bad in (b[:0], -a[:, :1], np.zeros_like(b), np.repeat(b, 2, axis=0)):
        with pytest.raises(ValueError):
            polarity_losses(a, bad, signs=[[1, -1]])


@pytest.mark.parametrize(
    "signs",
    [
        [],
        [1, -1],
        [[1]],
        [[1, -1, 1]],
        [[[1, 1]]],
        [[1, 0]],
        [[1, 0.5]],
        [[1, True]],
        [[1, -1j]],
        [[1, np.nan]],
        np.ma.masked_all((2, 2)),
    ],
)
def test_invalid_polarity_assignments(signs: object) -> None:
    values = np.ones((1, 2, 1))
    with pytest.raises(ValueError):
        polarity_losses(values, values, signs=signs)


def test_complex_angles_and_equal_frequency_weights() -> None:
    predicted = np.array([[[1, 1, 1], [1j, 1j, 1j]], [[1, 1, 1], [0, 0, 0]]])
    measured = np.array([[[1, 1, 1], [1j, 0, 1j]], [[1, 1, 0], [0, 2, 1]]])
    # Losses by bin are (0, 1/2, 0) and (0, 4/5, 1). Individual mics may be silent.
    expected = [1 / 6, 3 / 5]
    np.testing.assert_allclose(spatial_loss(predicted, measured), expected)
    # Arbitrary common gains and phases per seat and bin, even beyond safe squaring.
    a = np.array([[1e-310j, -1e220, 3], [4j, 1e-220, 2 - 3j]])[:, None, :]
    b = np.array([[-2e-220, 1e220j, -4j], [0.5, 1e220, 1 + 1j]])[:, None, :]
    np.testing.assert_allclose(spatial_loss(predicted * a, measured * b), expected)


def test_real_vectors_and_single_bin() -> None:
    x = np.ones((1, 3, 1))
    np.testing.assert_allclose(spatial_loss(x, -x), [0], atol=1e-14)
    np.testing.assert_allclose(spatial_loss(x, np.array([[[1], [-1], [0]]])), [1])


@pytest.mark.parametrize("shape", [(2, 2), (2, 1, 3), (0, 2, 3), (1, 2, 0)])
def test_invalid_spatial_shape(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError):
        spatial_loss(np.ones(shape), np.ones(shape))


def test_bad_vector_on_either_side_is_not_dropped_or_broadcast() -> None:
    x = np.ones((2, 2, 3))
    silent = x.copy()
    silent[1, :, 2] = 0
    for bad in (silent, x[:1], x * np.nan, x * np.inf, x.astype(bool), np.ma.masked_equal(x, 1)):
        with pytest.raises(ValueError):
            spatial_loss(x, bad)
        with pytest.raises(ValueError):
            spatial_loss(bad, x)


def test_selection_uses_training_mean_and_breaks_ties_in_candidate_order() -> None:
    losses = np.array([[0, 0, 0.875], [0.375, 1, 0.375], [0.5, 0, 0.25]])
    # Training means are 7/16, 6/16, 6/16. Neither single training seat prefers index 1.
    assert fit_candidate(losses, training_seats=(0, 2)) == 1
    losses[:, 1] = [1, 0, 1]
    assert fit_candidate(losses, training_seats=np.array([2, 0])) == 1
    losses[2, 2] -= 1e-10
    assert fit_candidate(losses, training_seats=[0, 2]) == 2


def test_invalid_loss_tables_including_bad_held_out_values() -> None:
    losses = np.ones((2, 3))
    for bad in (
        losses[0],
        losses[:0],
        losses.astype(complex),
        losses.astype(bool),
        np.ma.masked_equal(losses, 1),
    ):
        with pytest.raises(ValueError):
            fit_candidate(bad, training_seats=[0])
    for invalid in (-0.01, 1.01, np.nan, np.inf):
        losses[1, 2] = invalid
        with pytest.raises(ValueError):
            fit_candidate(losses, training_seats=[0])


@pytest.mark.parametrize(
    "seats",
    [
        [],
        [0, 0],
        [2, 1, 0],
        [-1],
        [3],
        [0.0],
        [True],
        [0, True],
        0,
        [[1]],
        np.ma.masked_all(1, int),
    ],
)
def test_training_seats_must_be_a_proper_subset(seats: object) -> None:
    with pytest.raises(ValueError):
        fit_candidate(np.ones((2, 3)), training_seats=seats)
