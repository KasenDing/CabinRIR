"""Compare microphone transfer vectors and fit a finite grid on training seats."""

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _array(data: ArrayLike, kinds: str, name: str) -> np.ndarray:
    values = np.asarray(data)
    # Reject booleans even when mixed lists promote them to numbers.
    if not isinstance(data, np.ndarray) and any(
        isinstance(x, (bool, np.bool_)) for x in np.asarray(data, dtype=object).flat
    ):
        raise ValueError(f"{name} cannot contain booleans")
    if (
        np.ma.isMaskedArray(data)
        or values.dtype.kind not in kinds
        or not values.size
        or not np.isfinite(values).all()
    ):
        raise ValueError(f"invalid or empty {name}")
    return values


def _unit_vectors(data: ArrayLike) -> NDArray[np.complex128]:
    values = _array(data, "iufc", "transfer vectors")
    if values.ndim != 3 or values.shape[1] < 2:
        raise ValueError("expected [seat, microphone, frequency] with at least two microphones")
    # Scale real and imaginary parts before squaring. Separate real divisions
    # also avoid overflow in the complex reciprocal of a subnormal scale.
    z = values.astype(np.complex128, copy=False)
    scale = np.maximum(np.abs(z.real), np.abs(z.imag)).max(axis=1, keepdims=True)
    if np.any(scale == 0) or not np.isfinite(scale).all():
        raise ValueError("each microphone vector must have finite, nonzero scale")
    scaled = z.real / scale + 1j * (z.imag / scale)
    return scaled / np.linalg.norm(scaled, axis=1, keepdims=True)


def _products(predicted: ArrayLike, measured: ArrayLike) -> NDArray[np.complex128]:
    a = _unit_vectors(predicted)
    b = _unit_vectors(measured)
    if a.shape != b.shape:
        raise ValueError("predicted and measured transfer shapes must match")
    return a.conj() * b


def spatial_loss(predicted: ArrayLike, measured: ArrayLike) -> NDArray[np.float64]:
    """Return one mean loss per seat for matching [seat, microphone, frequency] arrays.

    Each frequency contributes one minus the squared absolute inner product
    of the unit vectors. A common nonzero complex gain per seat and bin cancels.
    Individual channels may be silent, but a whole silent vector is undefined.
    """
    alignment = np.sum(_products(predicted, measured), axis=1)
    return np.clip(1 - np.abs(alignment) ** 2, 0, 1).mean(axis=1)


def polarity_losses(
    predicted: ArrayLike, measured: ArrayLike, *, signs: ArrayLike
) -> NDArray[np.float64]:
    """Score fixed microphone polarities. Return spatial loss by [assignment, seat].

    Each row of signs contains one +1 or -1 per microphone, shared across
    seats and frequencies. Neither input is modified.
    """
    products = _products(predicted, measured)
    choices = _array(signs, "iuf", "polarity signs")
    if choices.ndim != 2 or choices.shape[1] != products.shape[1]:
        raise ValueError("expected polarity signs with shape [assignment, microphone]")
    if not np.all((choices == 1) | (choices == -1)):
        raise ValueError("polarity signs must be +1 or -1")
    # Signs preserve both norms. Average the quadratic form over frequency
    # before evaluating assignments to avoid a copy of the spectra per row.
    gram = (products @ products.conj().swapaxes(1, 2)).real / products.shape[2]
    vectors = choices.astype(np.float64, copy=False)
    alignment = np.einsum("pm,smn,pn->ps", vectors, gram, vectors)
    return np.clip(1 - alignment, 0, 1)


def fit_candidate(losses: ArrayLike, *, training_seats: ArrayLike) -> int:
    """Minimize mean training loss in a [candidate, seat] table, first on exact ties.

    Supply distinct zero-based seat indices and leave at least one seat out.
    All losses must be defined, including those reserved for evaluation.
    """
    table = _array(losses, "iuf", "losses")
    if table.ndim != 2 or np.any((table < 0) | (table > 1)):
        raise ValueError("expected [candidate, seat] losses in [0, 1]")
    seats = _array(training_seats, "iu", "training seats")
    count = table.shape[1]
    if (
        seats.ndim != 1
        or seats.size >= count
        or np.any((seats < 0) | (seats >= count))
        or np.unique(seats).size != seats.size
    ):
        raise ValueError("select a proper subset of distinct zero-based seats")
    return int(np.argmin(table[:, seats].mean(axis=1, dtype=np.float64)))
