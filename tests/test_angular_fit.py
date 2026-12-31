"""Check the passive branch objective independently of the wave export gate."""

from collections.abc import Callable
from types import SimpleNamespace

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")
import numpy as np

from cabinrir.materials import _fit

OMEGA = 2 * np.pi * np.geomspace(200, 2000, 33)
S = 1j * OMEGA
Y = 1 / (0.35 + 0.001 * S + 1000 / S) + 1 / (0.55 + 0.00016 * S + 8000 / S)


def test_angular_jacobian(monkeypatch: pytest.MonkeyPatch) -> None:
    def check(
        fun: Callable[[np.ndarray], np.ndarray],
        x: np.ndarray,
        *,
        jac: Callable[[np.ndarray], np.ndarray],
        **kwargs: object,
    ) -> SimpleNamespace:
        # Evaluate away from a solution so both components of the derivative matter.
        step = 1e-6
        columns = [(fun(x + d) - fun(x - d)) / (2 * step) for d in step * np.eye(x.size)]
        np.testing.assert_allclose(jac(x), np.column_stack(columns), rtol=1e-6, atol=1e-4)
        return SimpleNamespace(x=x)

    monkeypatch.setattr(_fit, "least_squares", check)
    _fit.fit_branches(S, Y, OMEGA, 2, angular=True)


def test_angular_retry_recovers_two_passive_branches() -> None:
    default = _fit.fit_branches(S, Y, OMEGA, 2)
    np.testing.assert_array_equal(default, _fit.fit_branches(S, Y, OMEGA, 2, angular=False))
    rows = _fit.fit_branches(S, Y, OMEGA, 2, angular=True)
    assert np.all(rows > 0)
    d, e, k = rows.T
    z = 1 / np.sum(1 / (S[:, None] * d + e + k / S[:, None]), axis=1)
    for u in (1.0, 0.5, 0.1):
        np.testing.assert_allclose((u * z - 1) / (u * z + 1), (u - Y) / (u + Y), rtol=0, atol=1e-3)
    with pytest.raises(ValueError, match="angular"):
        _fit.fit_branches(S, Y, OMEGA, 2, angular=1)
