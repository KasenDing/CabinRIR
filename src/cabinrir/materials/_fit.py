"""Passive admittance fitting for calibration and discrete wave boundaries."""

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import least_squares, nnls

RealArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]


def reflection(y: ComplexArray) -> ComplexArray:
    return (1 - y) / (1 + y)


def _stack(values: ComplexArray) -> RealArray:
    return np.concatenate((values.real, values.imag))


def _initial(
    s: ComplexArray, target: ComplexArray, centers_rad_s: RealArray, limit: int
) -> RealArray:
    """Greedily choose damped resonances and refit nonnegative admittance weights."""
    omega, quality = np.meshgrid(centers_rad_s, [0.1, 0.25, 0.5, 1, 2, 4, 8])
    d = (quality / omega).ravel()
    k = (quality * omega).ravel()
    basis = 1 / (s[:, None] * d + 1 + k / s[:, None])
    # Weight the admittance residual by the magnitude of dR/dY, up to a constant.
    sensitivity = 1 / np.abs(1 + target) ** 2
    matrix = _stack(basis * sensitivity[:, None])
    rhs = _stack(target * sensitivity)
    scale = np.linalg.norm(matrix, axis=0)
    matrix /= scale
    residual = rhs
    selected = []
    for _ in range(limit):
        index = int(np.argmax(matrix.T @ residual))
        if index in selected:
            break
        selected.append(index)
        weights, norm = nnls(matrix[:, selected], rhs)
        if norm < 1e-6:
            break
        residual = rhs - matrix[:, selected] @ weights
    gains = weights / scale[selected]
    active = gains > 1e-14
    if not np.any(active):
        raise ValueError("no active passive branches for this target")
    return np.array([gains[active], d[selected][active], k[selected][active]])


def fit_branches(
    s: ComplexArray, y: ComplexArray, centers_rad_s: RealArray, limit: int, *, angular: bool = False
) -> RealArray:
    """Fit normalized passive branches on a continuous or warped frequency axis."""
    if type(angular) is not bool:
        raise ValueError("angular must be a boolean")
    initial = _initial(s, y, centers_rad_s, limit)
    if angular:
        # At each frequency, 2u/|u+Y|² peaks at u = min(|Y|, 1). Fix that
        # cosine for the retry. The caller checks the actual angular maximum.
        u = np.minimum(np.abs(y), 1.0)
        target = (u - y) / (u + y)
    else:
        target = reflection(y)
    s = s[:, None]

    def objective(x: RealArray, jacobian: bool = False) -> RealArray:
        gain, d, k = np.exp(x.reshape(3, -1))
        branch = 1 / (s * d + 1 + k / s)
        total = branch @ gain
        if angular:
            # Cubing the complex residual makes least squares penalize |ΔR|⁶.
            # Use hundredths so a 0.01 error stays order one after cubing,
            # well above the optimizer's absolute stopping scale.
            scale = 100.0
            delta = scale * ((u - total) / (u + total) - target)
            if not jacobian:
                return _stack(delta**3)
            slope = -(6 * scale) * u * delta**2 / (u + total) ** 2
        else:
            if not jacobian:
                return _stack(reflection(total) - target)
            slope = -2 / (1 + total) ** 2
        # Differentiate each branch with respect to the three log parameters.
        dy = np.hstack([branch * gain, -(branch**2) * gain * s * d, -(branch**2) * gain * k / s])
        return _stack(dy * slope[:, None])

    # Callers verify the reflection error independently of optimizer termination.
    result = least_squares(
        objective,
        np.clip(np.log(initial).ravel(), -30, 30),
        jac=lambda x: objective(x, True),
        bounds=(-30, 30),
        max_nfev=120,
    )
    gain, d, k = np.exp(result.x.reshape(3, -1))
    return np.column_stack((d, np.ones_like(gain), k)) / gain[:, None]
