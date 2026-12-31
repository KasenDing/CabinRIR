"""Shared verification of a generated cabin and point pairs before tracing."""

import numpy as np
import trimesh
from numpy.typing import ArrayLike, NDArray

from ..geometry import CabinSpec
from ..geometry.clearance import _closest, _recheck_shell
from ..geometry.shell import CabinShell
from ._arrays import xyz_rows


class OutsideAirError(ValueError):
    """An endpoint in the solver's current excitation order lies outside cabin air."""

    def __init__(self, role: str, index: int) -> None:
        self.role = role
        self.index = index
        super().__init__(f"{role} {index} must lie strictly inside the cabin air volume")


def _inside(mesh: trimesh.Trimesh, point: NDArray[np.float64]) -> bool:
    """Solvers require strictly positive air clearance."""
    return _closest(mesh, point)[0] > 0


def verify_points(
    shell: CabinShell,
    spec: CabinSpec,
    source_positions: ArrayLike,
    receiver_positions: ArrayLike,
    c0: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Recheck the tagged air volume and return distinct sets of in-air points."""
    _recheck_shell(shell, spec, c0)
    sources = xyz_rows(source_positions, "source_positions")
    receivers = xyz_rows(receiver_positions, "receiver_positions")
    for name, points in (("source", sources), ("receiver", receivers)):
        for index, point in enumerate(points):
            if not _inside(shell.mesh, point):
                raise OutsideAirError(name, index)
    if set(map(tuple, sources)).intersection(map(tuple, receivers)):
        raise ValueError("source and receiver positions must not coincide")

    return sources, receivers
