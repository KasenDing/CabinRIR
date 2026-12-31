"""Compare S4/M1 first reflections with Cartesian blocked links in the occupied hatchback."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from cabinrir.solvers import _pffdtd_cpu as cpu

RADIUS_M = 0.040
PANELS = ["glass_side_rear", "seat_fabric"]
DIRECTIONS = np.array([v for e in np.eye(3, dtype=int) for v in (e, -e)])


def export(folder: Path) -> None:
    """Trace the same M1 to S4 path as check_crossover_dip in the geometry environment."""
    import trimesh

    from cabinrir.geometry import load_cabin_spec, resolve_transducers
    from cabinrir.geometry.interior import build_cabin
    from cabinrir.solvers._specular import trace
    from cabinrir.solvers.pffdtd_scene import export_scene

    spec = load_cabin_spec(Path(__file__).resolve().parents[1] / "configs/vehicles/hatchback.json")
    shell = build_cabin(spec, occupants=True, seed=19, c0=cpu.C0)
    devices = resolve_transducers(spec)
    assert isinstance(devices.speaker_layout, tuple)
    assert isinstance(devices.mic_array_layout, tuple)
    speaker = np.array(devices.speaker_layout[3].position_m)
    mic = np.array(devices.mic_array_layout[0].position_m)
    mesh = shell.mesh
    direct, hits = trace(mesh, shell.tags, mic, speaker)
    if not direct or sorted(hit.tag for hit in hits) != PANELS:
        raise ValueError("expected direct, rear side glass and seat reflections")

    patches = []
    for hit in hits:
        p = np.array(hit.point_m)
        nearest = trimesh.triangles.closest_point(mesh.triangles, np.tile(p, (len(mesh.faces), 1)))
        distances = np.linalg.norm(nearest - p, axis=1)
        i = distances.argmin()
        if distances[i] > 1e-9 or shell.tags[i] != hit.tag:
            raise ValueError("reflection does not touch the expected material")
        # A coplanar seam within one material can fall inside the disk.
        normal = mesh.face_normals[i]
        same = (
            (np.asarray(shell.tags) == hit.tag)
            & (np.linalg.norm(mesh.face_normals - normal, axis=1) < 1e-9)
            & (abs((mesh.triangles_center - p) @ normal) < 1e-9)
        )
        patches.append(
            dict(
                tag=hit.tag,
                point=hit.point_m,
                normal=normal.tolist(),
                incidence_cosine=hit.incidence_cosine,
                clearance=float(distances[~same].min()),
            )
        )

    folder.mkdir()
    path = folder / "scene.json"
    export_scene(
        path, shell, spec=spec, c0=cpu.C0, source_positions=[mic], receiver_positions=[speaker]
    )
    data = dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(), patches=patches)
    (folder / "patches.json").write_text(json.dumps(data, indent=2), encoding="utf-8")


@dataclass(frozen=True)
class Offsets:
    counts: np.ndarray
    area_m2: float
    mean_m: float
    rms_m: float
    min_m: float
    max_m: float


def inspect_patch(
    grid: Any, scene: Any, material: int, point: np.ndarray, normal: np.ndarray, clearance: float
) -> Offsets:
    """Check every outgoing link within one step of the disk, including open space."""
    h = grid.h
    if not clearance > RADIUS_M + 2 * h:
        raise ValueError("another surface could affect the patch or its one-link halo")
    if not np.array_equal(scene.VV, DIRECTIONS) or not abs(np.linalg.norm(normal) - 1) < 1e-12:
        raise ValueError("expected Cartesian directions and an inward unit normal")
    axes = (grid.xv, grid.yv, grid.zv)
    indices = [np.flatnonzero(abs(a - p) <= RADIUS_M + h) for a, p in zip(axes, point, strict=True)]
    ijk = np.stack(np.meshgrid(*indices, indexing="ij"), axis=-1).reshape(-1, 3)
    xyz = np.column_stack([axis[ijk[:, i]] for i, axis in enumerate(axes)]) - point
    keep = np.linalg.norm(xyz, axis=1) <= RADIUS_M + h
    xyz = xyz[keep]
    nodes = np.ravel_multi_index(ijk[keep].T, grid.Nxyz)
    # A missing boundary row means all links are open. Include both ends of every disk hit.
    _, local, rows = np.intersect1d(nodes, scene.bn_ixyz, return_indices=True)
    signed = xyz @ normal
    if np.any(abs(signed) <= 1e-6 * h):
        raise ValueError("ambiguous grid node on the panel")
    projections = DIRECTIONS @ normal
    blocked = signed[:, None] * (signed[:, None] + h * projections) < 0
    actual = np.zeros_like(blocked)
    actual[local] = ~scene.adj_bn[rows]
    if not np.array_equal(actual, blocked):
        raise ValueError("open or blocked link disagrees with the CAD plane")
    if not np.array_equal(scene.mat_bn[rows], np.where(signed[local] > 0, material, -1)):
        raise ValueError("unexpected material on air or reverse side")
    if not np.allclose(scene.saf_bn[rows], blocked[local] @ abs(projections), rtol=0, atol=1e-12):
        raise ValueError("incorrect projected area factor at a boundary node")

    # Count once from the air side. Clip by the true intersection with the disk.
    i, j = np.nonzero(blocked & (signed[:, None] > 0))
    hits = xyz[i] - (signed[i] / projections[j])[:, None] * DIRECTIONS[j]
    disk = np.linalg.norm(hits, axis=1) <= RADIUS_M
    i, j = i[disk], j[disk]
    if not i.size:
        raise ValueError("no blocked link crosses the disk")
    delta = signed[i] + 0.5 * h * projections[j]
    weights = abs(projections[j])
    return Offsets(
        np.bincount(j // 2, minlength=3),
        h**2 * weights.sum(),
        np.average(delta, weights=weights),
        np.sqrt(np.average(delta**2, weights=weights)),
        delta.min(),
        delta.max(),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--export", action="store_true", help="Create the CAD scene in a new folder"
    )
    args = parser.parse_args()
    if args.export:
        export(args.folder)
        return

    path = args.folder / "scene.json"
    data = json.loads((args.folder / "patches.json").read_text(encoding="utf-8"))
    if hashlib.sha256(path.read_bytes()).hexdigest() != data["sha256"]:
        raise ValueError("CAD scene changed after tracing")
    if sorted(p["tag"] for p in data["patches"]) != PANELS:
        raise ValueError("expected both traced reflection patches")
    room = cpu.read_scene(path)
    rows = []
    for ppw in (10, 12):
        with cpu.scratch_directory():
            grid, scene, _, _ = cpu.voxelize(room, ppw, False, None)
        for patch in data["patches"]:
            tag = patch["tag"]
            result = inspect_patch(
                grid,
                scene,
                room.mat_str.index(tag),
                np.array(patch["point"]),
                np.array(patch["normal"]),
                patch["clearance"],
            )
            counts = "/".join(map(str, result.counts))
            offsets = (result.mean_m, result.rms_m, result.min_m, result.max_m)
            rows.append(
                f"| {ppw} | {tag} | {patch['incidence_cosine']:.6f} | {counts} | "
                f"{result.area_m2 * 1e6:.1f} | "
                + " | ".join(f"{x * 1000:.3f}" for x in offsets)
                + " |"
            )
    print("| PPW | Panel | cos θ | X/Y/Z links | Area mm² | Mean mm | RMS mm | Min mm | Max mm |")
    print("| ---: | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |")
    print(*rows, sep="\n")


if __name__ == "__main__":
    main()
