"""Locate cabin-facing surfaces and compute closed air volumes for CCSA Camry v5a."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from hashlib import sha384
from io import BufferedReader
from math import ceil, isfinite, sqrt
from pathlib import Path
from zipfile import ZipFile

from _camry import (
    FLOOR,
    ROOF,
    SHA384,
    SHELF,
    VEHICLE,
    WINDSHIELD,
    Point,
    _camry_dimensions,
)

SET_FILE = "2012-toyota-camry-detailed-v5a/set-camry-detailed-v5a.key"

# Explicit structural & interior part IDs for CCSA 2012 Camry detailed v5a.
REAR_GLASS = (2000291, 2000977, 2000978)
FRONT_DOOR_GLASS = (2000369, 2000554)
REAR_DOOR_GLASS = (2000365, 2000547, 2000364, 2000546)
ROOF_MEMBERS = (
    2000019,
    2000277,
    2000624,
    2000286,
    2000287,
    2000626,
    2000627,
    2000288,
)
FLOOR_CLOSURE_PARTS = frozenset({FLOOR, 2000143, 2000134, 2000123, 2000135, 2000136, 2000082})
SHELF_CLOSURE_PARTS = frozenset(
    {SHELF, 2000216, 2000218, 2000030, 2000145, 2000164, 2000211, 2000157}
)
FIREWALL_CLOSURE_PARTS = frozenset(
    {2000082, 2000173, 2000172, 2000012, 2000014, 2000016, 2000017, 2000130}
)
AB_PILLAR_TRIM_PARTS = frozenset(
    {
        2000914,
        2000915,
        2000916,
        2000917,
        2000918,
        2000921,
        2000922,
        2000923,
        2000924,
        2000925,
    }
)
# Cabin-facing interior door trims and foams (excludes outer window frames 2000366 / 2000572).
DOOR_TRIM_PARTS = frozenset(
    {
        2000889,
        2000890,
        2000891,
        2000893,
        2000894,
        2000895,
        2000896,
        2000897,
        2000898,
        2000899,
        2000900,
        2000901,
        2000902,
        2000903,
        2000904,
        2000905,
        2000906,
        2000907,
        2000908,
        2000909,
        2000981,
        2000985,
        2000987,
        2000989,
        2001033,
        2001034,
        2001036,
        2001038,
        2001040,
        2001043,
    }
)
# All 13 interior seat solid parts (front left/right + rear bench/back/bolsters/airbags)
# and 6 interior door-trim foam solids.
FRONT_SEAT_SOLIDS = (2005050, 2005049, 2005052, 2000920, 2000919, 2001053)
REAR_SEAT_SOLIDS = (2001015, 2001024, 2001025, 2001026, 2001031, 2001044, 2001045)
DOOR_FOAM_SOLIDS = (2000898, 2000908, 2000981, 2001034, 2001033, 2001043)

# Added masses in set-camry-detailed-v5a.key representing omitted roof/floor trim.
ADDED_MASS_PARTS = (
    ("Roof outer (missing headliner)", ROOF),
    ("Front floor (missing carpet)", FLOOR),
    ("Rear floor pan 2 (missing carpet)", 2000143),
    ("Rear floor pan (missing carpet)", 2000134),
)

# Domain bounds in the Camry structural reference frame (m), with exterior border margin.
DOMAIN_BOUNDS_M = ((-0.15, 3.25), (-0.95, 0.95), (-0.15, 1.25))
CABIN_SEED_M: Point = (1.00, 0.00, 0.85)
KNEE_CLEARANCE_Z_M = 0.250
DEFAULT_VOXEL_M = 0.010
COARSE_VOXEL_M = 0.015
DEFAULT_SEAL_RADIUS_M = 0.030
SENSITIVITY_SEAL_RADIUS_M = 0.035
SENSITIVITY_BULKHEAD_SHIFT_M = 0.093  # Shift rear partition +93 mm rearward (to X = 2.650 m).

# Four documented open routes from _camry_openings.py (offsets from lower glass at mid-width).
OPENING_STATIONS = (
    ("floor_left", "floor", 0.737, -0.596),
    ("floor_right", "floor", 0.736, 0.591),
    ("shelf_left", "shelf", 2.795, -0.395),
    ("shelf_right", "shelf", 2.795, 0.385),
)


@dataclass(frozen=True)
class SurfaceExtent:
    """Axis-aligned bounds of a cabin-facing surface group in the structural frame."""

    label: str
    part_count: int
    element_count: int
    x_bounds_m: tuple[float, float]
    y_bounds_m: tuple[float, float]
    z_bounds_m: tuple[float, float]


@dataclass(frozen=True)
class SolidPartVolume:
    """Exact Gauss-Legendre volume of one LS-DYNA 8-node solid part."""

    part_id: int
    name: str
    group: str
    element_count: int
    volume_m3: float


@dataclass(frozen=True)
class CavityEstimate:
    """Voxelized closed-cavity volume estimate and discretization half-bound."""

    label: str
    comparable_step: str | None
    voxel_size_m: float
    seal_radius_m: float
    free_volume_m3: float
    volume_m3: float
    half_boundary_m3: float
    sealed: bool
    x_bounds_m: tuple[float, float]
    y_bounds_m: tuple[float, float]
    z_bounds_m: tuple[float, float]


@dataclass(frozen=True)
class ClosureAudit:
    """Closure patch sizes, route blockage verification, and omitted trim masses."""

    floor_patch_voxels: int
    shelf_patch_voxels: int
    firewall_patch_voxels: int
    bulkhead_x_m: float
    bulkhead_patch_voxels: int
    blocked_openings: tuple[tuple[str, bool], ...]
    added_mass_kg: tuple[tuple[str, int, float], ...]
    dummy_mass_kg: tuple[tuple[str, float], ...]


@dataclass(frozen=True)
class CamryCavityReport:
    """Complete surface inventory, solid volumes, closure audit, and comparable volumes."""

    origin_m: Point
    voxel_size_m: float
    coarse_voxel_size_m: float | None
    surfaces: tuple[SurfaceExtent, ...]
    solids: tuple[SolidPartVolume, ...]
    closure: ClosureAudit
    estimates: tuple[CavityEstimate, ...]
    coarse_estimates: tuple[CavityEstimate, ...] = ()
    sensitivity_estimates: tuple[CavityEstimate, ...] = ()


def _hex_gauss_volume(pts) -> float:
    """Integrate exact 2x2x2 Gauss-Legendre Jacobian volume over 8-node LS-DYNA solids."""
    import numpy as np

    arr = np.asarray(pts, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[1:] != (8, 3) or len(arr) == 0:
        raise ValueError("expected a nonempty (N, 8, 3) array of solid element corners")
    if not np.isfinite(arr).all():
        raise ValueError("solid element coordinates must be finite")

    sx = np.array([-1, 1, 1, -1, -1, 1, 1, -1], dtype=np.float64)
    sy = np.array([-1, -1, 1, 1, -1, -1, 1, 1], dtype=np.float64)
    sz = np.array([-1, -1, -1, -1, 1, 1, 1, 1], dtype=np.float64)
    g = 1.0 / sqrt(3.0)
    volume = 0.0
    for xi in (-g, g):
        for eta in (-g, g):
            for zeta in (-g, g):
                d_xi = 0.125 * sx * (1.0 + sy * eta) * (1.0 + sz * zeta)
                d_eta = 0.125 * (1.0 + sx * xi) * sy * (1.0 + sz * zeta)
                d_zeta = 0.125 * (1.0 + sx * xi) * (1.0 + sy * eta) * sz
                j0 = np.einsum("n,mnd->md", d_xi, arr)
                j1 = np.einsum("n,mnd->md", d_eta, arr)
                j2 = np.einsum("n,mnd->md", d_zeta, arr)
                det = np.einsum("md,md->m", j0, np.cross(j1, j2))
                if (det < -1e-15).any():
                    raise ValueError("negative Jacobian determinant in Camry solid element")
                volume += float(np.sum(np.maximum(det, 0.0)))
    if not isfinite(volume) or volume <= 0.0:
        raise ValueError("expected positive finite solid volume")
    return volume


def _grid_shape(
    bounds: tuple[tuple[float, float], tuple[float, float], tuple[float, float]], h: float
) -> tuple[int, int, int]:
    if not isfinite(h) or h <= 0.0:
        raise ValueError("voxel size must be positive and finite")
    dims = tuple(int(round((hi - lo) / h)) for lo, hi in bounds)
    if any(n < 5 for n in dims):
        raise ValueError("voxel grid is too coarse for the requested domain")
    return dims


def _voxelize_shells_and_solids(
    shell_pts,
    solid_pts,
    bounds: tuple[tuple[float, float], tuple[float, float], tuple[float, float]],
    h: float,
    *,
    shell_subdiv: int | None = None,
):
    """Conservatively rasterize shell quads/tris and 8-node solids onto a 3D occupancy grid."""
    import numpy as np

    (x0, x1), (y0, y1), (z0, z1) = bounds
    nx, ny, nz = _grid_shape(bounds, h)
    occ = np.zeros((nx, ny, nz), dtype=np.bool_)

    if shell_pts is not None and len(shell_pts):
        in_dom = (
            (shell_pts[:, :, 0].max(axis=1) >= x0)
            & (shell_pts[:, :, 0].min(axis=1) <= x1)
            & (shell_pts[:, :, 1].max(axis=1) >= y0)
            & (shell_pts[:, :, 1].min(axis=1) <= y1)
            & (shell_pts[:, :, 2].max(axis=1) >= z0)
            & (shell_pts[:, :, 2].min(axis=1) <= z1)
        )
        pts = shell_pts[in_dom]
        if len(pts):
            # Ensure bilinear subgrid step stays well below voxel size h even on large quads.
            if shell_subdiv is None:
                edges = np.maximum(
                    np.linalg.norm(pts[:, 1] - pts[:, 0], axis=1),
                    np.linalg.norm(pts[:, 2] - pts[:, 1], axis=1),
                )
                edges = np.maximum(edges, np.linalg.norm(pts[:, 3] - pts[:, 2], axis=1))
                edges = np.maximum(edges, np.linalg.norm(pts[:, 0] - pts[:, 3], axis=1))
                max_edge = float(np.percentile(edges, 99.9))
                shell_subdiv = max(5, int(ceil(max_edge / (0.4 * h))) + 1)
            u = np.linspace(0.0, 1.0, shell_subdiv, dtype=np.float32)
            uu, vv = np.meshgrid(u, u, indexing="ij")
            uu, vv = uu.ravel(), vv.ravel()
            w0 = (1.0 - uu) * (1.0 - vv)
            w1 = uu * (1.0 - vv)
            w2 = uu * vv
            w3 = (1.0 - uu) * vv
            chunk = max(1, 1_500_000 // (shell_subdiv * shell_subdiv))
            for start in range(0, len(pts), chunk):
                p = pts[start : start + chunk]
                q = (
                    p[:, 0:1, :] * w0[None, :, None]
                    + p[:, 1:2, :] * w1[None, :, None]
                    + p[:, 2:3, :] * w2[None, :, None]
                    + p[:, 3:4, :] * w3[None, :, None]
                )
                ix = np.floor((q[:, :, 0] - x0) / h).astype(np.int32)
                iy = np.floor((q[:, :, 1] - y0) / h).astype(np.int32)
                iz = np.floor((q[:, :, 2] - z0) / h).astype(np.int32)
                valid = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny) & (iz >= 0) & (iz < nz)
                occ[ix[valid], iy[valid], iz[valid]] = True

    if solid_pts is not None and len(solid_pts):
        in_dom = (
            (solid_pts[:, :, 0].max(axis=1) >= x0)
            & (solid_pts[:, :, 0].min(axis=1) <= x1)
            & (solid_pts[:, :, 1].max(axis=1) >= y0)
            & (solid_pts[:, :, 1].min(axis=1) <= y1)
            & (solid_pts[:, :, 2].max(axis=1) >= z0)
            & (solid_pts[:, :, 2].min(axis=1) <= z1)
        )
        spts = solid_pts[in_dom]
        if len(spts):
            t = np.array([0.0, 0.5, 1.0], dtype=np.float32)
            tx, ty, tz = np.meshgrid(t, t, t, indexing="ij")
            tx, ty, tz = tx.ravel(), ty.ravel(), tz.ravel()
            ws = np.stack(
                [
                    (1 - tx) * (1 - ty) * (1 - tz),
                    tx * (1 - ty) * (1 - tz),
                    tx * ty * (1 - tz),
                    (1 - tx) * ty * (1 - tz),
                    (1 - tx) * (1 - ty) * tz,
                    tx * (1 - ty) * tz,
                    tx * ty * tz,
                    (1 - tx) * ty * tz,
                ],
                axis=0,
            )
            for start in range(0, len(spts), 30_000):
                q = np.einsum("cnd,nk->ckd", spts[start : start + 30_000], ws)
                ix = np.floor((q[:, :, 0] - x0) / h).astype(np.int32)
                iy = np.floor((q[:, :, 1] - y0) / h).astype(np.int32)
                iz = np.floor((q[:, :, 2] - z0) / h).astype(np.int32)
                valid = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny) & (iz >= 0) & (iz < nz)
                occ[ix[valid], iy[valid], iz[valid]] = True

    return occ


def _fill_projected_holes(panel_occ, axis: int):
    """Fill 2D interior holes in a sheet projection at the nearest surface coordinate."""
    import numpy as np
    from scipy import ndimage

    proj = panel_occ.any(axis=axis)
    holes = ndimage.binary_fill_holes(proj) & (~proj)
    if not holes.any():
        return np.zeros_like(panel_occ)
    p_last = np.moveaxis(panel_occ, axis, -1)
    idx = np.arange(p_last.shape[-1], dtype=np.float32)
    c_mean = np.where(
        proj,
        (p_last * idx[None, None, :]).sum(axis=-1) / np.maximum(p_last.sum(axis=-1), 1),
        0.0,
    )
    _, near = ndimage.distance_transform_edt(~proj, return_indices=True)
    patch = np.zeros_like(p_last)
    h0, h1 = np.where(holes)
    hc = np.rint(c_mean[near[0, h0, h1], near[1, h0, h1]]).astype(np.int32)
    patch[h0, h1, hc] = True
    return np.moveaxis(patch, -1, axis)


def _closed_cavity_volume(
    occ,
    *,
    label: str,
    comparable_step: str | None,
    bounds: tuple[tuple[float, float], tuple[float, float], tuple[float, float]],
    h: float,
    seed_m: Point,
    seal_radius_m: float,
) -> CavityEstimate:
    """Extract the 6-connected closed air cavity from seed_m and verify no border leak."""
    import numpy as np
    from scipy import ndimage

    (x0, _), (y0, _), (z0, _) = bounds
    nx, ny, nz = occ.shape
    seed = (
        int(floor_idx := np.floor((seed_m[0] - x0) / h)),
        int(np.floor((seed_m[1] - y0) / h)),
        int(np.floor((seed_m[2] - z0) / h)),
    )
    del floor_idx
    if not (0 <= seed[0] < nx and 0 <= seed[1] < ny and 0 <= seed[2] < nz):
        raise ValueError("cavity seed lies outside the voxel domain")
    if occ[seed]:
        raise ValueError("cavity seed lies inside an occupied structural voxel")

    struct6 = ndimage.generate_binary_structure(3, 1)
    if seal_radius_m > 0.0:
        dist_m = ndimage.distance_transform_edt(~occ) * h
        free = dist_m > seal_radius_m
    else:
        free = ~occ
    if not free[seed]:
        raise ValueError(f"cavity seed has clearance <= {seal_radius_m:g} m")

    labels, _ = ndimage.label(free, structure=struct6)
    core = labels == labels[seed]
    touches_border = bool(
        core[0, :, :].any()
        or core[-1, :, :].any()
        or core[:, 0, :].any()
        or core[:, -1, :].any()
        or core[:, :, 0].any()
        or core[:, :, -1].any()
    )
    if touches_border:
        raise ValueError(f"cavity {label!r} is not closed at seal radius {seal_radius_m:g} m")

    cavity = core.copy()
    steps = int(ceil(seal_radius_m / h)) if seal_radius_m > 0.0 else 0
    for _ in range(steps):
        cavity = ndimage.binary_dilation(cavity, structure=struct6) & (~occ)

    if (
        cavity[0, :, :].any()
        or cavity[-1, :, :].any()
        or cavity[:, 0, :].any()
        or cavity[:, -1, :].any()
        or cavity[:, :, 0].any()
        or cavity[:, :, -1].any()
    ):
        raise ValueError(f"recovered cavity {label!r} reached the exterior domain boundary")

    boundary = ndimage.binary_dilation(cavity, structure=struct6) & occ
    voxel_vol = h**3
    free_volume = float(cavity.sum()) * voxel_vol
    half_boundary = 0.5 * float(boundary.sum()) * voxel_vol

    ix, iy, iz = np.where(cavity)
    return CavityEstimate(
        label=label,
        comparable_step=comparable_step,
        voxel_size_m=h,
        seal_radius_m=seal_radius_m,
        free_volume_m3=free_volume,
        volume_m3=free_volume + half_boundary,
        half_boundary_m3=half_boundary,
        sealed=True,
        x_bounds_m=(x0 + float(ix.min()) * h, x0 + float(ix.max() + 1) * h),
        y_bounds_m=(y0 + float(iy.min()) * h, y0 + float(iy.max() + 1) * h),
        z_bounds_m=(z0 + float(iz.min()) * h, z0 + float(iz.max() + 1) * h),
    )


def _parse_added_masses(
    lines: Iterable[bytes],
) -> tuple[tuple[tuple[str, int, float], ...], tuple[tuple[str, float], ...]]:
    """Read omitted-trim part masses (t -> kg) and lumped dummy masses (kg) from set file."""
    part_mass_kg: dict[int, float] = {}
    params: dict[str, float] = {}
    card = b""
    for row in lines:
        if row.startswith(b"*"):
            card = row.strip()
        elif row.startswith(b"$"):
            continue
        elif card == b"*ELEMENT_MASS_PART":
            pid = int(row[:8])
            mass_field = row[8:26].strip()
            if mass_field and not mass_field.startswith(b"&"):
                part_mass_kg[pid] = float(mass_field) * 1000.0
        elif card == b"*PARAMETER":
            tokens = row.decode("latin1").split()
            if len(tokens) >= 3 and tokens[0] == "R":
                params[tokens[1]] = float(tokens[2])

    added = tuple(
        (label, pid, part_mass_kg[pid]) for label, pid in ADDED_MASS_PARTS if pid in part_mass_kg
    )
    dummies = tuple(
        (label, params[key])
        for label, key in (
            ("Driver dummy HIII 50th (lumped mass)", "DUM_1"),
            ("Passenger dummy HIII 5th (lumped mass)", "DUM_2"),
        )
        if key in params
    )
    return added, dummies


def _classify_parts(part_names: dict[int, str]) -> dict[str, frozenset[int]]:
    """Partition interior Camry v5a parts by structural/trim/seat role."""

    def match(pred) -> frozenset[int]:
        return frozenset(pid for pid, nm in part_names.items() if pred(pid, nm.lower()))

    seats = match(lambda _p, nm: any(k in nm for k in ("seat", "headrest", "bench")))
    dash = match(
        lambda _p, nm: any(
            k in nm
            for k in ("dash", "radio", "glove", "passairbag", "passkneeairbag", "passagerairbag")
        )
    )
    console = match(lambda _p, nm: "consol" in nm)
    steering = match(
        lambda _p, nm: (
            "steer" in nm and not any(k in nm for k in ("rack", "knuckle", "tie", "gear", "link"))
        )
    )
    front_seats = frozenset(
        p
        for p in seats
        if any(
            k in part_names[p].lower()
            for k in ("front", "driver", "headrest", "pass_seat", "frt", "drvr", "drver")
        )
    )
    rear_seats = seats - front_seats
    return {
        "seats": seats,
        "front_seats": front_seats,
        "rear_seats": rear_seats,
        "dash": dash,
        "console": console,
        "steering": steering,
        "door_trim": DOOR_TRIM_PARTS & set(part_names),
    }


def _camry_cavity_from_lines(
    vehicle_lines: Sequence[bytes],
    set_lines: Iterable[bytes],
    *,
    voxel_size_m: float = DEFAULT_VOXEL_M,
    coarse_voxel_size_m: float | None = COARSE_VOXEL_M,
    seal_radius_m: float = DEFAULT_SEAL_RADIUS_M,
) -> CamryCavityReport:
    """Compute cabin-facing surface extents, solid volumes, and closed air volumes."""
    import numpy as np

    dim = _camry_dimensions(vehicle_lines)
    ox, oy, oz = dim.origin_m

    part_names: dict[int, str] = {}
    node_ids: list[int] = []
    node_xyz: list[Point] = []
    shells: list[tuple[int, int, int, int, int]] = []
    solids: list[tuple[int, ...]] = []
    solid_by_pid: dict[int, list[tuple[int, ...]]] = {}
    target_solids = set(FRONT_SEAT_SOLIDS) | set(REAR_SEAT_SOLIDS) | set(DOOR_FOAM_SOLIDS)

    card = b""
    i, n = 0, len(vehicle_lines)
    while i < n:
        row = vehicle_lines[i]
        if row.startswith(b"*"):
            card = row.strip()
            i += 1
            continue
        if row.startswith(b"$"):
            i += 1
            continue
        if card == b"*PART":
            title = row.decode("latin1").strip()
            i += 1
            while i < n and vehicle_lines[i].startswith(b"$"):
                i += 1
            if i < n:
                part_names[int(vehicle_lines[i][:10])] = title
            i += 1
            continue
        if card == b"*ELEMENT_SHELL":
            shells.append(
                (
                    int(row[8:16]),
                    int(row[16:24]),
                    int(row[24:32]),
                    int(row[32:40]),
                    int(row[40:48]),
                )
            )
        elif card == b"*ELEMENT_SOLID":
            pid = int(row[8:16])
            corners = tuple(int(row[k : k + 8]) for k in range(16, 80, 8))
            solids.append((pid, *corners))
            if pid in target_solids:
                solid_by_pid.setdefault(pid, []).append(corners)
        elif card == b"*NODE":
            node_ids.append(int(row[:8]))
            node_xyz.append(
                (
                    -float(row[8:24]) / 1000.0 - ox,
                    -float(row[24:40]) / 1000.0 - oy,
                    float(row[40:56]) / 1000.0 - oz,
                )
            )
        i += 1

    nid_arr = np.asarray(node_ids, dtype=np.int64)
    order = np.argsort(nid_arr)
    nid_sorted = nid_arr[order]
    xyz64 = np.asarray(node_xyz, dtype=np.float64)[order]
    xyz32 = xyz64.astype(np.float32)

    def lookup64(ids):
        return xyz64[np.searchsorted(nid_sorted, ids)]

    def lookup32(ids):
        return xyz32[np.searchsorted(nid_sorted, ids)]

    sh_arr = np.asarray(shells, dtype=np.int64)
    sh_pids = sh_arr[:, 0]
    sh_pts = lookup32(sh_arr[:, 1:])

    so_arr = np.asarray(solids, dtype=np.int64)
    so_pids = so_arr[:, 0]
    so_pts = lookup32(so_arr[:, 1:])

    groups = _classify_parts(part_names)

    # 1. Exact cabin-facing surface extents in the structural frame.
    surface_defs = (
        ("Windshield (2000290/647/648)", frozenset({WINDSHIELD[0]})),
        ("Rear glass (2000291/977/978)", frozenset({REAR_GLASS[0]})),
        ("Front side glass (2000369, 2000554)", frozenset(FRONT_DOOR_GLASS)),
        ("Rear side glass (2000365/547/364/546)", frozenset(REAR_DOOR_GLASS)),
        ("Roof outer sheet (2000222)", frozenset({ROOF})),
        ("Roof headers and bows (8 parts)", frozenset(ROOF_MEMBERS)),
        (
            "Front and rear floor pans (2000125/143/134/123)",
            frozenset({FLOOR, 2000143, 2000134, 2000123}),
        ),
        ("Firewall and cowl (2000082/173/172)", frozenset({2000082, 2000173, 2000172})),
        ("Rear parcel shelf (2000147)", frozenset({SHELF})),
        ("Interior door trims (front and rear)", groups["door_trim"]),
        ("A/B-pillar interior trims (10 parts)", AB_PILLAR_TRIM_PARTS),
        ("Dashboard and steering assembly", groups["dash"] | groups["steering"]),
        ("Center console assembly", groups["console"]),
        ("Front seats (solids and frames)", groups["front_seats"]),
        ("Rear seats (bench, 60/40 back, bolsters)", groups["rear_seats"]),
    )
    surfaces: list[SurfaceExtent] = []
    for label, pids in surface_defs:
        ms = np.isin(sh_pids, list(pids))
        mo = np.isin(so_pids, list(pids))
        chunks = []
        if ms.any():
            chunks.append(sh_pts[ms].reshape(-1, 3))
        if mo.any():
            chunks.append(so_pts[mo].reshape(-1, 3))
        if not chunks:
            raise ValueError(f"missing Camry surface group {label!r}")
        pts = np.vstack(chunks)
        surfaces.append(
            SurfaceExtent(
                label=label,
                part_count=len(pids),
                element_count=int(ms.sum() + mo.sum()),
                x_bounds_m=(float(pts[:, 0].min()), float(pts[:, 0].max())),
                y_bounds_m=(float(pts[:, 1].min()), float(pts[:, 1].max())),
                z_bounds_m=(float(pts[:, 2].min()), float(pts[:, 2].max())),
            )
        )

    # 2. Exact net solid volumes for all interior seat and door-trim foams.
    solid_reports: list[SolidPartVolume] = []
    for group_name, pid_list in (
        ("front_seat", FRONT_SEAT_SOLIDS),
        ("rear_seat", REAR_SEAT_SOLIDS),
        ("door_trim", DOOR_FOAM_SOLIDS),
    ):
        for pid in pid_list:
            cells = solid_by_pid.get(pid)
            if not cells:
                raise ValueError(f"missing Camry solid part {pid}")
            vol = _hex_gauss_volume(lookup64(np.asarray(cells, dtype=np.int64)))
            solid_reports.append(
                SolidPartVolume(
                    part_id=pid,
                    name=part_names[pid],
                    group=group_name,
                    element_count=len(cells),
                    volume_m3=vol,
                )
            )

    # Rear bulkhead X = forward-most coordinate of the rear parcel shelf panel (2000147).
    shelf_x_min = float(sh_pts[sh_pids == SHELF, :, 0].min())

    # 3. Evaluate closed-cavity volumes at fine resolution (and optional coarse resolution).
    def evaluate_grid(
        h: float, *, include_sensitivity: bool
    ) -> tuple[tuple[CavityEstimate, ...], tuple[CavityEstimate, ...], ClosureAudit | None]:
        (x0, _), (y0, _), (z0, _) = DOMAIN_BOUNDS_M
        nx, ny, nz = _grid_shape(DOMAIN_BOUNDS_M, h)
        subdiv = 5 if h >= 0.015 else 7

        def vox(pids_sel: frozenset[int] | None = None, exclude: frozenset[int] | None = None):
            ms = np.ones(len(sh_pids), dtype=np.bool_)
            mo = np.ones(len(so_pids), dtype=np.bool_)
            if pids_sel is not None:
                sel = list(pids_sel)
                ms &= np.isin(sh_pids, sel)
                mo &= np.isin(so_pids, sel)
            if exclude is not None:
                exc = list(exclude)
                ms &= ~np.isin(sh_pids, exc)
                mo &= ~np.isin(so_pids, exc)
            return _voxelize_shells_and_solids(
                sh_pts[ms], so_pts[mo], DOMAIN_BOUNDS_M, h, shell_subdiv=subdiv
            )

        floor_patch = _fill_projected_holes(vox(FLOOR_CLOSURE_PARTS), axis=2)
        shelf_patch = _fill_projected_holes(vox(SHELF_CLOSURE_PARTS), axis=2)
        firewall_patch = _fill_projected_holes(vox(FIREWALL_CLOSURE_PARTS), axis=0)

        def bulkhead_patch(x_plane: float):
            bp = np.zeros((nx, ny, nz), dtype=np.bool_)
            ix_b = int(round((x_plane - x0) / h))
            iy_lo, iy_hi = int(round((-0.74 - y0) / h)), int(round((0.74 - y0) / h))
            iz_lo, iz_hi = int(round((0.05 - z0) / h)), int(round((0.78 - z0) / h))
            bp[ix_b, iy_lo : iy_hi + 1, iz_lo : iz_hi + 1] = True
            return bp

        bulk_nom = bulkhead_patch(shelf_x_min)
        closures = floor_patch | shelf_patch | firewall_patch | bulk_nom

        # Solidify hollow thin-shell IP (above knee clearance) and center console interiors.
        dash_occ = vox(groups["dash"])
        con_occ = vox(groups["console"])
        has_dash_rear = np.maximum.accumulate(dash_occ[::-1, :, :], axis=0)[::-1, :, :]
        has_dash_above = np.maximum.accumulate(dash_occ[:, :, ::-1], axis=2)[:, :, ::-1]
        iz_knee = int(round((KNEE_CLEARANCE_Z_M - z0) / h))
        ip_solid = np.zeros((nx, ny, nz), dtype=np.bool_)
        ip_solid[:, :, iz_knee:] = has_dash_rear[:, :, iz_knee:] & has_dash_above[:, :, iz_knee:]
        ip_no_footwells = has_dash_above

        has_con_above = np.maximum.accumulate(con_occ[:, :, ::-1], axis=2)[:, :, ::-1]
        has_con_left = np.maximum.accumulate(con_occ, axis=1)
        has_con_right = np.maximum.accumulate(con_occ[:, ::-1, :], axis=1)[:, ::-1, :]
        con_solid = has_con_above & has_con_left & has_con_right

        empty_excl = groups["seats"] | groups["dash"] | groups["console"] | groups["steering"]
        fixed_excl = groups["seats"]

        configs = (
            ("Empty shell (with door/pillar trims)", "empty", empty_excl, None),
            (
                "Fixed trim (solid IP/console, open footwells)",
                "fixed_trim",
                fixed_excl,
                ip_solid | con_solid,
            ),
            (
                "Fixed trim (solid dash to floor, no footwells)",
                "fixed_trim_no_footwells",
                fixed_excl,
                ip_no_footwells | con_solid,
            ),
            (
                "With seats (solid IP/console, open footwells)",
                "seats",
                None,
                ip_solid | con_solid,
            ),
            (
                "With seats (solid dash to floor, no footwells)",
                "seats_no_footwells",
                None,
                ip_no_footwells | con_solid,
            ),
        )
        estimates = []
        for label, step, excl, extra in configs:
            occ = vox(exclude=excl) | closures
            if extra is not None:
                occ |= extra
            estimates.append(
                _closed_cavity_volume(
                    occ,
                    label=label,
                    comparable_step=step,
                    bounds=DOMAIN_BOUNDS_M,
                    h=h,
                    seed_m=CABIN_SEED_M,
                    seal_radius_m=seal_radius_m,
                )
            )

        sensitivity: list[CavityEstimate] = []
        audit: ClosureAudit | None = None
        if include_sensitivity:
            # Verify all four documented opening routes are blocked by the explicit patches.
            blocked: list[tuple[str, bool]] = []
            for name, panel, dx, dy in OPENING_STATIONS:
                ix_p = int(round((dx - x0) / h))
                iy_p = int(round((dy - y0) / h))
                patch = floor_patch if panel == "floor" else shelf_patch
                hit = bool(patch[ix_p - 1 : ix_p + 2, iy_p - 1 : iy_p + 2, :].any())
                blocked.append((name, hit))
            if not all(flag for _, flag in blocked):
                raise ValueError(f"explicit Camry closures missed an opening route: {blocked}")

            added_kg, dummy_kg = _parse_added_masses(set_lines)
            audit = ClosureAudit(
                floor_patch_voxels=int(floor_patch.sum()),
                shelf_patch_voxels=int(shelf_patch.sum()),
                firewall_patch_voxels=int(firewall_patch.sum()),
                bulkhead_x_m=shelf_x_min,
                bulkhead_patch_voxels=int(bulk_nom.sum()),
                blocked_openings=tuple(blocked),
                added_mass_kg=added_kg,
                dummy_mass_kg=dummy_kg,
            )

            # Sensitivity cases quantifying structural & closure assumption ranges.
            occ_no_door = vox(exclude=empty_excl | groups["door_trim"]) | closures
            sensitivity.append(
                _closed_cavity_volume(
                    occ_no_door,
                    label="Empty structural steel (excluding door trims)",
                    comparable_step=None,
                    bounds=DOMAIN_BOUNDS_M,
                    h=h,
                    seed_m=CABIN_SEED_M,
                    seal_radius_m=seal_radius_m,
                )
            )
            occ_empty_shifted = (
                vox(exclude=empty_excl)
                | floor_patch
                | shelf_patch
                | firewall_patch
                | bulkhead_patch(shelf_x_min + SENSITIVITY_BULKHEAD_SHIFT_M)
            )
            sensitivity.append(
                _closed_cavity_volume(
                    occ_empty_shifted,
                    label=f"Empty shell (rear bulkhead at X={shelf_x_min + SENSITIVITY_BULKHEAD_SHIFT_M:.3f} m)",
                    comparable_step=None,
                    bounds=DOMAIN_BOUNDS_M,
                    h=h,
                    seed_m=CABIN_SEED_M,
                    seal_radius_m=seal_radius_m,
                )
            )
            occ_seated_hollow = vox() | closures
            sensitivity.append(
                _closed_cavity_volume(
                    occ_seated_hollow,
                    label="With seats (hollow unsealed IP and console shells)",
                    comparable_step=None,
                    bounds=DOMAIN_BOUNDS_M,
                    h=h,
                    seed_m=CABIN_SEED_M,
                    seal_radius_m=seal_radius_m,
                )
            )
            occ_seated_solid = occ_seated_hollow | ip_solid | con_solid
            sensitivity.append(
                _closed_cavity_volume(
                    occ_seated_solid,
                    label=f"With seats (perimeter seal radius {SENSITIVITY_SEAL_RADIUS_M * 1000:.0f} mm)",
                    comparable_step=None,
                    bounds=DOMAIN_BOUNDS_M,
                    h=h,
                    seed_m=CABIN_SEED_M,
                    seal_radius_m=SENSITIVITY_SEAL_RADIUS_M,
                )
            )

        return tuple(estimates), tuple(sensitivity), audit

    fine_estimates, sensitivity_estimates, audit = evaluate_grid(
        voxel_size_m, include_sensitivity=True
    )
    assert audit is not None
    coarse_estimates: tuple[CavityEstimate, ...] = ()
    if coarse_voxel_size_m is not None:
        coarse_estimates, _, _ = evaluate_grid(coarse_voxel_size_m, include_sensitivity=False)

    return CamryCavityReport(
        origin_m=dim.origin_m,
        voxel_size_m=voxel_size_m,
        coarse_voxel_size_m=coarse_voxel_size_m,
        surfaces=tuple(surfaces),
        solids=tuple(solid_reports),
        closure=audit,
        estimates=fine_estimates,
        coarse_estimates=coarse_estimates,
        sensitivity_estimates=sensitivity_estimates,
    )


def camry_cavity(
    path: Path,
    *,
    voxel_size_m: float = DEFAULT_VOXEL_M,
    coarse_voxel_size_m: float | None = COARSE_VOXEL_M,
    seal_radius_m: float = DEFAULT_SEAL_RADIUS_M,
) -> CamryCavityReport:
    """Verify the official CCSA Camry v5a archive before evaluating closed cabin volumes."""
    with path.open("rb") as source:
        digest = sha384()
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
        if digest.hexdigest() != SHA384:
            raise ValueError("SHA-384 mismatch for the 2012 Camry detailed v5a ZIP")
        source.seek(0)
        with ZipFile(source) as archive:
            with archive.open(VEHICLE) as vehicle:
                vehicle_lines = BufferedReader(vehicle).readlines()
            with archive.open(SET_FILE) as set_file:
                set_lines = BufferedReader(set_file).readlines()
    return _camry_cavity_from_lines(
        vehicle_lines,
        set_lines,
        voxel_size_m=voxel_size_m,
        coarse_voxel_size_m=coarse_voxel_size_m,
        seal_radius_m=seal_radius_m,
    )
